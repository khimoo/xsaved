import sys
from types import SimpleNamespace

import pytest

from xsaved import cli, embed, frames, tagger
from xsaved.ingest import ingest

FIRST = 1_900_000_000_000_001_000


@pytest.mark.parametrize("command", [("frames",), ("embed", "text"), ("embed", "images"), ("tag",)])
@pytest.mark.parametrize("options", [("--limit", "1", "--chunk", "1"), ("--chunk", "0"), ("--limit", "-1")])
def test_chunk_arguments_reject_invalid_combinations(command, options):
    with pytest.raises(SystemExit) as error:
        cli.main([*command, *options])
    assert error.value.code == 2


def seed(conn, data_dir, write_meta, write_media, extension):
    for n in range(3):
        write_meta("likes", FIRST + n, content=f"tweet {n}", count=1)
        write_media(FIRST + n, 1, str(n).encode(), extension=extension)
    ingest(conn, data_dir)


@pytest.mark.parametrize(("command", "table"), [(("embed", "images"), "image_qwen"), (("tag",), "image_taggings")])
def test_image_chunks_skip_unreadable_files(conn, data_dir, write_meta, write_media, monkeypatch, command, table):
    seed(conn, data_dir, write_meta, write_media, "jpg")
    bad_path = conn.execute("SELECT min(path) FROM media GROUP BY sha256 ORDER BY sha256 LIMIT 1").fetchone()[0]
    monkeypatch.setattr(embed, "read_image", lambda path: None if path.name == bad_path else path)
    monkeypatch.setattr(embed, "shrink", lambda image: image)
    monkeypatch.setattr(embed, "load_qwen", lambda: SimpleNamespace(encode=lambda images: [[0.5] * 2048 for _ in images]))
    monkeypatch.setattr(tagger, "pixai_predictor", lambda: lambda image: [])

    assert cli.main([*command, "--limit", "0"]) == 0
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
    assert cli.main([*command, "--limit", "1"]) == 0
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (1,)
    assert cli.main([*command, "--chunk", "1"]) == 75
    assert cli.main([*command, "--chunk", "1"]) == 0
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (2,)


class Tokenizer:
    def __init__(self, tokenized):
        self.tokenized = tokenized

    def num_special_tokens_to_add(self):
        return 0

    def __call__(self, texts, **kwargs):
        self.tokenized.extend(texts)
        return {"offset_mapping": [[(i, i + 1) for i in range(len(text))] for text in texts]}


def text_models(monkeypatch, tokenized):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(OutOfMemoryError=MemoryError))
    monkeypatch.setattr(embed, "free_gpu", lambda: None)
    monkeypatch.setattr(embed, "load_tokenizer", lambda model: Tokenizer(tokenized))
    monkeypatch.setattr(embed, "load_model", lambda model: SimpleNamespace(
        encode=lambda texts, **kwargs: [[0.5] * 768 for _ in texts]))
    monkeypatch.setattr(embed, "load_qwen", lambda: SimpleNamespace(
        encode=lambda texts, **kwargs: [[0.5] * 2048 for _ in texts]))


def test_text_chunk_counts_distinct_tweets_and_skips_current_tokenization(
        conn, data_dir, write_meta, write_media, monkeypatch):
    seed(conn, data_dir, write_meta, write_media, "jpg")
    tokenized = []
    text_models(monkeypatch, tokenized)
    embed.embed_tweets(conn, "tweet_ruri", embed.label(embed.RURI),
                       {FIRST: embed.RURI_DOCUMENT_PREFIX + "tweet 0"},
                       lambda: lambda texts: [[0.5] * 768 for _ in texts])

    assert cli.main(["embed", "text", "--limit", "1"]) == 0
    assert conn.execute("SELECT tweet_id FROM tweet_ruri").fetchall() == [(FIRST,)]
    assert conn.execute("SELECT tweet_id FROM tweet_qwen").fetchall() == [(FIRST,)]
    assert cli.main(["embed", "text", "--chunk", "2"]) == 75
    assert cli.main(["embed", "text", "--chunk", "2"]) == 0
    assert tokenized == [embed.RURI_DOCUMENT_PREFIX + f"tweet {n}" for n in (1, 2)]


def test_text_chunk_skips_unchanged_truncated_input(conn, data_dir, write_meta, monkeypatch):
    text_models(monkeypatch, [])
    monkeypatch.setattr(embed, "RURI_MAX_TOKENS", 32)
    write_meta("likes", FIRST, content="a" * 80)
    write_meta("likes", FIRST + 1, content="b")
    ingest(conn, data_dir)

    assert cli.main(["embed", "text", "--limit", "1"]) == 0
    assert cli.main(["embed", "text", "--chunk", "1"]) == 75
    assert cli.main(["embed", "text", "--chunk", "1"]) == 0
    assert conn.execute("SELECT count(*) FROM tweet_ruri").fetchone() == (2,)


def test_frame_chunks_defer_unreadable_slots_and_resume_in_coarse_order(
        conn, data_dir, write_meta, write_media, monkeypatch):
    write_meta("likes", FIRST, count=1)
    write_media(FIRST, 1, b"video", extension="mp4")
    ingest(conn, data_dir)
    attempted = []
    corrupt = {0}

    class Video:
        duration = 10.0

        def __init__(self, path):
            pass

        def frame(self, seconds):
            slot = int(seconds)
            attempted.append(slot)
            return None if slot in corrupt else slot

    monkeypatch.setattr(frames, "OpenCvVideo", Video)
    monkeypatch.setattr(embed, "load_qwen", lambda: SimpleNamespace(encode=lambda images: [[0.5] * 2048 for _ in images]))
    monkeypatch.setattr(embed, "shrink", lambda frame: frame)
    monkeypatch.setattr(embed, "free_gpu", lambda: None)
    monkeypatch.setattr(tagger, "pixai_predictor", lambda: lambda frame: [])

    assert cli.main(["frames", "--chunk", "3"]) == 75
    assert conn.execute("SELECT slot FROM frame_qwen ORDER BY slot").fetchall() == [(2,), (4,), (8,)]
    assert conn.execute("SELECT slot FROM frame_taggings ORDER BY slot").fetchall() == [(2,), (4,), (8,)]
    assert cli.main(["frames", "--chunk", "3"]) == 75
    assert attempted.count(0) == 1
    assert cli.main(["frames", "--limit", "1"]) == 0
    assert attempted.count(0) == 2
    assert cli.main(["frames", "--chunk", "3"]) == 0
    assert conn.execute("SELECT count(*) FROM frame_qwen").fetchone() == (9,)
    assert conn.execute("SELECT count(*) FROM frame_taggings").fetchone() == (9,)

    corrupt.clear()
    conn.execute("UPDATE frame_read_failures SET failed_at = now() - interval '2 hours'")
    assert cli.main(["frames", "--chunk", "3"]) == 0
    assert conn.execute("SELECT count(*) FROM frame_qwen").fetchone() == (10,)
    assert conn.execute("SELECT count(*) FROM frame_taggings").fetchone() == (10,)


def test_cpu_search_and_serve_use_the_configured_device(conn, data_dir, monkeypatch):
    from xsaved import web

    def unexpected():
        pytest.fail("CPU mode queried CUDA availability")

    devices = []

    class Transformer:
        def __init__(self, name, *, revision, device, **kwargs):
            devices.append(device)
            self.size = 768 if name == embed.RURI[0] else 2048

        def encode(self, texts):
            return [[1.0] * self.size for _ in texts]

    monkeypatch.setenv("XSAVED_DEVICE", "cpu")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        bfloat16=object(), cuda=SimpleNamespace(is_available=unexpected)))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Transformer))
    monkeypatch.setattr(embed, "resident", lambda model: model)
    monkeypatch.setattr(web, "serve", lambda *args: None)

    assert cli.main(["search", "test", "--mode", "ruri"]) == 0
    assert cli.main(["serve", "--preload"]) == 0
    assert devices == ["cpu", "cpu", "cpu"]
