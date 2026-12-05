import pytest

from xsaved.embed import (
    RURI_DOCUMENT_PREFIX,
    embed_images,
    embed_tweets,
    GpuBusy,
    gpu_lock,
    hold_gpu_lock,
    length_aware,
    truncate_tokens,
    tweet_inputs,
)
from xsaved.ingest import ingest
from xsaved.ocr import run_ocr
from xsaved.search import rrf, search, similar

L, M, N, Q = (1_900_000_000_000_000_060 + i for i in range(4))


def axis(index, size):
    """index 番目の軸の方向を向いた単位ベクトル。コサイン距離が 0 か 1 になるので順位を作りやすい。"""
    vector = [0.0] * size
    vector[index] = 1.0
    return vector


def near(index, size, weight=0.9):
    vector = [0.1] * size
    vector[index] = weight
    return vector


def setup_tweets(conn, data_dir, write_meta, write_media):
    write_meta("likes", L, content="猫の写真", count=1)
    write_meta("likes", M, content="これ便利")
    write_meta("likes", Q, quote_id=M, content="便利な道具", count=1)
    write_meta("likes", N, content="まったく関係ない話")
    write_media(L, 1, b"cat")
    write_media(Q, 1, b"tool")
    ingest(conn, data_dir)


def embed_all(conn, data_dir):
    ruri, qwen = tweet_inputs(conn)
    order = {L: 0, M: 1, N: 2, Q: 3}
    # 入力の順は決まっていないので、入力の文字列からツイートを引いて軸を決める。
    ruri_vectors = {text: axis(order[t], 768) for t, text in ruri.items()}
    qwen_vectors = {text: axis(order[t], 2048) for t, text in qwen.items()}
    embed_tweets(conn, "tweet_ruri", "ruri", ruri, lambda: lambda texts: [ruri_vectors[t] for t in texts])
    embed_tweets(conn, "tweet_qwen", "qwen", qwen, lambda: lambda texts: [qwen_vectors[t] for t in texts])
    images = {"cat": axis(10, 2048), "tool": axis(11, 2048)}
    embed_images(conn, data_dir, "qwen", lambda: lambda paths: [images[p.read_bytes().decode()] for p in paths])


def test_ocr_reads_each_image_once_and_updates_search_text(conn, data_dir, write_meta, write_media):
    setup_tweets(conn, data_dir, write_meta, write_media)
    read = []

    def reader(path):
        read.append(path.name)
        return f"OCR:{path.read_bytes().decode()}"

    assert run_ocr(conn, data_dir, lambda: reader, engine="fake") == 2
    assert run_ocr(conn, data_dir, lambda: reader, engine="fake") == 0
    assert sorted(read) == [f"{L}_1.jpg", f"{Q}_1.jpg"]
    texts = dict(conn.execute("SELECT id, search_text FROM tweets").fetchall())
    assert texts[M] == "これ便利\n便利な道具\nOCR:tool\n@author Author\n@author Author"


def test_embeddings_are_recomputed_only_when_input_changes(conn, data_dir, write_meta, write_media):
    setup_tweets(conn, data_dir, write_meta, write_media)
    encoded = []

    def encode(texts):
        encoded.extend(texts)
        return [axis(0, 768) for _ in texts]

    ruri, _ = tweet_inputs(conn)
    # 引用元 Q も、いいねしたツイートと別に自分のベクトルを持つ。
    assert embed_tweets(conn, "tweet_ruri", "ruri", ruri, lambda: encode) == (4, [])
    assert embed_tweets(conn, "tweet_ruri", "ruri", ruri, lambda: encode) == (0, [])
    assert all(text.startswith(RURI_DOCUMENT_PREFIX) for text in encoded)

    run_ocr(conn, data_dir, lambda: lambda path: "読めた文字", engine="fake")
    ruri, qwen = tweet_inputs(conn)
    # 画像を持つ L と Q だけ入力が変わる。
    assert embed_tweets(conn, "tweet_ruri", "ruri", ruri, lambda: encode) == (2, [])
    assert qwen[Q] == "便利な道具\n読めた文字"
    assert qwen[M] == "これ便利"


def test_tweets_without_a_vector_are_reported_and_retried(conn, data_dir, write_meta, write_media):
    setup_tweets(conn, data_dir, write_meta, write_media)
    ruri, _ = tweet_inputs(conn)

    def encode(texts):
        return [None if text == ruri[N] else axis(0, 768) for text in texts]

    assert embed_tweets(conn, "tweet_ruri", "ruri", ruri, lambda: encode) == (3, [N])
    assert embed_tweets(conn, "tweet_ruri", "ruri", ruri, lambda: lambda texts: [axis(0, 768) for _ in texts]) == (1, [])


def test_same_image_is_embedded_once(conn, data_dir, write_meta, write_media):
    write_meta("likes", L, content="a", count=1)
    write_meta("likes", M, content="b", count=1)
    write_media(L, 1, b"same")
    write_media(M, 1, b"same")
    ingest(conn, data_dir)
    calls = []
    assert embed_images(conn, data_dir, "qwen", lambda: lambda paths: calls.append(paths) or [axis(0, 2048)]) == 1
    assert len(calls) == 1


def test_rrf_orders_by_summed_reciprocal_rank():
    assert rrf([[1, 2], [2, 3]]) == [2, 1, 3]


def test_search_modes(conn, data_dir, write_meta, write_media):
    setup_tweets(conn, data_dir, write_meta, write_media)
    run_ocr(conn, data_dir, lambda: lambda path: "スクリーンショットの文字" if b"tool" in path.read_bytes() else "", engine="fake")
    embed_all(conn, data_dir)

    def ruri_query(text):
        return near(1, 768)

    def qwen_query(text):
        return near(11, 2048)

    # 引用元 Q の画像が当たると、Q を引用している M の順位になる。
    assert search(conn, "道具", "qwen3vl-image", ruri_query, qwen_query)[0] == M
    # 引用元 Q の本文が当たったときも、M の順位になる。
    assert search(conn, "道具", "ruri", lambda text: near(3, 768), qwen_query)[0] == M
    assert search(conn, "q", "ruri", ruri_query, qwen_query)[0] == M
    assert search(conn, "スクリーンショット", "fulltext", ruri_query, qwen_query) == [M]
    assert search(conn, "スクリーンショット", "rrf", ruri_query, qwen_query)[0] == M
    # 検索結果に出すのは、いいねしたツイートだけ。
    assert Q not in search(conn, "便利", "rrf", ruri_query, qwen_query)


def test_similar_excludes_source(conn, data_dir, write_meta, write_media):
    setup_tweets(conn, data_dir, write_meta, write_media)
    embed_all(conn, data_dir)
    assert L not in similar(conn, L, "rrf")
    assert set(similar(conn, L, "ruri")) == {M, N}


def test_length_aware_batches_long_inputs_alone():
    calls = []

    class Model:
        def encode(self, texts, batch_size):
            calls.append((len(texts), batch_size))
            return [[float(len(t))] for t in texts]

    encode = length_aware(Model(), ((3, 32), (10, 4)))
    vectors = encode(["a", "abcdef", "x" * 50, "bb"])
    # 入力の順に結果が並び、区分ごとにまとめる件数が変わる。
    assert vectors == [[1.0], [6.0], [50.0], [2.0]]
    assert sorted(calls) == [(1, 1), (1, 4), (2, 32)]


class OutOfMemory(Exception):
    pass


def test_length_aware_halves_batches_and_skips_inputs_that_never_fit():
    calls = []

    class Model:
        def encode(self, texts, batch_size):
            calls.append((len(texts), batch_size))
            # 一度に計算する文字数の合計が 10 を超えると、メモリが足りなくなる。
            for start in range(0, len(texts), batch_size):
                if sum(len(t) for t in texts[start:start + batch_size]) > 10:
                    raise OutOfMemory
            return [[float(len(t))] for t in texts]

    encode = length_aware(Model(), ((100, 4),), OutOfMemory)
    vectors = encode(["aaa", "bbb", "ccc", "dd", "x" * 20, "e"])
    assert vectors == [[3.0], [3.0], [3.0], [2.0], None, [1.0]]
    assert calls[:2] == [(6, 4), (6, 2)]
    assert calls[2:] == [(1, 1)] * 6


def test_truncate_tokens_cuts_at_a_token_boundary():
    class Tokenizer:
        def num_special_tokens_to_add(self):
            return 2

        def __call__(self, texts, add_special_tokens, return_offsets_mapping):
            # 1 文字を 1 トークンとし、絵文字だけを 2 トークンにする。
            def offsets(text):
                return [(i, i + 1) for i, c in enumerate(text) for _ in range(2 if c == "😀" else 1)]

            return {"offset_mapping": [offsets(text) for text in texts]}

    inputs = {1: "abcdef", 2: "ab", 3: "ab😀cd"}
    # 特殊トークンの 2 を除いて 3 トークンまで残す。絵文字は途中で切らず、丸ごと捨てる。
    assert truncate_tokens(Tokenizer(), inputs, 5) == {1: "abc", 2: "ab", 3: "ab"}


def test_gpu_lock_waits_for_the_holder(tmp_path):
    import fcntl
    import threading

    path = tmp_path / "gpu.lock"
    path.touch()
    acquired = threading.Event()

    def other_run():
        with gpu_lock(str(path)):
            acquired.set()

    with open(path) as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        thread = threading.Thread(target=other_run)
        thread.start()
        # 先に取った側が持っている間は、待ち続ける。
        assert not acquired.wait(0.5)
    thread.join(5)
    assert acquired.is_set()


def test_search_gives_up_the_gpu_lock_while_embedding_holds_it_and_keeps_it_once_taken(tmp_path):
    import threading

    path = tmp_path / "gpu.lock"
    path.touch()
    with gpu_lock(str(path)):
        with pytest.raises(GpuBusy):
            hold_gpu_lock(str(path))
    held = hold_gpu_lock(str(path))
    acquired = threading.Event()

    def nightly_embed():
        with gpu_lock(str(path)):
            acquired.set()

    thread = threading.Thread(target=nightly_embed)
    thread.start()
    # 検索がモデルを載せている間は、後から始まった埋め込みが待つ。
    assert not acquired.wait(0.5)
    held.close()
    thread.join(5)
    assert acquired.is_set()


def test_query_encoders_do_not_load_models_while_the_gpu_is_busy(tmp_path, monkeypatch):
    from xsaved import cli, embed

    path = tmp_path / "gpu.lock"
    path.touch()
    monkeypatch.setenv("XSAVED_GPU_LOCK", str(path))
    loaded = []
    monkeypatch.setattr(embed, "load_model", lambda model: loaded.append(model))
    ruri, _ = cli.query_encoders()
    with gpu_lock(str(path)):
        with pytest.raises(GpuBusy):
            ruri("猫")
    assert loaded == []


def test_text_vectors_are_removed_when_the_input_disappears(conn, data_dir, write_meta, write_media):
    write_meta("likes", L, content="", count=1)
    write_meta("likes", M, content="本文")
    write_media(L, 1, b"photo")
    ingest(conn, data_dir)
    ruri, _ = tweet_inputs(conn)
    # 本文も OCR の文字もないツイートは入力にしない。
    assert set(ruri) == {M}

    embed_tweets(conn, "tweet_ruri", "ruri", {L: "x", M: "y"}, lambda: lambda texts: [axis(0, 768) for _ in texts])
    embed_tweets(conn, "tweet_ruri", "ruri", ruri, lambda: lambda texts: [axis(0, 768) for _ in texts])
    assert [t for (t,) in conn.execute("SELECT tweet_id FROM tweet_ruri")] == [M]


def test_candidate_limit_defaults_to_100_but_can_be_unlimited(conn):
    from xsaved.embed import vector_literal

    ids = list(range(L, L + 125))
    conn.cursor().executemany(
        "INSERT INTO tweets (id, liked, metadata, media_count, search_text) VALUES (%s, true, '{}'::jsonb, 0, '猫')",
        [(tweet_id,) for tweet_id in ids],
    )
    for table, size in (("tweet_ruri", 768), ("tweet_qwen", 2048)):
        conn.cursor().executemany(
            f"INSERT INTO {table} (tweet_id, model, input_hash, embedding) VALUES (%s, 'test', 'test', %s::vector)",
            [(tweet_id, vector_literal(axis(0, size))) for tweet_id in ids],
        )
    for tweet_id in ids:
        sha = str(tweet_id)
        conn.execute("INSERT INTO images (sha256) VALUES (%s)", (sha,))
        conn.execute(
            "INSERT INTO media (tweet_id, num, path, kind, sha256, size) VALUES (%s, 1, 'test.jpg', 'photo', %s, 1)",
            (tweet_id, sha),
        )
        conn.execute(
            "INSERT INTO image_qwen (sha256, model, input_hash, embedding) VALUES (%s, 'test', 'test', %s::vector)",
            (sha, vector_literal(axis(0, 2048))),
        )
    for mode in ("fulltext", "ruri", "qwen3vl-text", "qwen3vl-image"):
        assert len(search(conn, "猫", mode, lambda _: axis(0, 768), lambda _: axis(0, 2048))) == 100
        assert search(conn, "猫", mode, lambda _: axis(0, 768), lambda _: axis(0, 2048), candidates=None) == ids
    for mode in ("ruri", "qwen3vl-text", "qwen3vl-image"):
        assert len(similar(conn, ids[0], mode)) == 99
        assert similar(conn, ids[0], mode, candidates=None) == ids[1:]

    import re

    from xsaved.web import ResultCache, more_results, render_page

    encoded = []

    def encode(size):
        def query(text):
            encoded.append(text)
            return axis(0, size)
        return query

    cache = ResultCache()
    page = render_page(conn, {"q": "猫"}, encode(768), encode(2048), cache)
    token = re.search(r'data-result="([^"]+)"', page)[1]
    assert page.count("<article>") == 100
    assert len(encoded) == 3
    for mode in ("fulltext", "ruri", "qwen3vl-text", "qwen3vl-image"):
        shown = 20
        for offset in range(20, 125, 20):
            batch = more_results(conn, cache, {"result": token, "mode": mode, "offset": str(offset)})
            shown += batch["html"].count("<article>")
            assert batch["total"] == 125
        assert shown == 125
    assert len(encoded) == 3


def test_unlimited_candidates_keep_unique_liked_owners_and_exclude_source(conn, data_dir, write_meta, write_media):
    setup_tweets(conn, data_dir, write_meta, write_media)
    embed_all(conn, data_dir)
    write_meta("likes", L, quote_id=N, content="猫の写真", count=1)
    ingest(conn, data_dir)
    for mode in ("ruri", "qwen3vl-text", "qwen3vl-image", "rrf"):
        found = search(conn, "道具", mode, lambda _: near(3, 768), lambda _: near(11, 2048), candidates=None)
        assert len(found) == len(set(found))
        assert set(found) <= {L, M, N}
        assert M in found
        related = similar(conn, L, mode, candidates=None)
        assert len(related) == len(set(related))
        assert L not in related and Q not in related


def test_search_filters_membership_before_candidate_limit(conn):
    from xsaved.embed import vector_literal
    from xsaved.search import fulltext

    others = list(range(L, L + 105))
    bookmark, both, context = L + 200, L + 201, L + 202
    for tweet_id in others + [bookmark, both, context]:
        conn.execute("INSERT INTO tweets (id, liked, bookmarked, metadata, media_count, search_text)"
                     " VALUES (%s, %s, %s, '{\"content\":\"猫\"}', 1, '猫')",
                     (tweet_id, tweet_id in others or tweet_id == both, tweet_id in (bookmark, both)))
        for table, size in (("tweet_ruri", 768), ("tweet_qwen", 2048)):
            conn.execute(f"INSERT INTO {table} (tweet_id, model, input_hash, embedding)"
                         " VALUES (%s, 'test', 'test', %s::vector)",
                         (tweet_id, vector_literal(axis(0 if tweet_id in others else 1, size))))
        sha = str(tweet_id)
        conn.execute("INSERT INTO images (sha256) VALUES (%s)", (sha,))
        conn.execute("INSERT INTO media VALUES (%s, 1, 'test.jpg', 'photo', %s, 1)", (tweet_id, sha))
        conn.execute("INSERT INTO image_qwen (sha256, model, input_hash, embedding)"
                     " VALUES (%s, 'test', 'test', %s::vector)",
                     (sha, vector_literal(axis(0 if tweet_id in others else 1, 2048))))
    encoders = (lambda _: axis(0, 768), lambda _: axis(0, 2048))
    for mode in ("ruri", "qwen3vl-text", "qwen3vl-image", "fulltext", "rrf"):
        assert set(search(conn, "猫", mode, *encoders, source="bookmarks")) == {bookmark, both}
        assert set(search(conn, "猫", mode, *encoders, source="likes")) <= set(others + [both])
        assert context not in search(conn, "猫", mode, *encoders, source="all", candidates=None)
    assert fulltext(conn, "猫", source="bookmarks") == [bookmark, both]
    for mode in ("ruri", "qwen3vl-text", "qwen3vl-image", "rrf"):
        assert set(similar(conn, others[0], mode, source="bookmarks")) == {bookmark, both}
        assert similar(conn, bookmark, mode, source="bookmarks") == [both]
        assert len(similar(conn, bookmark, mode, source="likes")) == 100


def test_similar_uses_filtered_out_origins_full_chain(conn, data_dir, write_meta, write_media):
    write_meta("likes", L, content="origin", reply_id=Q)
    write_meta("replies", Q, content="parent")
    write_meta("quotes", N, quote_id=Q, content="quoted", count=1)
    write_meta("bookmarks", M, content="target", count=1)
    write_media(N, 1, b"shared")
    write_media(M, 1, b"shared")
    ingest(conn, data_dir)
    for table, size in (("tweet_ruri", 768), ("tweet_qwen", 2048)):
        embed_tweets(conn, table, "test", {N: "quoted", M: "target"}, lambda: lambda texts: [axis(0, size) for _ in texts])
    embed_images(conn, data_dir, "test", lambda: lambda paths: [axis(0, 2048) for _ in paths])
    for mode in ("ruri", "qwen3vl-text", "qwen3vl-image", "rrf"):
        assert similar(conn, L, mode, source="bookmarks") == [M]
        assert search(conn, "quoted", mode, lambda _: axis(0, 768), lambda _: axis(0, 2048), source="likes") == [L]


def test_membership_changes_do_not_repeat_ocr_or_embeddings(conn, data_dir, write_meta, write_media):
    write_meta("likes", L, content="text", count=1)
    write_media(L, 1, b"shared")
    ingest(conn, data_dir)
    assert run_ocr(conn, data_dir, lambda: lambda path: "OCR", engine="test") == 1

    def embed():
        ruri, qwen = tweet_inputs(conn)
        return (embed_tweets(conn, "tweet_ruri", "test", ruri, lambda: lambda texts: [axis(0, 768) for _ in texts]),
                embed_tweets(conn, "tweet_qwen", "test", qwen, lambda: lambda texts: [axis(0, 2048) for _ in texts]),
                embed_images(conn, data_dir, "test", lambda: lambda paths: [axis(0, 2048) for _ in paths]))

    assert embed() == ((1, []), (1, []), 1)
    before = conn.execute("SELECT embedded_at FROM tweet_ruri").fetchall()
    write_meta("bookmarks", L, content="text", count=1)
    write_meta("bookmarks", M, content="", count=1)
    write_media(M, 1, b"shared")
    ingest(conn, data_dir)
    assert run_ocr(conn, data_dir, lambda: lambda path: "OCR", engine="test") == 0
    assert embed() == ((1, []), (1, []), 0)
    assert conn.execute("SELECT embedded_at FROM tweet_ruri WHERE tweet_id = %s", (L,)).fetchall() == before
    assert conn.execute("SELECT count(*) FROM images").fetchone() == (1,)
    assert conn.execute("SELECT count(*) FROM media").fetchone() == (2,)


def test_cli_search_and_similar_source_options(conn, data_dir, write_meta, monkeypatch, capsys):
    from xsaved import cli

    write_meta("likes", L, content="猫")
    write_meta("bookmarks", M, content="猫")
    ingest(conn, data_dir)
    ruri, _ = tweet_inputs(conn)
    embed_tweets(conn, "tweet_ruri", "test", ruri, lambda: lambda texts: [axis(0, 768) for _ in texts])
    monkeypatch.setattr(cli, "query_encoders", lambda: (lambda _: axis(0, 768), lambda _: axis(0, 2048)))
    assert cli.main(["search", "猫", "--mode", "fulltext", "--source", "bookmarks"]) == 0
    output = capsys.readouterr().out
    assert f"/status/{M}" in output and f"/status/{L}" not in output
    assert cli.main(["similar", str(M), "--mode", "ruri", "--source", "likes"]) == 0
    output = capsys.readouterr().out
    assert f"/status/{L}" in output and f"/status/{M}" not in output
    assert cli.main(["search", "猫", "--mode", "fulltext"]) == 0
    output = capsys.readouterr().out
    assert f"/status/{M}" in output and f"/status/{L}" in output


@pytest.mark.parametrize("args", [("embed", "text"), ("embed", "images"), ("tag",), ("ocr",), ("frames",)])
def test_empty_compute_commands_skip_model_loads_and_gpu_lock(conn, data_dir, tmp_path, monkeypatch, args):
    import fcntl
    from concurrent.futures import ThreadPoolExecutor

    from xsaved import cli, embed, ocr, tagger

    def unexpected(*args, **kwargs):
        pytest.fail("attempted to load a model or tokenizer with no work")

    for module, name in ((embed, "load_model"), (embed, "load_qwen"), (embed, "load_tokenizer"),
                         (tagger, "pixai_predictor"), (ocr, "rapidocr_reader")):
        monkeypatch.setattr(module, name, unexpected, raising=name != "load_tokenizer")
    lock_path = tmp_path / "gpu.lock"
    lock_path.touch()
    monkeypatch.setenv("XSAVED_GPU_LOCK", str(lock_path))

    with ThreadPoolExecutor(max_workers=1) as worker:
        with lock_path.open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert worker.submit(cli.main, list(args)).result(timeout=3) == 0


def test_embed_tweets_loads_encoder_once_for_pending_input(conn, data_dir, write_meta):
    write_meta("likes", L, content="text")
    ingest(conn, data_dir)
    loads = []

    def load():
        loads.append(True)
        return lambda texts: [axis(0, 768) for _ in texts]

    assert embed_tweets(conn, "tweet_ruri", "test", {L: "text"}, load) == (1, [])
    assert embed_tweets(conn, "tweet_ruri", "test", {L: "text"}, load) == (0, [])
    assert loads == [True]


def test_query_encoders_reuse_the_vector_of_the_same_query(monkeypatch):
    # 検索ページは同じ語を列ごとに埋め込む。CPU のサーバーでは Qwen が遅いので、同じ語は 1 回だけ推論する。
    from xsaved import cli, embed

    calls = []

    class Model:
        def encode(self, texts):
            calls.append(texts[0])
            return [[0.5, 0.25]]

    monkeypatch.delenv("XSAVED_GPU_LOCK", raising=False)
    monkeypatch.setattr(embed, "load_model", lambda model: Model())
    monkeypatch.setattr(embed, "load_qwen", lambda: None)
    monkeypatch.setattr(embed, "resident", lambda model: model)
    monkeypatch.setattr(embed, "TextOnly", lambda _: Model())
    ruri, qwen = cli.query_encoders()
    assert list(qwen("猫")) == [0.5, 0.25]
    assert list(qwen("猫")) == [0.5, 0.25]
    qwen("犬")
    ruri("猫")
    ruri("猫")
    assert calls == ["猫", "犬", "猫"]
