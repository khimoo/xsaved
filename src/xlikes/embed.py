import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import psycopg

from . import db
from .ingest import load_chains

RURI = ("cl-nagoya/ruri-v3-310m", "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3")
QWEN = ("Qwen/Qwen3-VL-Embedding-2B", "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda")
# RX 6600 の VRAM で収まる大きさ。測定は docs/design.md の「埋め込み」の節。
QWEN_TEXT_LIMIT = 2000
IMAGE_SIDE = 768
RURI_DOCUMENT_PREFIX = "検索文書: "
RURI_QUERY_PREFIX = "検索クエリ: "

Encoder = Callable[[Sequence], Sequence[Sequence[float]]]


def label(model: tuple[str, str]) -> str:
    return f"{model[0]}@{model[1]}"


def vector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(v):.7g}" for v in values) + "]"


def input_hash(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def tweet_inputs(conn: psycopg.Connection) -> tuple[dict[int, str], dict[int, str]]:
    """いいねしたツイートごとの、ruri と Qwen3-VL-Embedding の本文の入力を返す。"""
    contents, chains = load_chains(conn)
    search_texts = dict(conn.execute("SELECT id, search_text FROM tweets WHERE liked").fetchall())
    ruri = {t: RURI_DOCUMENT_PREFIX + search_texts[t] for t in chains}
    qwen = {t: "\n".join(contents[c] for c in chain if contents[c])[:QWEN_TEXT_LIMIT] for t, chain in chains.items()}
    return ruri, qwen


def embed_tweets(conn: psycopg.Connection, table: str, model_label: str, inputs: dict[int, str],
                 encode: Encoder, batch_size: int = 32) -> int:
    stored = dict(conn.execute(f"SELECT tweet_id, input_hash FROM {table}").fetchall())
    todo = [(t, text, input_hash(model_label, text)) for t, text in inputs.items()]
    todo = [item for item in todo if stored.get(item[0]) != item[2]]
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        vectors = encode([text for _, text, _ in chunk])
        with conn.cursor() as cursor:
            cursor.executemany(
                f"INSERT INTO {table} (tweet_id, embedding, model, input_hash) VALUES (%s, %s::vector, %s, %s)"
                " ON CONFLICT (tweet_id) DO UPDATE SET embedding = EXCLUDED.embedding, model = EXCLUDED.model,"
                " input_hash = EXCLUDED.input_hash, embedded_at = now()",
                [(t, vector_literal(v), model_label, h) for (t, _, h), v in zip(chunk, vectors)],
            )
    return len(todo)


def embed_images(conn: psycopg.Connection, data_dir: Path, model_label: str, encode: Encoder) -> int:
    stored = dict(conn.execute("SELECT sha256, input_hash FROM image_qwen").fetchall())
    images = conn.execute(
        "SELECT i.sha256, min(m.path) FROM images i JOIN media m USING (sha256) GROUP BY i.sha256 ORDER BY i.sha256"
    ).fetchall()
    done = 0
    # 一枚ずつ記録するので、途中で止めても次の実行は残りから始まる。
    for sha256, path in images:
        digest = input_hash(model_label, sha256, str(IMAGE_SIDE))
        if stored.get(sha256) == digest:
            continue
        (vector,) = encode([data_dir / "media" / path])
        conn.execute(
            "INSERT INTO image_qwen (sha256, embedding, model, input_hash) VALUES (%s, %s::vector, %s, %s)"
            " ON CONFLICT (sha256) DO UPDATE SET embedding = EXCLUDED.embedding, model = EXCLUDED.model,"
            " input_hash = EXCLUDED.input_hash, embedded_at = now()",
            (sha256, vector_literal(vector), model_label, digest),
        )
        done += 1
    return done


def length_aware(model, limits: tuple[tuple[int, int], ...]) -> Encoder:
    """文字数の区分ごとにまとめる件数を変えて埋め込む関数を返す。

    この GPU ではアテンションのメモリが入力の長さの 2 乗で増えるので、長い入力ほど少ない件数でまとめる。
    limits は (文字数の上限, まとめる件数) の組で、どの上限も超える入力は 1 件ずつ計算する。
    """
    def encode(texts):
        texts = list(texts)
        vectors = [None] * len(texts)
        buckets: dict[int, list[int]] = {}
        for index, text in enumerate(texts):
            size = next((batch for limit, batch in limits if len(text) <= limit), 1)
            buckets.setdefault(size, []).append(index)
        for size, indexes in buckets.items():
            for index, vector in zip(indexes, model.encode([texts[i] for i in indexes], batch_size=size)):
                vectors[index] = vector
        return vectors
    return encode


def load_model(model: tuple[str, str], **kwargs):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model[0], revision=model[1], device="cuda", **kwargs)


def load_qwen():
    import torch

    return load_model(QWEN, model_kwargs={"dtype": torch.bfloat16})


def free_gpu() -> None:
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def shrink(path: Path):
    from PIL import Image

    image = Image.open(path).convert("RGB")
    image.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
    return image


def run_embed_text(conn: psycopg.Connection) -> tuple[int, int]:
    run_id = db.start_run(conn, "embed-text")
    try:
        ruri_inputs, qwen_inputs = tweet_inputs(conn)
        # 二つのモデルを同時に VRAM に載せないよう、一つずつ読み込んで解放する。
        model = load_model(RURI)
        ruri_done = embed_tweets(conn, "tweet_ruri", label(RURI), ruri_inputs,
                                 length_aware(model, ((512, 32), (2048, 4))))
        model = None
        free_gpu()
        model = load_qwen()
        qwen_done = embed_tweets(conn, "tweet_qwen", label(QWEN), qwen_inputs,
                                 length_aware(model, ((512, 8),)), batch_size=8)
        model = None
        free_gpu()
    except BaseException as e:
        db.finish_run(conn, run_id, error=f"{type(e).__name__}: {e}")
        raise
    db.finish_run(conn, run_id)
    return ruri_done, qwen_done


def run_embed_images(conn: psycopg.Connection, data_dir: Path) -> int:
    run_id = db.start_run(conn, "embed-images")
    try:
        model = load_qwen()
        done = embed_images(conn, data_dir, label(QWEN), lambda paths: model.encode([shrink(p) for p in paths]))
    except BaseException as e:
        db.finish_run(conn, run_id, error=f"{type(e).__name__}: {e}")
        raise
    db.finish_run(conn, run_id)
    return done
