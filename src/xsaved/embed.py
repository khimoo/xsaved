import gc
import hashlib
import os
import sys
from collections import OrderedDict
from collections.abc import Callable, Sequence
from itertools import islice
from math import isfinite
from pathlib import Path
from threading import Lock, Timer
from typing import NamedTuple

import psycopg

from . import db

RURI = ("cl-nagoya/ruri-v3-310m", "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3")
QWEN = ("Qwen/Qwen3-VL-Embedding-2B", "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda")
# RX 6600 の VRAM で収まる大きさ。測定は docs/design.md の「埋め込み」の節。
QWEN_TEXT_LIMIT = 2000
# モデルの上限は 8,192 トークンだが、この GPU では省メモリのアテンションが使えず、8,192 トークンの
# アテンションの行列だけで 3 GiB 要って VRAM に収まらない。4,096 トークンなら 0.75 GiB で済む。
RURI_MAX_TOKENS = 4096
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
    """ツイートごとの、ruri と Qwen3-VL-Embedding の本文の入力を返す。

    いいねしたツイートも引用元も、そのツイート自身の本文と、自分の画像の OCR の文字だけを入力にする。
    連鎖をつながないので、長い引用元にいいねしたツイートの本文が埋もれない。検索で当たったツイートは、
    それを連鎖に持つ、いいねしたツイートとして結果に出す（search.py）。本文も OCR の文字もないツイートは
    除く。空の入力からは全件が同じベクトルになり、どの検索でも同じ順位にまとまって並ぶからである。
    """
    texts = {}
    for tweet_id, content, ocr in conn.execute(
        """
        SELECT t.id, coalesce(t.metadata->>'content', ''),
               coalesce(string_agg(i.ocr_text, E'\\n' ORDER BY m.num) FILTER (WHERE i.ocr_text <> ''), '')
        FROM tweets t
        LEFT JOIN media m ON m.tweet_id = t.id AND m.kind = 'photo'
        LEFT JOIN images i ON i.sha256 = m.sha256
        GROUP BY t.id
        ORDER BY t.id
        """
    ):
        if text := "\n".join(part for part in (content, ocr) if part):
            texts[tweet_id] = text
    ruri = {t: RURI_DOCUMENT_PREFIX + text for t, text in texts.items()}
    qwen = {t: text[:QWEN_TEXT_LIMIT] for t, text in texts.items()}
    return ruri, qwen


def truncate_tokens(tokenizer, inputs: dict[int, str], limit: int) -> dict[int, str]:
    """特殊トークンを含めて limit トークンに収まるよう、入力の文字列の末尾を切る。

    モデルに切らせず文字列を切るのは、入力のハッシュが実際の入力を表すようにするため。
    切り捨てた部分だけが変わったツイートのベクトルは再利用できる。
    """
    keep = limit - tokenizer.num_special_tokens_to_add()
    tweet_ids = list(inputs)
    encoded = tokenizer([inputs[t] for t in tweet_ids], add_special_tokens=False, return_offsets_mapping=True)
    truncated = {}
    for tweet_id, offsets in zip(tweet_ids, encoded["offset_mapping"]):
        text = inputs[tweet_id]
        # 最初に捨てるトークンの始まりで切る。1 文字が複数のトークンになる場合も、その文字ごと捨てる。
        truncated[tweet_id] = text if len(offsets) <= keep else text[:offsets[keep][0]]
    return truncated


class TextInput(NamedTuple):
    tweet_id: int
    text: str
    digest: str


def stored_text_inputs(conn: psycopg.Connection, table: str, tweet_ids: Sequence[int]) -> dict[int, str]:
    # 入力が消えたツイートが古いベクトルで検索に出続けないようにする。
    conn.execute(f"DELETE FROM {table} WHERE NOT (tweet_id = ANY(%s))", (list(tweet_ids),))
    return dict(conn.execute(f"SELECT tweet_id, input_hash FROM {table}").fetchall())


def embed_tweets(conn: psycopg.Connection, table: str, model_label: str, inputs: dict[int, str],
                 load_encoder: Callable[[], Encoder], batch_size: int = 32) -> tuple[int, list[int]]:
    stored = stored_text_inputs(conn, table, list(inputs))
    pending = [TextInput(t, text, input_hash(model_label, text)) for t, text in inputs.items()]
    return write_text_embeddings(conn, table, model_label,
                                 [item for item in pending if item.digest != stored.get(item.tweet_id)],
                                 load_encoder, batch_size)


def write_text_embeddings(conn: psycopg.Connection, table: str, model_label: str, todo: list[TextInput],
                          load_encoder: Callable[[], Encoder], batch_size: int) -> tuple[int, list[int]]:
    if not todo:
        return 0, []
    encode = load_encoder()
    done = 0
    failed = []
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        vectors = encode([text for _, text, _ in chunk])
        rows = [(t, vector_literal(v), model_label, h) for (t, _, h), v in zip(chunk, vectors) if v is not None]
        failed += [t for (t, _, _), v in zip(chunk, vectors) if v is None]
        with conn.cursor() as cursor:
            cursor.executemany(
                f"INSERT INTO {table} (tweet_id, embedding, model, input_hash) VALUES (%s, %s::vector, %s, %s)"
                " ON CONFLICT (tweet_id) DO UPDATE SET embedding = EXCLUDED.embedding, model = EXCLUDED.model,"
                " input_hash = EXCLUDED.input_hash, embedded_at = now()",
                rows,
            )
        done += len(rows)
    return done, failed


def read_image(path: Path):
    from PIL import Image

    try:
        with Image.open(path) as image:
            return image.copy()
    except (OSError, Image.DecompressionBombError) as error:
        print(f"could not read image {path.name}: {error}", file=sys.stderr)
        return None


def embed_images(conn: psycopg.Connection, data_dir: Path, model_label: str,
                 load_encoder: Callable[[], Encoder], *, limit: int | None = None,
                 prepare: Callable = lambda path: path) -> int:
    if limit == 0:
        return 0
    images = conn.execute(
        "SELECT i.sha256, min(m.path), e.input_hash FROM images i JOIN media m USING (sha256)"
        " LEFT JOIN image_qwen e USING (sha256)"
        " GROUP BY i.sha256, e.input_hash ORDER BY i.sha256"
    )
    done = 0
    encode = None
    # 一枚ずつ記録するので、途中で止めても次の実行は残りから始まる。
    for sha256, path, stored in images:
        digest = input_hash(model_label, sha256, str(IMAGE_SIDE))
        if stored == digest:
            continue
        image = prepare(data_dir / "media" / path)
        if image is None:
            continue
        if encode is None:
            encode = load_encoder()
        (vector,) = encode([image])
        conn.execute(
            "INSERT INTO image_qwen (sha256, embedding, model, input_hash) VALUES (%s, %s::vector, %s, %s)"
            " ON CONFLICT (sha256) DO UPDATE SET embedding = EXCLUDED.embedding, model = EXCLUDED.model,"
            " input_hash = EXCLUDED.input_hash, embedded_at = now()",
            (sha256, vector_literal(vector), model_label, digest),
        )
        done += 1
        if done == limit:
            break
    return done


def length_aware(model, limits: tuple[tuple[int, int], ...],
                 out_of_memory: type[BaseException] | tuple[type[BaseException], ...] = ()) -> Encoder:
    """文字数の区分ごとにまとめる件数を変えて埋め込む関数を返す。

    この GPU ではアテンションのメモリが入力の長さの 2 乗で増えるので、長い入力ほど少ない件数でまとめる。
    limits は (文字数の上限, まとめる件数) の組で、どの上限も超える入力は 1 件ずつ計算する。

    out_of_memory の例外が起きたら、まとめる件数を半分にしてやり直す。1 件ずつでも収まらない入力は
    ベクトルを None にして、残りの入力の計算を続ける。
    """
    def encode_batches(texts, size):
        while size > 1:
            try:
                return list(model.encode(texts, batch_size=size))
            except out_of_memory:
                pass
            # except の中では、失敗した計算のテンソルをトレースバックがまだ参照しているので、抜けてから片付ける。
            gc.collect()
            size //= 2
        vectors = []
        for text in texts:
            try:
                vectors.append(model.encode([text], batch_size=1)[0])
                continue
            except out_of_memory:
                pass
            gc.collect()
            vectors.append(None)
        return vectors

    def encode(texts):
        texts = list(texts)
        vectors = [None] * len(texts)
        buckets: dict[int, list[int]] = {}
        for index, text in enumerate(texts):
            size = next((batch for limit, batch in limits if len(text) <= limit), 1)
            buckets.setdefault(size, []).append(index)
        for size, indexes in buckets.items():
            for index, vector in zip(indexes, encode_batches([texts[i] for i in indexes], size)):
                vectors[index] = vector
        return vectors
    return encode


def inference_device() -> str:
    """推論に使う PyTorch のデバイスを返す。CUDA が使えなければ CPU に落とす。"""
    if device := os.environ.get("XSAVED_DEVICE"):
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model: tuple[str, str], **kwargs):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model[0], revision=model[1], device=inference_device(), **kwargs)


def load_tokenizer(model: tuple[str, str]):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model[0], revision=model[1])


def load_qwen():
    import torch

    return load_model(QWEN, model_kwargs={"dtype": torch.bfloat16})


def resident(model):
    """CPU で推論するとき、ファイルから mmap した重みをプロセスのメモリに写して返す。

    safetensors の重みはファイルの mmap のままだと、ページキャッシュに数えられ、プロセスが使うメモリに出ない。
    Oracle Cloud の Always Free は、メモリの使用率も 20% 未満が 7 日続くとインスタンスを回収しうるので、
    検索サーバーが実際に使う重みをメモリに置き、使用率に出るようにする。GPU では重みを VRAM に移すので何もしない。
    """
    if inference_device() != "cpu":
        return model
    import torch

    with torch.no_grad():
        for module in model.modules():
            for name, parameter in list(module._parameters.items()):
                if parameter is not None:
                    parameter.data = parameter.data.clone()
            for name, buffer in list(module._buffers.items()):
                if buffer is not None:
                    module._buffers[name] = buffer.clone()
    return model


class TextOnly:
    """渡した文字列を、常にテキストとして埋め込む。

    sentence-transformers は、画像や動画も扱うモデルでは、空白のない URL だけの文字列を、拡張子や
    ドメイン（youtu.be など）から画像や動画とみなし、取得して埋め込もうとする。本文が URL だけの
    ツイートもテキストとして扱うため、{"text": ...} の形で渡す。普通の文字列では結果は変わらない。
    """

    def __init__(self, model):
        self.model = model

    def encode(self, texts, **kwargs):
        return self.model.encode([{"text": text} for text in texts], **kwargs)


def free_gpu(device: str | None = None) -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and (device or inference_device()).startswith("cuda"):
        torch.cuda.empty_cache()


def shrink(source):
    """画像のファイルか、動画から取り出したフレーム（PIL の画像）を、埋め込む大きさに縮める。"""
    from PIL import Image

    image = (source if isinstance(source, Image.Image) else Image.open(source)).convert("RGB")
    image.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
    return image


class TextWork(NamedTuple):
    ruri: list[TextInput]
    qwen: list[TextInput]
    count: int


def pending_text(conn: psycopg.Connection, limit: int | None) -> TextWork:
    if limit == 0:
        return TextWork([], [], 0)
    ruri_inputs, qwen_inputs = tweet_inputs(conn)
    stored_ruri = stored_text_inputs(conn, "tweet_ruri", list(ruri_inputs))
    stored_qwen = stored_text_inputs(conn, "tweet_qwen", list(qwen_inputs))
    ruri_label, qwen_label = label(RURI), label(QWEN)

    def candidates():
        for tweet_id, text in ruri_inputs.items():
            ruri = TextInput(tweet_id, text, input_hash(ruri_label, text))
            qwen_text = qwen_inputs[tweet_id]
            qwen = TextInput(tweet_id, qwen_text, input_hash(qwen_label, qwen_text))
            # 同じモデルで全文のハッシュが一致すれば、トークン化済みの入力も同じ。
            needs_ruri = ruri.digest != stored_ruri.get(tweet_id)
            needs_qwen = qwen.digest != stored_qwen.get(tweet_id)
            if needs_ruri or needs_qwen:
                yield ruri if needs_ruri else None, qwen if needs_qwen else None

    tokenizer = None
    work = candidates()
    ruri_pending, qwen_pending = [], []
    count = 0
    while limit is None or count < limit:
        size = 32 if limit is None else min(32, limit - count)
        batch = list(islice(work, size))
        if not batch:
            break
        raw = {ruri.tweet_id: ruri.text for ruri, _ in batch if ruri is not None}
        if raw:
            if tokenizer is None:
                tokenizer = load_tokenizer(RURI)
            truncated = truncate_tokens(tokenizer, raw, RURI_MAX_TOKENS)
        for ruri, qwen in batch:
            if ruri is not None:
                text = truncated[ruri.tweet_id]
                digest = input_hash(ruri_label, text)
                ruri = TextInput(ruri.tweet_id, text, digest) if digest != stored_ruri.get(ruri.tweet_id) else None
            if ruri is not None:
                ruri_pending.append(ruri)
            if qwen is not None:
                qwen_pending.append(qwen)
            if ruri is not None or qwen is not None:
                count += 1
    return TextWork(ruri_pending, qwen_pending, count)


class TextResult(NamedTuple):
    ruri: tuple[int, list[int]]
    qwen: tuple[int, list[int]]
    count: int


def run_embed_text(conn: psycopg.Connection, *, limit: int | None = None) -> TextResult:
    def load_ruri_encoder():
        import torch

        model = load_model(RURI)
        model.max_seq_length = RURI_MAX_TOKENS
        return length_aware(model, ((512, 32), (2048, 4)), torch.OutOfMemoryError)

    def load_qwen_encoder():
        import torch

        return length_aware(TextOnly(load_qwen()), ((512, 8),), torch.OutOfMemoryError)

    run_id = db.start_run(conn, "embed-text")
    try:
        work = pending_text(conn, limit)
        ruri = write_text_embeddings(conn, "tweet_ruri", label(RURI), work.ruri, load_ruri_encoder, batch_size=32)
        if any(ruri):
            free_gpu()
        qwen = write_text_embeddings(conn, "tweet_qwen", label(QWEN), work.qwen, load_qwen_encoder, batch_size=8)
        if any(qwen):
            free_gpu()
    except BaseException as e:
        db.finish_run(conn, run_id, error=f"{type(e).__name__}: {e}")
        raise
    error = None
    if ruri[1] or qwen[1]:
        error = f"out of GPU memory for {len(ruri[1])} tweets with ruri, {len(qwen[1])} with qwen"
    db.finish_run(conn, run_id, error=error)
    return TextResult(ruri, qwen, work.count)


def run_embed_images(conn: psycopg.Connection, data_dir: Path, *, limit: int | None = None) -> int:
    def load_encoder():
        model = load_qwen()
        return lambda images: model.encode([shrink(image) for image in images])

    run_id = db.start_run(conn, "embed-images")
    try:
        done = embed_images(conn, data_dir, label(QWEN), load_encoder, limit=limit, prepare=read_image)
    except BaseException as e:
        db.finish_run(conn, run_id, error=f"{type(e).__name__}: {e}")
        raise
    db.finish_run(conn, run_id)
    return done


class QueryModels:
    def __init__(self, idle_seconds: float):
        if not isfinite(idle_seconds) or idle_seconds <= 0:
            raise ValueError("XSAVED_GPU_IDLE_SECONDS must be positive and finite")
        self.idle_seconds = idle_seconds
        self.device = os.environ.get("XSAVED_DEVICE")
        self.models = {}
        self.vectors = OrderedDict()
        self.mutex = Lock()
        self.generation = 0
        self.timer = None

    def ruri(self, text):
        return self.encode("ruri", text, lambda: resident(load_model(RURI)))

    def qwen(self, text):
        return self.encode("qwen", text, lambda: TextOnly(resident(load_qwen())))

    def encode(self, name, text, loader):
        key = name, text
        with self.mutex:
            if key in self.vectors:
                self.vectors.move_to_end(key)
                return self.vectors[key]
            try:
                if name not in self.models:
                    self.models[name] = loader()
                vector = tuple(float(value) for value in self.models[name].encode([text])[0])
                self.vectors[key] = vector
                if len(self.vectors) > 64:
                    self.vectors.popitem(last=False)
                return vector
            finally:
                if self.timer is not None:
                    self.timer.cancel()
                self.generation += 1
                self.timer = Timer(self.idle_seconds, self.unload, (self.generation,))
                self.timer.daemon = True
                self.timer.start()

    def unload(self, generation):
        with self.mutex:
            if generation != self.generation:
                return
            self.models.clear()
            free_gpu(self.device)
