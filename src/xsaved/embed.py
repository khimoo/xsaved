import fcntl
import gc
import hashlib
import os
import sys
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from math import isfinite
from pathlib import Path
from threading import Lock, Timer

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
    上限を変えても、計算し直すのは上限を超えるツイートだけになる。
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


def embed_tweets(conn: psycopg.Connection, table: str, model_label: str, inputs: dict[int, str],
                 load_encoder: Callable[[], Encoder], batch_size: int = 32) -> tuple[int, list[int]]:
    """入力が変わったツイートを埋め込み、計算できた件数と、ベクトルが None だったツイートを返す。"""
    # 下の INSERT は入力のあるツイートしか更新しないので、入力がなくなったツイートのベクトルをここで消す。
    # 残すと、本文がなくなったツイートや連鎖から外れたツイートが、古いベクトルで検索に出続ける。
    conn.execute(f"DELETE FROM {table} WHERE NOT (tweet_id = ANY(%s))", (list(inputs),))
    stored = dict(conn.execute(f"SELECT tweet_id, input_hash FROM {table}").fetchall())
    todo = [(t, text, input_hash(model_label, text)) for t, text in inputs.items()]
    todo = [item for item in todo if stored.get(item[0]) != item[2]]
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


def embed_images(conn: psycopg.Connection, data_dir: Path, model_label: str,
                 load_encoder: Callable[[], Encoder]) -> int:
    stored = dict(conn.execute("SELECT sha256, input_hash FROM image_qwen").fetchall())
    images = conn.execute(
        "SELECT i.sha256, min(m.path) FROM images i JOIN media m USING (sha256) GROUP BY i.sha256 ORDER BY i.sha256"
    ).fetchall()
    done = 0
    encode = None
    # 一枚ずつ記録するので、途中で止めても次の実行は残りから始まる。
    for sha256, path in images:
        digest = input_hash(model_label, sha256, str(IMAGE_SIDE))
        if stored.get(sha256) == digest:
            continue
        if encode is None:
            encode = load_encoder()
        (vector,) = encode([data_dir / "media" / path])
        conn.execute(
            "INSERT INTO image_qwen (sha256, embedding, model, input_hash) VALUES (%s, %s::vector, %s, %s)"
            " ON CONFLICT (sha256) DO UPDATE SET embedding = EXCLUDED.embedding, model = EXCLUDED.model,"
            " input_hash = EXCLUDED.input_hash, embedded_at = now()",
            (sha256, vector_literal(vector), model_label, digest),
        )
        done += 1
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


@contextmanager
def gpu_lock(path: str | None) -> Iterator[None]:
    """path のファイルに排他ロックを取り、GPU を使う計算を、ほかの実行と順番にする。

    ほかのユーザーの実行や、手で始めた実行と同時にモデルを VRAM に載せると、どちらかが足りなくなる。
    ロックファイルは読み取りで開くので、ほかのユーザーが作ったファイルでも使える。path が None なら何もしない。
    """
    if path is None:
        yield
        return
    with open(path) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"waiting for the GPU lock {path}", file=sys.stderr, flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def lazy_gpu_lock(path: str | None) -> Iterator[Callable[[], None]]:
    # 読み込み関数ごとに gpu_lock を取ると、ruri の後に Qwen を読む embed text は、同じファイルへの 2 回目の
    # flock で自分の持つロックを待って止まる。
    with ExitStack() as stack:
        acquired = False

        def acquire() -> None:
            nonlocal acquired
            if not acquired:
                stack.enter_context(gpu_lock(path))
                acquired = True

        yield acquire


class GpuBusy(RuntimeError):
    pass


def hold_gpu_lock(path: str | None):
    """path のファイルの排他ロックを待たずに取り、開いたファイルを返す。呼び出し元は、閉じるまでロックを持つ。

    ほかの実行がロックを持っていれば GpuBusy を投げる。path が None なら何もせず None を返す。
    """
    if path is None:
        return None
    lock = open(path)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise GpuBusy("GPU を使うほかの計算（夜間の埋め込みなど）が終わるまで、モデルを使う検索はできません。") from None
    return lock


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


def free_gpu() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def shrink(source):
    """画像のファイルか、動画から取り出したフレーム（PIL の画像）を、埋め込む大きさに縮める。"""
    from PIL import Image

    image = (source if isinstance(source, Image.Image) else Image.open(source)).convert("RGB")
    image.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
    return image


def run_embed_text(
    conn: psycopg.Connection, *, acquire: Callable[[], None] = lambda: None
) -> tuple[tuple[int, list[int]], tuple[int, list[int]]]:
    """ruri と Qwen3-VL-Embedding で本文を埋め込み、モデルごとに計算できた件数と、VRAM に収まらなかったツイートを返す。"""
    def load_ruri_encoder():
        acquire()
        import torch

        model = load_model(RURI)
        model.max_seq_length = RURI_MAX_TOKENS
        return length_aware(model, ((512, 32), (2048, 4)), torch.OutOfMemoryError)

    def load_qwen_encoder():
        acquire()
        import torch

        return length_aware(TextOnly(load_qwen()), ((512, 8),), torch.OutOfMemoryError)

    run_id = db.start_run(conn, "embed-text")
    try:
        ruri_inputs, qwen_inputs = tweet_inputs(conn)
        # 二つのモデルを同時に VRAM に載せないよう、一つずつ読み込んで解放する。
        if ruri_inputs:
            ruri_inputs = truncate_tokens(load_tokenizer(RURI), ruri_inputs, RURI_MAX_TOKENS)
        ruri = embed_tweets(conn, "tweet_ruri", label(RURI), ruri_inputs, load_ruri_encoder)
        if any(ruri):
            free_gpu()
        qwen = embed_tweets(conn, "tweet_qwen", label(QWEN), qwen_inputs, load_qwen_encoder, batch_size=8)
        if any(qwen):
            free_gpu()
    except BaseException as e:
        db.finish_run(conn, run_id, error=f"{type(e).__name__}: {e}")
        raise
    error = None
    if ruri[1] or qwen[1]:
        error = f"out of GPU memory for {len(ruri[1])} tweets with ruri, {len(qwen[1])} with qwen"
    db.finish_run(conn, run_id, error=error)
    return ruri, qwen


def run_embed_images(conn: psycopg.Connection, data_dir: Path, *, acquire: Callable[[], None] = lambda: None) -> int:
    def load_encoder():
        acquire()
        model = load_qwen()
        return lambda paths: model.encode([shrink(p) for p in paths])

    run_id = db.start_run(conn, "embed-images")
    try:
        done = embed_images(conn, data_dir, label(QWEN), load_encoder)
    except BaseException as e:
        db.finish_run(conn, run_id, error=f"{type(e).__name__}: {e}")
        raise
    db.finish_run(conn, run_id)
    return done


class QueryModels:
    def __init__(self, lock_path: str | None, idle_seconds: float):
        if not isfinite(idle_seconds) or idle_seconds <= 0:
            raise ValueError("XSAVED_GPU_IDLE_SECONDS must be positive and finite")
        self.lock_path = lock_path
        self.idle_seconds = idle_seconds
        self.models = {}
        self.vectors = OrderedDict()
        self.handle = None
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
            if self.handle is None:
                self.handle = hold_gpu_lock(self.lock_path)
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
            try:
                free_gpu()
            finally:
                if self.handle is not None:
                    self.handle.close()
                    self.handle = None
