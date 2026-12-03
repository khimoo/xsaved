"""動画から一定の間隔でフレームを取り出し、画像と同じように埋め込みとタグ付けをする。"""
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import psycopg

from .embed import IMAGE_SIDE, input_hash, vector_literal

# 1 秒に 1 フレームを基本にし、長い動画は全体から等間隔に MAX_SLOTS 枚に抑える。短い動画からも MIN_SLOTS 枚は取る。
MIN_SLOTS = 4
MAX_SLOTS = 64
# 粗い間隔から順に計算する。どの段階の位置も、次の細かい段階の位置に含まれる。
STEPS = (8, 4, 2, 1)


class Video(Protocol):
    duration: float

    def frame(self, seconds: float) -> Any | None: ...


VideoOpener = Callable[[Path], Video]
# 動画ごとに、sha256、ファイルのパス、長さ、位置の数、まだ計算していない位置。
Work = list[tuple[str, str, float, int, list[int]]]


def slot_count(duration: float) -> int:
    if duration <= 0:
        return 0
    return min(MAX_SLOTS, max(MIN_SLOTS, math.floor(duration)))


def slot_time(duration: float, slots: int, slot: int) -> float:
    """動画を slots 個に等分した区間のうち、slot 番目の区間の中央の時刻。"""
    return (slot + 0.5) * duration / slots


class OpenCvVideo:
    def __init__(self, path: Path):
        import cv2

        self.capture = cv2.VideoCapture(str(path))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        opened = self.capture.isOpened() and self.fps > 0 and self.count > 0
        self.duration = self.count / self.fps if opened else 0.0

    def frame(self, seconds: float):
        import cv2
        from PIL import Image

        self.capture.set(cv2.CAP_PROP_POS_FRAMES, min(self.count - 1, int(seconds * self.fps)))
        ok, bgr = self.capture.read()
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) if ok else None


def probe_videos(conn: psycopg.Connection, data_dir: Path, open_video: VideoOpener) -> int:
    """長さをまだ知らない動画を開き、長さと位置の数を記録する。読めない動画は位置の数を 0 にする。"""
    rows = conn.execute(
        "SELECT v.sha256, min(m.path) FROM videos v JOIN media m USING (sha256) WHERE v.slots IS NULL GROUP BY v.sha256"
    ).fetchall()
    for sha256, path in rows:
        duration = open_video(data_dir / "media" / path).duration
        conn.execute("UPDATE videos SET duration = %s, slots = %s WHERE sha256 = %s",
                     (duration, slot_count(duration), sha256))
    return len(rows)


def pending(conn: psycopg.Connection, step: int, done: set[tuple[str, int]]) -> Work:
    """step 個おきの位置のうち done にないものを、新しいツイートに付いた動画から順に返す。"""
    work = []
    for sha256, path, duration, slots in conn.execute(
        "SELECT v.sha256, min(m.path), v.duration, v.slots FROM videos v JOIN media m USING (sha256)"
        " WHERE v.slots > 0 GROUP BY v.sha256 ORDER BY max(m.tweet_id) DESC, v.sha256"
    ):
        missing = [slot for slot in range(0, slots, step) if (sha256, slot) not in done]
        if missing:
            work.append((sha256, path, duration, slots, missing))
    return work


def frame_hash(model_label: str, sha256: str, slot: int) -> str:
    return input_hash(model_label, sha256, str(slot), str(IMAGE_SIDE))


def embedded_frames(conn: psycopg.Connection, model_label: str) -> set[tuple[str, int]]:
    return {(sha256, slot) for sha256, slot, digest in conn.execute("SELECT sha256, slot, input_hash FROM frame_qwen")
            if digest == frame_hash(model_label, sha256, slot)}


def tagged_frames(conn: psycopg.Connection, model: str) -> set[tuple[str, int]]:
    return set(conn.execute("SELECT sha256, slot FROM frame_taggings WHERE model = %s", (model,)).fetchall())


def each_frame(data_dir: Path, open_video: VideoOpener, work: Work, unreadable: list[tuple[str, int]]):
    """work の位置のフレームを順に返す。読めなかった位置は unreadable に足す。"""
    for sha256, path, duration, slots, missing in work:
        video = open_video(data_dir / "media" / path)
        for slot in missing:
            frame = video.frame(slot_time(duration, slots, slot))
            if frame is None:
                unreadable.append((sha256, slot))
            else:
                yield sha256, slot, frame


def embed_frames(conn: psycopg.Connection, data_dir: Path, open_video: VideoOpener, load_encoder: Callable[[], Callable],
                 model_label: str, work: Work, unreadable: list[tuple[str, int]]) -> tuple[int, bool]:
    """埋め込んだ数と、モデルを読み込んだかを返す。モデルは読めたフレームが 1 枚でもあるときだけ読み込む。"""
    done = 0
    encode = None
    # 一枚ずつ記録するので、途中で止めても次の実行は残りから始まる。
    for sha256, slot, frame in each_frame(data_dir, open_video, work, unreadable):
        if encode is None:
            encode = load_encoder()
        (vector,) = encode([frame])
        try:
            conn.execute(
                "INSERT INTO frame_qwen (sha256, slot, embedding, model, input_hash) VALUES (%s, %s, %s::vector, %s, %s)"
                " ON CONFLICT (sha256, slot) DO UPDATE SET embedding = EXCLUDED.embedding, model = EXCLUDED.model,"
                " input_hash = EXCLUDED.input_hash, embedded_at = now()",
                (sha256, slot, vector_literal(vector), model_label, frame_hash(model_label, sha256, slot)),
            )
        except psycopg.errors.ForeignKeyViolation:
            # 計算の途中で、その動画を持つツイートが削除された。
            continue
        done += 1
    return done, encode is not None


def tag_frames(conn: psycopg.Connection, data_dir: Path, open_video: VideoOpener, load_predictor: Callable[[], Callable],
               model: str, work: Work, unreadable: list[tuple[str, int]]) -> tuple[int, bool]:
    """タグを付けた数と、タガーを読み込んだかを返す。"""
    done = 0
    predict = None
    for sha256, slot, frame in each_frame(data_dir, open_video, work, unreadable):
        if predict is None:
            predict = load_predictor()
        tags = predict(frame)
        try:
            with conn.transaction():
                # 前のモデルのタグは、記録ごと消える（frame_tags は frame_taggings に従って消える）。
                conn.execute("DELETE FROM frame_taggings WHERE sha256 = %s AND slot = %s", (sha256, slot))
                conn.execute("INSERT INTO frame_taggings (sha256, slot, model) VALUES (%s, %s, %s)",
                             (sha256, slot, model))
                with conn.cursor() as cursor:
                    cursor.executemany(
                        "INSERT INTO frame_tags (sha256, slot, tag, category, prob) VALUES (%s, %s, %s, %s, %s)",
                        [(sha256, slot, tag, category, prob) for category, tag, prob in tags],
                    )
        except psycopg.errors.ForeignKeyViolation:
            continue
        done += 1
    return done, predict is not None


def run_frames(conn: psycopg.Connection, data_dir: Path, open_video: VideoOpener,
               load_encoder: Callable[[], Callable], load_predictor: Callable[[], Callable],
               *, model_label: str, tagger_label: str, release: Callable[[], None] = lambda: None,
               steps: tuple[int, ...] = STEPS) -> tuple[int, int, list[tuple[str, int]]]:
    """動画のフレームを、粗い間隔の段階から順に埋め込み、タグを付ける。

    段階ごとに、埋め込みのモデルとタガーを一つずつ読み込んで解放する。二つを同時に VRAM に載せると足りない。
    埋め込んだ数、タグを付けた数、読めなかった位置を返す。
    """
    probe_videos(conn, data_dir, open_video)
    embedded = tagged = 0
    unreadable: list[tuple[str, int]] = []
    for step in steps:
        if work := pending(conn, step, embedded_frames(conn, model_label)):
            done, loaded = embed_frames(conn, data_dir, open_video, load_encoder, model_label, work, unreadable)
            embedded += done
            if loaded:
                release()
        if work := pending(conn, step, tagged_frames(conn, tagger_label)):
            done, loaded = tag_frames(conn, data_dir, open_video, load_predictor, tagger_label, work, unreadable)
            tagged += done
            if loaded:
                release()
    return embedded, tagged, unreadable
