"""動画から一定の間隔でフレームを取り出し、画像と同じように埋め込みとタグ付けをする。"""
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import chain, groupby
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import psycopg

from .embed import IMAGE_SIDE, input_hash, vector_literal

# 1 秒に 1 フレームを基本にし、長い動画は全体から等間隔に MAX_SLOTS 枚に抑える。短い動画からも MIN_SLOTS 枚は取る。
MIN_SLOTS = 4
MAX_SLOTS = 64
# 粗い間隔から順に計算する。どの段階の位置も、次の細かい段階の位置に含まれる。
STEPS = (8, 4, 2, 1)
# 末尾近くのシークに失敗したとき、何秒前まで戻って読み直すか。2026-12 の実測では、失敗した 35 か所すべてが 2.34 秒前までに読めた。
SEEK_BACK_SECONDS = 5


class Video(Protocol):
    duration: float

    def frame(self, seconds: float) -> Any | None: ...


VideoOpener = Callable[[Path], Video]
FrameKey = tuple[str, int]


class FrameSlot(NamedTuple):
    key: FrameKey
    path: str
    seconds: float


@dataclass
class FrameResult:
    embedded: int = 0
    tagged: int = 0
    completed: int = 0
    unreadable: set[FrameKey] = field(default_factory=set)


def slot_count(duration: float) -> int:
    if duration <= 0:
        return 0
    return min(MAX_SLOTS, max(MIN_SLOTS, math.floor(duration)))


def slot_time(duration: float, slots: int, slot: int) -> float:
    """動画を slots 個に等分した区間のうち、slot 番目の区間の中央の時刻。"""
    return (slot + 0.5) * duration / slots


def read_frame_near(read: Callable[[int], Any | None], index: int, *, step: int, limit: int) -> Any | None:
    """index のフレームを読み、読めなければ step ずつ前へずらして、limit フレーム前まで試す。

    フレーム数が半端な fps の動画では、先頭から順に読めば全フレームを読めるのに、末尾近くへの
    シークだけが失敗する。少し前のフレームなら読めるので、区間の中央より手前のフレームで代える。
    """
    for candidate in range(index, max(-1, index - limit - 1), -step):
        if (frame := read(candidate)) is not None:
            return frame
    return None


class OpenCvVideo:
    def __init__(self, path: Path):
        import cv2

        self.capture = cv2.VideoCapture(str(path))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        opened = self.capture.isOpened() and self.fps > 0 and self.count > 0
        self.duration = self.count / self.fps if opened else 0.0

    def frame(self, seconds: float):
        from PIL import Image

        if not self.duration:
            return None
        index = min(self.count - 1, int(seconds * self.fps))
        bgr = read_frame_near(self.read_at, index, step=max(1, round(self.fps / 4)),
                              limit=round(self.fps * SEEK_BACK_SECONDS))
        return None if bgr is None else Image.fromarray(bgr)

    def read_at(self, index: int):
        import cv2

        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = self.capture.read()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None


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


def pending_steps(conn: psycopg.Connection, steps: tuple[int, ...], excluded: set[FrameKey]):
    videos = conn.execute(
        "SELECT v.sha256, min(m.path), v.duration, v.slots FROM videos v JOIN media m USING (sha256)"
        " WHERE v.slots > 0 GROUP BY v.sha256 ORDER BY max(m.tweet_id) DESC, v.sha256"
    ).fetchall()

    def pending(step: int):
        for sha256, path, duration, slots in videos:
            for slot in range(0, slots, step):
                key = sha256, slot
                if key not in excluded:
                    excluded.add(key)
                    yield FrameSlot(key, path, slot_time(duration, slots, slot))

    for step in steps:
        yield pending(step)


def frame_hash(model_label: str, sha256: str, slot: int) -> str:
    return input_hash(model_label, sha256, str(slot), str(IMAGE_SIDE))


def embedded_frames(conn: psycopg.Connection, model_label: str) -> set[tuple[str, int]]:
    return {(sha256, slot) for sha256, slot, digest in conn.execute("SELECT sha256, slot, input_hash FROM frame_qwen")
            if digest == frame_hash(model_label, sha256, slot)}


def tagged_frames(conn: psycopg.Connection, model: str) -> set[tuple[str, int]]:
    return set(conn.execute("SELECT sha256, slot FROM frame_taggings WHERE model = %s", (model,)).fetchall())


def read_frames(conn: psycopg.Connection, data_dir: Path, open_video: VideoOpener,
                work: Iterable[FrameSlot], previous_failures: dict[FrameKey, bool], unreadable: set[FrameKey]):
    for path, slots in groupby(work, key=lambda slot: slot.path):
        video = open_video(data_dir / "media" / path)
        for slot in slots:
            frame = video.frame(slot.seconds)
            if frame is None:
                unreadable.add(slot.key)
                try:
                    conn.execute(
                        "INSERT INTO frame_read_failures (sha256, slot) VALUES (%s, %s)"
                        " ON CONFLICT (sha256, slot) DO UPDATE SET failed_at = now()",
                        slot.key,
                    )
                except psycopg.errors.ForeignKeyViolation:
                    # 動画を持つ最後のツイートが読み込み中に削除された。
                    pass
                continue
            if slot.key in previous_failures:
                conn.execute("DELETE FROM frame_read_failures WHERE sha256 = %s AND slot = %s", slot.key)
                del previous_failures[slot.key]
            yield slot, frame


def embed_frame(conn: psycopg.Connection, key: FrameKey, model_label: str, vector) -> None:
    conn.execute(
        "INSERT INTO frame_qwen (sha256, slot, embedding, model, input_hash) VALUES (%s, %s, %s::vector, %s, %s)"
        " ON CONFLICT (sha256, slot) DO UPDATE SET embedding = EXCLUDED.embedding, model = EXCLUDED.model,"
        " input_hash = EXCLUDED.input_hash, embedded_at = now()",
        (*key, vector_literal(vector), model_label, frame_hash(model_label, *key)),
    )


def tag_frame(conn: psycopg.Connection, key: FrameKey, model: str, tags) -> None:
    with conn.transaction():
        conn.execute("DELETE FROM frame_taggings WHERE sha256 = %s AND slot = %s", key)
        conn.execute("INSERT INTO frame_taggings (sha256, slot, model) VALUES (%s, %s, %s)", (*key, model))
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO frame_tags (sha256, slot, tag, category, prob) VALUES (%s, %s, %s, %s, %s)",
                [(*key, tag, category, prob) for category, tag, prob in tags],
            )


def embed_stage(conn, readable, embedded, tagged, model_label, load_encoder, release, limit, result):
    to_tag = {}
    encode = None
    remaining = limit
    for slot, frame in readable:
        needs_embedding = slot.key not in embedded
        if needs_embedding:
            if encode is None:
                encode = load_encoder()
            (vector,) = encode([frame])
            try:
                embed_frame(conn, slot.key, model_label, vector)
            except psycopg.errors.ForeignKeyViolation:
                continue
            result.embedded += 1
            result.completed += 1
        if slot.key not in tagged:
            to_tag[slot] = needs_embedding
        if remaining is not None:
            remaining -= 1
            if remaining == 0:
                break
    if encode is not None:
        del encode
        release()
    return to_tag


def tag_stage(conn, readable, to_tag, tagger_label, load_predictor, release, result):
    predict = None
    for slot, frame in readable:
        if predict is None:
            predict = load_predictor()
        try:
            tag_frame(conn, slot.key, tagger_label, predict(frame))
        except psycopg.errors.ForeignKeyViolation:
            continue
        result.tagged += 1
        if not to_tag[slot]:
            result.completed += 1
    if predict is not None:
        del predict
        release()


def run_frames(conn: psycopg.Connection, data_dir: Path, open_video: VideoOpener,
               load_encoder: Callable[[], Callable], load_predictor: Callable[[], Callable],
               *, model_label: str, tagger_label: str, release: Callable[[], None] = lambda: None,
               steps: tuple[int, ...] = STEPS, limit: int | None = None, defer_unreadable: bool = False) -> FrameResult:
    result = FrameResult()
    if limit == 0:
        return result
    probe_videos(conn, data_dir, open_video)
    embedded, tagged = embedded_frames(conn, model_label), tagged_frames(conn, tagger_label)
    previous_failures = {
        (sha256, slot): recent for sha256, slot, recent in conn.execute(
            "SELECT sha256, slot, failed_at > now() - interval '1 hour' FROM frame_read_failures"
        )
    }
    excluded = embedded & tagged
    if defer_unreadable:
        excluded.update(key for key, recent in previous_failures.items() if recent)
    stages = pending_steps(conn, steps, excluded)
    if limit is not None:
        stages = (chain.from_iterable(stages),)
    for stage in stages:
        readable = read_frames(conn, data_dir, open_video, stage, previous_failures, result.unreadable)
        to_tag = embed_stage(conn, readable, embedded, tagged, model_label, load_encoder, release, limit, result)
        readable.close()
        readable = read_frames(conn, data_dir, open_video, to_tag, previous_failures, result.unreadable)
        tag_stage(conn, readable, to_tag, tagger_label, load_predictor, release, result)
    return result
