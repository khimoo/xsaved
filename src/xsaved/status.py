import psycopg

COUNTS = {
    "liked": "SELECT count(*) FROM tweets WHERE liked",
    "bookmarked": "SELECT count(*) FROM tweets WHERE bookmarked",
    "saved": "SELECT count(*) FROM tweets WHERE liked OR bookmarked",
    "quoted": "SELECT count(*) FROM tweets WHERE NOT liked AND NOT bookmarked",
    "incomplete_media": "SELECT count(*) FROM tweets t"
    " WHERE (SELECT count(*) FROM media m WHERE m.tweet_id = t.id) < t.media_count",
    "images_without_ocr": "SELECT count(*) FROM images WHERE ocr_at IS NULL",
    "tweets_without_ruri": "SELECT count(*) FROM tweets t WHERE (liked OR bookmarked)"
    " AND NOT EXISTS (SELECT 1 FROM tweet_ruri e WHERE e.tweet_id = t.id)",
    "tweets_without_qwen": "SELECT count(*) FROM tweets t WHERE (liked OR bookmarked)"
    " AND NOT EXISTS (SELECT 1 FROM tweet_qwen e WHERE e.tweet_id = t.id)",
    "images_without_qwen": "SELECT count(*) FROM images i"
    " WHERE NOT EXISTS (SELECT 1 FROM image_qwen e WHERE e.sha256 = i.sha256)",
    "images_without_tags": "SELECT count(*) FROM images i"
    " WHERE NOT EXISTS (SELECT 1 FROM image_taggings g WHERE g.sha256 = i.sha256)",
    "videos_without_duration": "SELECT count(*) FROM videos WHERE slots IS NULL",
    # 長さを知っている動画の、フレームを取り出す位置のうち、まだ計算していない数。
    "frames_without_qwen": "SELECT coalesce(sum(slots), 0) - (SELECT count(*) FROM frame_qwen) FROM videos",
    "frames_without_tags": "SELECT coalesce(sum(slots), 0) - (SELECT count(*) FROM frame_taggings) FROM videos",
    "tags_without_names": "SELECT count(*) FROM (SELECT tag FROM image_tags UNION SELECT tag FROM frame_tags) t"
    " WHERE NOT EXISTS (SELECT 1 FROM tag_names n WHERE n.tag = t.tag)",
}


def status_lines(conn: psycopg.Connection) -> list[str]:
    lines = [f"{name}: {conn.execute(query).fetchone()[0]}" for name, query in COUNTS.items()]
    for kind, finished_at, ok, error in conn.execute(
        "SELECT DISTINCT ON (kind) kind, finished_at, ok, error FROM runs ORDER BY kind, id DESC"
    ):
        if finished_at is None:
            lines.append(f"last {kind}: running")
        else:
            result = "ok" if ok else f"failed {error}"
            lines.append(f"last {kind}: {finished_at.isoformat()} {result}")
    return lines


def doctor() -> int:
    import os
    import subprocess

    from . import db
    from .embed import GpuBusy, hold_gpu_lock, inference_device

    healthy = True
    try:
        with db.connect() as conn:
            print("Postgres: reachable")
            extensions = dict(conn.execute(
                "SELECT name, installed_version FROM pg_available_extensions WHERE name IN ('vector', 'pgroonga')"
            ).fetchall())
            for name in ("vector", "pgroonga"):
                installed = extensions.get(name)
                print(f"{name}: {installed or ('available, run migrate' if name in extensions else 'unavailable')}")
                healthy &= bool(installed)
            for name, query in COUNTS.items():
                print(f"{name}: {conn.execute(query).fetchone()[0]}")
            for kind, table in (("likes", "likejs_fetches"), ("quotes", "quote_fetches"), ("replies", "reply_fetches")):
                count = conn.execute(f"SELECT count(*) FROM {table} WHERE NOT ok").fetchone()[0]
                print(f"retry {kind}: {count}")
    except (psycopg.Error, OSError) as error:
        print(f"Postgres/queues: {type(error).__name__}")
        healthy = False

    try:
        probe = subprocess.run([
            os.environ.get("XSAVED_GALLERY_DL", "gallery-dl"), "--cookies-from-browser",
            os.environ.get("XSAVED_COOKIES_FROM_BROWSER", "firefox"),
            "--config-ignore", "--no-input", "--range", "1", "--get-urls", "https://x.com/i/bookmarks",
        ], capture_output=True, timeout=30, check=False)
        cookies_ok = probe.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        cookies_ok = False
    print(f"Cookie: {'bookmark request succeeded' if cookies_ok else 'bookmark request failed'}")
    healthy &= cookies_ok

    try:
        print(f"GPU device: {inference_device()}")
    except (ImportError, OSError, RuntimeError):
        print("GPU device: PyTorch unavailable")
    try:
        path = os.environ.get("XSAVED_GPU_LOCK")
        handle = hold_gpu_lock(path or None)
        if handle is not None:
            handle.close()
        print(f"GPU lock: {'available' if handle is not None else 'unconfigured'}")
    except GpuBusy:
        print("GPU lock: busy")
    except OSError:
        print("GPU lock: cannot open")
        healthy = False
    return 0 if healthy else 1
