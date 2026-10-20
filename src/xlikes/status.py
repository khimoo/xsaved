import psycopg

COUNTS = {
    "liked": "SELECT count(*) FROM tweets WHERE liked",
    "quoted": "SELECT count(*) FROM tweets WHERE NOT liked",
    "incomplete_media": "SELECT count(*) FROM tweets t"
    " WHERE (SELECT count(*) FROM media m WHERE m.tweet_id = t.id) < t.media_count",
    "images_without_ocr": "SELECT count(*) FROM images WHERE ocr_at IS NULL",
    "tweets_without_ruri": "SELECT count(*) FROM tweets t WHERE liked"
    " AND NOT EXISTS (SELECT 1 FROM tweet_ruri e WHERE e.tweet_id = t.id)",
    "tweets_without_qwen": "SELECT count(*) FROM tweets t WHERE liked"
    " AND NOT EXISTS (SELECT 1 FROM tweet_qwen e WHERE e.tweet_id = t.id)",
    "images_without_qwen": "SELECT count(*) FROM images i"
    " WHERE NOT EXISTS (SELECT 1 FROM image_qwen e WHERE e.sha256 = i.sha256)",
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
