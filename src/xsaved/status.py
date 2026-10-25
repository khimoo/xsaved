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
