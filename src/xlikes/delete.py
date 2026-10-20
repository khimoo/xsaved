import sqlite3
from pathlib import Path

import psycopg

from .ingest import parse_name


class DeleteError(Exception):
    pass


def tweets_to_delete(conn: psycopg.Connection, tweet_id: int) -> list[int]:
    quotes = dict(conn.execute("SELECT quoting_id, quoted_id FROM quotes").fetchall())
    quoted_by: dict[int, set[int]] = {}
    for quoting, quoted in quotes.items():
        quoted_by.setdefault(quoted, set()).add(quoting)
    liked = {t for (t,) in conn.execute("SELECT id FROM tweets WHERE liked")}

    doomed = [tweet_id]
    while doomed[-1] in quotes:
        quoted = quotes[doomed[-1]]
        # ほかのツイートから引用されている引用元は残し、その先も辿らない。
        if quoted in doomed or quoted in liked or quoted_by[quoted] - set(doomed):
            break
        doomed.append(quoted)
    return doomed


def remove_files(data_dir: Path, tweet_id: int) -> None:
    media_dir = data_dir / "media"
    if media_dir.is_dir():
        for path in media_dir.glob(f"{tweet_id}_*"):
            parsed = parse_name(path.name.split(".", 1)[0])
            if parsed is not None and parsed[0] == tweet_id:
                path.unlink(missing_ok=True)
    for path in data_dir.glob("meta/*/*.json"):
        parsed = parse_name(path.stem)
        if parsed is not None and tweet_id in parsed:
            path.unlink(missing_ok=True)
    archive = data_dir / "gallery-dl-archive.sqlite3"
    if archive.is_file():
        prefix = f"twitter{tweet_id}_"
        with sqlite3.connect(archive) as connection:
            connection.execute("DELETE FROM archive WHERE substr(entry, 1, ?) = ?", (len(prefix), prefix))


def delete(conn: psycopg.Connection, data_dir: Path, tweet_id: int) -> list[int]:
    row = conn.execute("SELECT liked FROM tweets WHERE id = %s", (tweet_id,)).fetchone()
    if row is not None and not row[0]:
        raise DeleteError(f"{tweet_id} is a quoted tweet, not a liked one; delete the tweet that quotes it")
    # DB にない ID でもファイルは消す。ファイルを消してから DB を消すので、途中で止まった削除をやり直せる。
    doomed = [tweet_id] if row is None else tweets_to_delete(conn, tweet_id)
    for doomed_id in doomed:
        remove_files(data_dir, doomed_id)
    with conn.transaction():
        conn.execute("DELETE FROM tweets WHERE id = ANY(%s)", (doomed,))
        conn.execute("DELETE FROM images i WHERE NOT EXISTS (SELECT 1 FROM media m WHERE m.sha256 = i.sha256)")
    return doomed
