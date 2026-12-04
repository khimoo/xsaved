import sqlite3
from pathlib import Path

import psycopg

from .ingest import load_chains, parse_name
from .publish import PublishError, unpublish


class DeleteError(Exception):
    pass


def tweets_to_delete(conn: psycopg.Connection, tweet_id: int) -> list[int]:
    _, chains = load_chains(conn)
    # ほかの保存ツイートの連鎖にも入っている引用元や返信先は、その保存ツイートの表示と検索に要るので残す。
    kept = {member for liked, chain in chains.items() if liked != tweet_id for member in chain}
    return [member for member in chains.get(tweet_id, [tweet_id]) if member == tweet_id or member not in kept]


def files_of(data_dir: Path, tweet_id: int) -> list[Path]:
    files = []
    media_dir = data_dir / "media"
    if media_dir.is_dir():
        for path in media_dir.glob(f"{tweet_id}_*"):
            parsed = parse_name(path.name.split(".", 1)[0])
            if parsed is not None and parsed[0] == tweet_id:
                files.append(path)
    for path in data_dir.glob("meta/*/*.json"):
        parsed = parse_name(path.stem)
        if parsed is not None and tweet_id in parsed:
            files.append(path)
    return files


def remove_archive_entry(data_dir: Path, tweet_id: int) -> None:
    archive = data_dir / "gallery-dl-archive.sqlite3"
    if archive.is_file():
        prefix = f"twitter{tweet_id}_"
        with sqlite3.connect(archive) as connection:
            connection.execute("DELETE FROM archive WHERE substr(entry, 1, ?) = ?", (len(prefix), prefix))


def delete(conn: psycopg.Connection, data_dir: Path, tweet_id: int) -> list[int]:
    row = conn.execute("SELECT (liked OR bookmarked) FROM tweets WHERE id = %s", (tweet_id,)).fetchone()
    if row is not None and not row[0]:
        raise DeleteError(f"{tweet_id} is a quoted tweet, not a saved one; delete the tweet that quotes it")
    # DB にない ID でもファイルは消す。ファイルを消してから DB を消すので、途中で止まった削除をやり直せる。
    doomed = [tweet_id] if row is None else tweets_to_delete(conn, tweet_id)
    files = sorted({path for doomed_id in doomed for path in files_of(data_dir, doomed_id)})
    # 手元のファイルが欠けていても、サーバーの写しは消す。DB の media 表のファイル名も消す対象に足す。
    # 手元に無いファイルの JSON（meta/）の名前は DB に無いので、手元にあるものだけになる。
    registered = {
        f"media/{name}"
        for (name,) in conn.execute("SELECT path FROM media WHERE tweet_id = ANY(%s)", (doomed,)).fetchall()
    }
    published = sorted({path.relative_to(data_dir).as_posix() for path in files} | registered)
    try:
        unpublish(published)
    except PublishError as e:
        raise DeleteError(str(e)) from e
    for path in files:
        path.unlink(missing_ok=True)
    for doomed_id in doomed:
        remove_archive_entry(data_dir, doomed_id)
    with conn.transaction():
        conn.execute("DELETE FROM tweets WHERE id = ANY(%s)", (doomed,))
        conn.execute("DELETE FROM images i WHERE NOT EXISTS (SELECT 1 FROM media m WHERE m.sha256 = i.sha256)")
        conn.execute("DELETE FROM videos v WHERE NOT EXISTS (SELECT 1 FROM media m WHERE m.sha256 = v.sha256)")
    return doomed
