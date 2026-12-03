import json
import os
import subprocess
import tempfile
from pathlib import Path

import psycopg

from . import db
from .ingest import parse_name
from .publish import PublishError, publish

# いいね欄とブックマーク欄は新しい順に並ぶので、取得済みのツイートがこの数だけ続いたら、それより古い分は取得済みとみなして止める。
ABORT_AFTER = 20
# 取得済みとみなすツイートの、メタデータの置き場所。like.js から取得したツイートもいいねに含める。
TIMELINES = {"likes": ("likes", "likejs"), "bookmarks": ("bookmarks",)}

# アカウントのロックや回線の切断が起きると、gallery-dl はそれ以降のツイートをすべて取得できない。
# 末尾にこの件数だけ失敗が続いたら途中で止まったとみなし、その失敗は取得できないものとして記録しない。
STOPPED_AFTER = 20


def write_config(path: Path, data_dir: Path, source: str | None, meta_dir: Path, skip) -> None:
    config = {
        "extractor": {
            "skip": skip,
            "twitter": {
                "text-tweets": True,
                "quoted": True,
                "directory": [],
                "postprocessors": [{
                    "name": "metadata",
                    # post はツイートごとに一度発生するので、メディアのない本文だけのツイートも書き出される。
                    "event": "post",
                    "base-directory": str(meta_dir),
                    "directory": [],
                    "filename": "{tweet_id}_{quote_id}.json",
                }],
            },
        },
    }
    if source in TIMELINES:
        # メディアはいいねとブックマークで共有するので、もう一方で取得済みのファイルまで数えると、
        # 新しく所属したツイートが続いただけで止まる。打ち切りに数えるのは、この所属で既知のツイートだけにする。
        known = {parsed[0] for directory in TIMELINES[source]
                 for path in (data_dir / "meta" / directory).glob("*_0.json")
                 if (parsed := parse_name(path.stem)) is not None}
        ids = "{" + ", ".join(map(str, sorted(known))) + "}"
        config["extractor"]["skip-filter"] = f"not quote_id and tweet_id in {ids}" if known else "False"
    path.write_text(json.dumps(config), encoding="utf-8")


def run_gallery_dl(data_dir: Path, source: str | None, urls: list[str], skip=True) -> int:
    """source が None なら、メタデータを一時ディレクトリに書き出して捨てる。"""
    (data_dir / "media").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="xsaved-") as tmp:
        config = Path(tmp) / "config.json"
        meta_dir = data_dir / "meta" / source if source else Path(tmp) / "meta"
        write_config(config, data_dir, source, meta_dir, skip)
        inputs = Path(tmp) / "urls.txt"
        inputs.write_text("".join(f"{url}\n" for url in urls), encoding="utf-8")
        command = [
            os.environ.get("XSAVED_GALLERY_DL", "gallery-dl"),
            "--config-ignore", "-c", str(config),
            "--cookies-from-browser", os.environ.get("XSAVED_COOKIES_FROM_BROWSER", "firefox"),
            "-d", str(data_dir / "media"),
            "--download-archive", str(data_dir / "gallery-dl-archive.sqlite3"),
            "-i", str(inputs),
        ]
        returncode = subprocess.run(command).returncode
    # 呼び出し元は、この後で取得済みの記録を DB に書く。先に書くと、写しから復元したときに、ファイルが
    # ないのに取り直されない。
    publish()
    return returncode


def _fetch_and_publish(conn, run_id, data_dir, source, urls, skip=True) -> int:
    try:
        return run_gallery_dl(data_dir, source, urls, skip)
    except PublishError as e:
        db.finish_run(conn, run_id, error=str(e))
        raise


def settle(tweet_ids: list[int], fetched: set[int]) -> tuple[list[int], bool]:
    """gallery-dl は渡した順に取得する。結果を記録してよい ID と、途中で止まったかどうかを返す。"""
    last = max((i for i, t in enumerate(tweet_ids) if t in fetched), default=-1)
    if len(tweet_ids) - 1 - last >= STOPPED_AFTER:
        return tweet_ids[:last + 1], True
    return tweet_ids, False


def record_fetches(conn: psycopg.Connection, table: str, tweet_ids: list[int], fetched: set[int]) -> None:
    with conn.cursor() as cursor:
        cursor.executemany(
            f"INSERT INTO {table} (tweet_id, ok) VALUES (%s, %s)"
            " ON CONFLICT (tweet_id) DO UPDATE SET ok = EXCLUDED.ok, fetched_at = now()",
            [(t, t in fetched) for t in tweet_ids],
        )


def fetch_timeline(conn: psycopg.Connection, data_dir: Path, source: str, url: str) -> int:
    run_id = db.start_run(conn, f"fetch-{source}")
    returncode = _fetch_and_publish(conn, run_id, data_dir, source, [url], skip=f"abort:{ABORT_AFTER}")
    db.finish_run(conn, run_id, error=None if returncode == 0 else f"gallery-dl exited with {returncode}")
    return returncode


def fetch_likes(conn: psycopg.Connection, data_dir: Path, user: str) -> int:
    return fetch_timeline(conn, data_dir, "likes", f"https://x.com/{user}/likes")


def fetch_bookmarks(conn: psycopg.Connection, data_dir: Path) -> int:
    return fetch_timeline(conn, data_dir, "bookmarks", "https://x.com/i/bookmarks")


def quotes_to_fetch(conn: psycopg.Connection, data_dir: Path) -> list[int]:
    # quotes の取得で quote_id 付きで書き出された引用元は、gallery-dl が連鎖の終わりまで辿ったものなので取り直さない。
    reached = set()
    for path in (data_dir / "meta" / "quotes").glob("*.json"):
        parsed = parse_name(path.stem)
        if parsed is not None and parsed[1] != 0:
            reached.add(parsed[0])
    rows = conn.execute(
        "SELECT DISTINCT q.quoted_id FROM quotes q"
        " WHERE NOT EXISTS (SELECT 1 FROM quote_fetches f WHERE f.tweet_id = q.quoted_id)"
        " ORDER BY q.quoted_id"
    )
    return [tweet_id for (tweet_id,) in rows if tweet_id not in reached]


def fetch_quotes(conn: psycopg.Connection, data_dir: Path) -> tuple[list[int], bool]:
    run_id = db.start_run(conn, "fetch-quotes")
    tweet_ids = quotes_to_fetch(conn, data_dir)
    if tweet_ids:
        _fetch_and_publish(conn, run_id, data_dir, "quotes", [f"https://x.com/i/status/{t}" for t in tweet_ids])
    # 削除済みなどで取得できない引用元があっても失敗にはしない。取れなかったものは ok=false で残し、取り直さない。
    fetched = {t for t in tweet_ids if (data_dir / "meta" / "quotes" / f"{t}_0.json").exists()}
    settled, stopped = settle(tweet_ids, fetched)
    record_fetches(conn, "quote_fetches", settled, fetched)
    db.finish_run(conn, run_id, error="gallery-dl stopped partway" if stopped else None)
    return [t for t in settled if t not in fetched], stopped


def replies_to_fetch(conn: psycopg.Connection, data_dir: Path) -> list[int]:
    # 登録前に中断した分は、メタデータが書き出されていれば取り直さない。
    written = set()
    for path in (data_dir / "meta" / "replies").glob("*.json"):
        parsed = parse_name(path.stem)
        if parsed is not None and parsed[1] == 0:
            written.add(parsed[0])
    rows = conn.execute(
        """
        SELECT DISTINCT (t.metadata->>'reply_id')::bigint FROM tweets t
        WHERE (t.liked OR t.bookmarked OR EXISTS (SELECT 1 FROM replies r WHERE r.replied_id = t.id))
          AND coalesce((t.metadata->>'reply_id')::bigint, 0) > 0
          AND NOT EXISTS (SELECT 1 FROM tweets p WHERE p.id = (t.metadata->>'reply_id')::bigint)
          AND NOT EXISTS (SELECT 1 FROM reply_fetches f WHERE f.tweet_id = (t.metadata->>'reply_id')::bigint)
        ORDER BY 1
        """
    )
    return [tweet_id for (tweet_id,) in rows if tweet_id not in written]


def fetch_replies(conn: psycopg.Connection, data_dir: Path) -> tuple[list[int], list[int], bool]:
    """返信先を一段だけ取得する。取得した返信先がさらに返信なら、登録してからもう一度呼ぶ。"""
    run_id = db.start_run(conn, "fetch-replies")
    tweet_ids = replies_to_fetch(conn, data_dir)
    if tweet_ids:
        _fetch_and_publish(conn, run_id, data_dir, "replies", [f"https://x.com/i/status/{t}" for t in tweet_ids])
    fetched = {t for t in tweet_ids if (data_dir / "meta" / "replies" / f"{t}_0.json").exists()}
    settled, stopped = settle(tweet_ids, fetched)
    record_fetches(conn, "reply_fetches", settled, fetched)
    db.finish_run(conn, run_id, error="gallery-dl stopped partway" if stopped else None)
    return tweet_ids, [t for t in settled if t not in fetched], stopped


def read_likejs(paths: list[Path]) -> list[int]:
    tweet_ids = []
    for path in paths:
        # 公式アーカイブの like.js は `window.YTD.like.part0 = [...]` の形の JavaScript で、代入の右辺が JSON になっている。
        _, _, body = path.read_text(encoding="utf-8").partition("=")
        tweet_ids += [int(item["like"]["tweetId"]) for item in json.loads(body)]
    return tweet_ids


def likejs_to_fetch(conn: psycopg.Connection, data_dir: Path, paths: list[Path]) -> list[int]:
    # 登録前に中断した分は、メタデータが書き出されていれば取り直さない。
    known = {t for (t,) in conn.execute("SELECT id FROM tweets WHERE liked")}
    known |= {t for (t,) in conn.execute("SELECT tweet_id FROM likejs_fetches")}
    meta = data_dir / "meta" / "likejs"
    return [t for t in dict.fromkeys(read_likejs(paths)) if t not in known and not (meta / f"{t}_0.json").exists()]


def fetch_likejs(
    conn: psycopg.Connection, data_dir: Path, paths: list[Path], limit: int | None = None
) -> tuple[list[int], list[int], bool]:
    return fetch_liked_statuses(conn, data_dir, likejs_to_fetch(conn, data_dir, paths)[:limit])


def fetch_liked_statuses(conn: psycopg.Connection, data_dir: Path, tweet_ids: list[int]) -> tuple[list[int], list[int], bool]:
    """like.js にあるいいねを一件ずつ取得し、取得できたかを likejs_fetches に記録する。"""
    run_id = db.start_run(conn, "fetch-likejs")
    if tweet_ids:
        _fetch_and_publish(conn, run_id, data_dir, "likejs", [f"https://x.com/i/status/{t}" for t in tweet_ids])
    fetched = {t for t in tweet_ids if (data_dir / "meta" / "likejs" / f"{t}_0.json").exists()}
    settled, stopped = settle(tweet_ids, fetched)
    record_fetches(conn, "likejs_fetches", settled, fetched)
    db.finish_run(conn, run_id, error="gallery-dl stopped partway" if stopped else None)
    return tweet_ids, [t for t in settled if t not in fetched], stopped


def unavailable_likes(conn: psycopg.Connection) -> list[int]:
    return [t for (t,) in conn.execute("SELECT tweet_id FROM likejs_fetches WHERE NOT ok ORDER BY tweet_id")]


def forget_unavailable_context(conn: psycopg.Connection) -> None:
    """取得できなかった引用元と返信先の記録を消し、次の取得でもう一度要求させる。"""
    with conn.transaction():
        conn.execute("DELETE FROM quote_fetches WHERE NOT ok")
        conn.execute("DELETE FROM reply_fetches WHERE NOT ok")


def incomplete_media(conn: psycopg.Connection) -> list[int]:
    return [t for (t,) in conn.execute(
        "SELECT t.id FROM tweets t WHERE (SELECT count(*) FROM media m WHERE m.tweet_id = t.id) < t.media_count"
        " ORDER BY t.id"
    )]


def fetch_missing_media(conn: psycopg.Connection, data_dir: Path) -> list[int]:
    """ファイルが欠けているツイートを取得し直して、欠けたファイルを保存する。取得を試したツイートを返す。"""
    run_id = db.start_run(conn, "fetch-media")
    tweet_ids = incomplete_media(conn)
    if tweet_ids:
        # 所属と本文は DB にあり、このとき書き出されたメタデータを読む処理はないので、データディレクトリに
        # 書かない。書くと XSAVED_PUBLISH で写しに送られ、delete で消されずに残る。
        _fetch_and_publish(conn, run_id, data_dir, None, [f"https://x.com/i/status/{t}" for t in tweet_ids])
    db.finish_run(conn, run_id)
    return tweet_ids
