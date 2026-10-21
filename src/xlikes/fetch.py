import json
import os
import subprocess
import tempfile
from pathlib import Path

import psycopg

from . import db
from .ingest import parse_name

# いいね欄は新しい順に並ぶので、取得済みのファイルがこの数だけ続いたら、それより古い分は取得済みとみなして止める。
ABORT_AFTER = 20


def write_config(path: Path, data_dir: Path, source: str, skip) -> None:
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
                    "base-directory": str(data_dir / "meta" / source),
                    "directory": [],
                    "filename": "{tweet_id}_{quote_id}.json",
                }],
            },
        },
    }
    path.write_text(json.dumps(config), encoding="utf-8")


def run_gallery_dl(data_dir: Path, source: str, urls: list[str], skip=True) -> int:
    (data_dir / "media").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="xlikes-") as tmp:
        config = Path(tmp) / "config.json"
        write_config(config, data_dir, source, skip)
        inputs = Path(tmp) / "urls.txt"
        inputs.write_text("".join(f"{url}\n" for url in urls), encoding="utf-8")
        command = [
            os.environ.get("XLIKES_GALLERY_DL", "gallery-dl"),
            "--config-ignore", "-c", str(config),
            "--cookies-from-browser", os.environ.get("XLIKES_COOKIES_FROM_BROWSER", "firefox"),
            "-d", str(data_dir / "media"),
            "--download-archive", str(data_dir / "gallery-dl-archive.sqlite3"),
            "-i", str(inputs),
        ]
        return subprocess.run(command).returncode


def fetch_likes(conn: psycopg.Connection, data_dir: Path, user: str) -> int:
    run_id = db.start_run(conn, "fetch-likes")
    returncode = run_gallery_dl(data_dir, "likes", [f"https://x.com/{user}/likes"], skip=f"abort:{ABORT_AFTER}")
    db.finish_run(conn, run_id, error=None if returncode == 0 else f"gallery-dl exited with {returncode}")
    return returncode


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


def fetch_quotes(conn: psycopg.Connection, data_dir: Path) -> list[int]:
    run_id = db.start_run(conn, "fetch-quotes")
    tweet_ids = quotes_to_fetch(conn, data_dir)
    if tweet_ids:
        run_gallery_dl(data_dir, "quotes", [f"https://x.com/i/status/{t}" for t in tweet_ids])
    # 削除済みなどで取得できない引用元があっても失敗にはしない。取れなかったものは ok=false で残し、取り直さない。
    missing = [t for t in tweet_ids if not (data_dir / "meta" / "quotes" / f"{t}_0.json").exists()]
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO quote_fetches (tweet_id, ok) VALUES (%s, %s)"
            " ON CONFLICT (tweet_id) DO UPDATE SET ok = EXCLUDED.ok, fetched_at = now()",
            [(t, t not in missing) for t in tweet_ids],
        )
    db.finish_run(conn, run_id)
    return missing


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
) -> tuple[list[int], list[int]]:
    run_id = db.start_run(conn, "fetch-likejs")
    tweet_ids = likejs_to_fetch(conn, data_dir, paths)[:limit]
    if tweet_ids:
        run_gallery_dl(data_dir, "likejs", [f"https://x.com/i/status/{t}" for t in tweet_ids])
    missing = [t for t in tweet_ids if not (data_dir / "meta" / "likejs" / f"{t}_0.json").exists()]
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO likejs_fetches (tweet_id, ok) VALUES (%s, %s)"
            " ON CONFLICT (tweet_id) DO UPDATE SET ok = EXCLUDED.ok, fetched_at = now()",
            [(t, t not in missing) for t in tweet_ids],
        )
    db.finish_run(conn, run_id)
    return tweet_ids, missing
