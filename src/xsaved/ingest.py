import hashlib
import json
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from . import db

MEDIA_KINDS = {"jpg": "photo", "jpeg": "photo", "png": "photo", "webp": "photo", "mp4": "video"}
SOURCES = ("likes", "likejs", "bookmarks", "quotes", "replies")
ROOT_SOURCES = {"all": "(liked OR bookmarked)", "likes": "liked", "bookmarks": "bookmarked"}
# quotes は引用元を、replies は返信先を取得したもので、quote_id が 0 の JSON はそのツイートそのものを表す。
LIKED_SOURCES = ("likes", "likejs")


class IngestError(Exception):
    pass


class MediaChanged(IngestError):
    pass


@dataclass(frozen=True)
class Occurrence:
    source: str
    mtime: float
    meta: dict

    @property
    def tweet_id(self) -> int:
        return self.meta["tweet_id"]

    @property
    def quote_id(self) -> int:
        return self.meta.get("quote_id") or 0


def parse_name(stem: str) -> tuple[int, int] | None:
    first, sep, second = stem.partition("_")
    if not sep or not first.isdigit() or not second.isdigit():
        return None
    return int(first), int(second)


def read_metadata(data_dir: Path) -> list[Occurrence]:
    occurrences = []
    for source in SOURCES:
        directory = data_dir / "meta" / source
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
                int(meta["tweet_id"])
            except (OSError, ValueError, KeyError, TypeError) as e:
                raise IngestError(f"{path}: {e}") from e
            occurrences.append(Occurrence(source, path.stat().st_mtime, meta))
    return occurrences


def metadata_sha256(meta: dict) -> str:
    return hashlib.sha256(json.dumps(meta, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def register_tweets(conn: psycopg.Connection, occurrences: list[Occurrence]) -> None:
    stored_tweets = {
        tweet_id: (digest, liked, bookmarked)
        for tweet_id, digest, liked, bookmarked in conn.execute(
            "SELECT id, metadata_sha256, liked, bookmarked FROM tweets")
    }
    stored_quotes = dict(conn.execute("SELECT quoting_id, quoted_id FROM quotes").fetchall())
    stored_replies = dict(conn.execute("SELECT replying_id, replied_id FROM replies").fetchall())
    existing = set(stored_tweets)

    latest: dict[int, Occurrence] = {}
    for occurrence in occurrences:
        current = latest.get(occurrence.tweet_id)
        if current is None or occurrence.mtime >= current.mtime:
            latest[occurrence.tweet_id] = occurrence

    liked_ids = {o.tweet_id for o in occurrences if o.source in LIKED_SOURCES and o.quote_id == 0}
    bookmarked_ids = {o.tweet_id for o in occurrences if o.source == "bookmarks" and o.quote_id == 0}
    tweets = []

    def collect_tweet(tweet_id: int) -> None:
        meta = latest[tweet_id].meta
        digest = metadata_sha256(meta)
        previous = stored_tweets.get(tweet_id)
        liked = tweet_id in liked_ids or (previous is not None and previous[1])
        bookmarked = tweet_id in bookmarked_ids or (previous is not None and previous[2])
        state = (digest, liked, bookmarked)
        if state != previous:
            tweets.append((tweet_id, liked, bookmarked, Jsonb(meta), int(meta.get("count") or 0), digest))
            stored_tweets[tweet_id] = state
        existing.add(tweet_id)

    for tweet_id in sorted(liked_ids | bookmarked_ids):
        collect_tweet(tweet_id)

    # 同じツイートの引用先が別の ID で現れたら、新しいファイルの関係が残るように古い順に処理する。
    relations = {}
    for occurrence in sorted(occurrences, key=lambda o: o.mtime):
        if occurrence.quote_id and occurrence.quote_id != occurrence.tweet_id:
            relations[(occurrence.quote_id, occurrence.tweet_id)] = occurrence.mtime
    pending = sorted(relations, key=relations.get)
    # 返信先はファイル名ではなく、返信する側のメタデータの reply_id でわかる。
    reply_of = {tweet_id: int(o.meta.get("reply_id") or 0) for tweet_id, o in latest.items()}
    linked: set[int] = set()
    quotes = {}
    replies = {}
    # 保存したツイートから辿れないツイートを登録しないよう、登録済みのツイートから引用元と返信先へ向かって
    # 繰り返し登録する。返信先が引用しているツイートも、返信先を登録したあとの周回で登録される。
    while True:
        ready = [(parent, child) for parent, child in pending if parent in existing]
        answered = [(t, reply_of[t]) for t in existing - linked if reply_of.get(t) in latest and reply_of[t] != t]
        if not ready and not answered:
            break
        for parent, child in ready:
            collect_tweet(child)
            quotes[parent] = child
        for child, parent in answered:
            collect_tweet(parent)
            replies[child] = parent
            linked.add(child)
        done = set(ready)
        pending = [relation for relation in pending if relation not in done]

    quote_rows = [(parent, child) for parent, child in quotes.items() if stored_quotes.get(parent) != child]
    reply_rows = [(child, parent) for child, parent in replies.items() if stored_replies.get(child) != parent]
    if tweets or quote_rows or reply_rows:
        with conn.pipeline(), conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO tweets (id, liked, bookmarked, metadata, media_count, metadata_sha256)"
                " VALUES (%s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (id) DO UPDATE SET metadata = EXCLUDED.metadata,"
                " media_count = EXCLUDED.media_count, metadata_sha256 = EXCLUDED.metadata_sha256,"
                " liked = tweets.liked OR EXCLUDED.liked, bookmarked = tweets.bookmarked OR EXCLUDED.bookmarked",
                tweets,
            )
            cursor.executemany(
                "INSERT INTO quotes (quoting_id, quoted_id) VALUES (%s, %s)"
                " ON CONFLICT (quoting_id) DO UPDATE SET quoted_id = EXCLUDED.quoted_id",
                quote_rows,
            )
            cursor.executemany(
                "INSERT INTO replies (replying_id, replied_id) VALUES (%s, %s)"
                " ON CONFLICT (replying_id) DO UPDATE SET replied_id = EXCLUDED.replied_id",
                reply_rows,
            )


def scan_media(media_dir: Path) -> dict[int, dict[int, tuple[str, int, str]]]:
    files: dict[int, dict[int, tuple[str, int, str]]] = {}
    if not media_dir.is_dir():
        return files
    with os.scandir(media_dir) as entries:
        for entry in entries:
            if not entry.is_file() or entry.name.endswith(".part"):
                continue
            stem, _, extension = entry.name.rpartition(".")
            kind = MEDIA_KINDS.get(extension.lower())
            parsed = parse_name(stem)
            if kind is None or parsed is None:
                print(f"warning: ignoring {entry.path}", file=sys.stderr)
                continue
            tweet_id, num = parsed
            files.setdefault(tweet_id, {})[num] = (entry.name, entry.stat().st_size, kind)
    return files


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_media(media_dir: Path, files, stored) -> None:
    changed = {}
    for tweet_id, rows in stored.items():
        for num, (name, size) in rows.items():
            current = files.get(tweet_id, {}).get(num)
            if current is None:
                changed[name] = "missing"
            elif current[0] != name:
                # 写しから戻したファイルと、名前の変わったファイルが同じ番号で並ぶと、scan_media はどちらか
                # 一方しか返さない。登録した名前のファイルが元の大きさで戻っていれば、変わっていないとみなす。
                restored = media_dir / name
                if restored.is_file() and restored.stat().st_size == size:
                    continue
                changed[name] = f"found {current[0]} ({current[1]} bytes) instead"
            elif current[1] != size:
                changed[name] = f"{current[1]} bytes, registered {size} bytes"
    # gallery-dl は書き終えたファイルだけを .part から改名するので、長さ 0 のファイルは電源断などで壊れたもの。
    # 写しは --ignore-existing で送るので、壊れる前のファイルが残っている。
    for tweet_id, present in files.items():
        for num, (name, size, _) in present.items():
            if size == 0 and num not in stored.get(tweet_id, {}):
                changed[name] = "0 bytes, not registered yet"
    if changed:
        names = sorted(changed)
        directory = shlex.quote(f"{media_dir}/")
        raise MediaChanged("\n".join([
            f"{len(names)} registered media files are missing or changed in {media_dir}:",
            *(f"  {name}: {changed[name]}" for name in names),
            "restore them from the copy on the server, for example:",
            f"  rsync -av --files-from=- <server>:{directory} {directory} <<'EOF'",
            *names,
            "EOF",
            "or run `xsaved ingest --accept-changed` to make the database follow the files on disk",
        ]))


def sync_media(conn: psycopg.Connection, media_dir: Path, files, rows, accept_changed: bool) -> None:
    writes = []
    missing = []
    for (tweet_id,) in conn.execute("SELECT id FROM tweets").fetchall():
        present = files.get(tweet_id, {})
        stored = rows.get(tweet_id, {})
        for num, (name, size, kind) in present.items():
            if num in stored and (not accept_changed or stored[num] == (name, size)):
                continue
            writes.append((tweet_id, num, name, kind, sha256_of(media_dir / name), size))
        if accept_changed:
            missing.extend((tweet_id, num) for num in stored.keys() - present.keys())
    conflict = (
        " DO UPDATE SET path = EXCLUDED.path, kind = EXCLUDED.kind, sha256 = EXCLUDED.sha256, size = EXCLUDED.size"
        if accept_changed else " DO NOTHING"
    )
    with conn.cursor() as cursor:
        if writes:
            cursor.executemany(
                "INSERT INTO media (tweet_id, num, path, kind, sha256, size) VALUES (%s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (tweet_id, num)" + conflict,
                writes,
            )
        if missing:
            cursor.executemany("DELETE FROM media WHERE tweet_id = %s AND num = %s", missing)
    conn.execute(
        "INSERT INTO images (sha256) SELECT DISTINCT sha256 FROM media WHERE kind = 'photo'"
        " ON CONFLICT (sha256) DO NOTHING"
    )
    conn.execute(
        "INSERT INTO videos (sha256) SELECT DISTINCT sha256 FROM media WHERE kind = 'video'"
        " ON CONFLICT (sha256) DO NOTHING"
    )


def root_condition(source: str) -> str:
    if set(source.split(",")) == {"likes", "bookmarks"}:
        source = "all"
    if source not in ROOT_SOURCES:
        raise ValueError(f"unknown source: {source}")
    return ROOT_SOURCES[source]


def load_chains(conn: psycopg.Connection, *, source: str = "all") -> tuple[dict[int, str], dict[int, list[int]]]:
    """全ツイートの本文と、source に属する保存ツイートごとの連鎖を返す。

    連鎖は、保存ツイートとその引用の連鎖、続いて返信先（近い順にルートまで）とそれぞれの引用の連鎖である。
    """
    condition = root_condition(source)
    contents = {}
    roots = []
    for tweet_id, is_root, content in conn.execute(f"SELECT id, {condition}, metadata->>'content' FROM tweets"):
        contents[tweet_id] = content or ""
        if is_root:
            roots.append(tweet_id)
    quotes = dict(conn.execute("SELECT quoting_id, quoted_id FROM quotes").fetchall())
    replies = dict(conn.execute("SELECT replying_id, replied_id FROM replies").fetchall())
    chains = {}
    for tweet_id in roots:
        chain = []
        head = tweet_id
        # 輪になった関係が登録されていても止まるよう、連鎖にすでにあるツイートでは辿るのをやめる。
        while head in contents and head not in chain:
            member = head
            while member in contents and member not in chain:
                chain.append(member)
                member = quotes.get(member)
            head = replies.get(head)
        chains[tweet_id] = chain
    return contents, chains


def refresh_search_text(conn: psycopg.Connection, tweet_ids=None) -> None:
    contents, chains = load_chains(conn)
    ocr: dict[int, list[str]] = {}
    for tweet_id, text in conn.execute(
        "SELECT m.tweet_id, i.ocr_text FROM media m JOIN images i USING (sha256)"
        " WHERE m.kind = 'photo' AND coalesce(i.ocr_text, '') <> '' ORDER BY m.tweet_id, m.num"
    ):
        ocr.setdefault(tweet_id, []).append(text)
    # 投稿者の ID と表示名でも全文検索で見つかるようにする。本文のベクトルには入れない。
    authors = {
        tweet_id: " ".join(part for part in (f"@{name}" if name else "", nick or "") if part)
        for tweet_id, name, nick in conn.execute(
            "SELECT id, metadata->'author'->>'name', metadata->'author'->>'nick' FROM tweets")
    }

    targets = contents.keys() if tweet_ids is None else [t for t in tweet_ids if t in contents]
    updates = []
    for tweet_id in targets:
        text = ""
        if tweet_id in chains:
            chain = chains[tweet_id]
            parts = [contents[t] for t in chain if contents[t]]
            parts += [ocr_text for t in chain for ocr_text in ocr.get(t, [])]
            parts += [authors[t] for t in chain if authors.get(t)]
            text = "\n".join(parts)
        updates.append((text, tweet_id, text))
    with conn.cursor() as cursor:
        cursor.executemany(
            "UPDATE tweets SET search_text = %s WHERE id = %s AND search_text IS DISTINCT FROM %s",
            updates,
        )


def ingest(conn: psycopg.Connection, data_dir: Path, accept_changed: bool = False) -> None:
    media_dir = data_dir / "media"
    run_id = db.start_run(conn, "ingest")
    try:
        files = scan_media(media_dir)
        stored = {}
        for tweet_id, num, path, size in conn.execute("SELECT tweet_id, num, path, size FROM media"):
            stored.setdefault(tweet_id, {})[num] = (path, size)
        if not accept_changed:
            _check_media(media_dir, files, stored)
        occurrences = read_metadata(data_dir)
        with conn.transaction():
            register_tweets(conn, occurrences)
            sync_media(conn, media_dir, files, stored, accept_changed)
            refresh_search_text(conn)
    except BaseException as e:
        db.finish_run(conn, run_id, error=f"{type(e).__name__}: {e}")
        raise
    db.finish_run(conn, run_id)
