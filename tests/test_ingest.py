import hashlib
import threading
import uuid
from pathlib import Path

import psycopg

from xsaved import cli, db
from xsaved.ingest import ingest, refresh_search_text
from xsaved.status import status_lines

TEXT_ONLY = 1_900_000_000_000_000_001
WITH_PHOTOS = 1_900_000_000_000_000_002
L, Q, R = 1_900_000_000_000_000_010, 1_900_000_000_000_000_011, 1_900_000_000_000_000_012


def tweets(conn):
    return {t: (liked, text) for t, liked, text in conn.execute("SELECT id, liked, search_text FROM tweets")}


def test_migrate_is_idempotent(conn):
    db.migrate(conn)
    scripts = sorted(p.stem for p in (Path(db.__file__).parent / "sql").glob("*.sql"))
    assert [v for (v,) in conn.execute("SELECT version FROM schema_migrations ORDER BY version")] == scripts


def test_concurrent_migrations_apply_each_script_once(pg_socket_dir):
    # 定期実行の二つのサービスは、どちらも始めに migrate を実行する。
    name = f"t_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(host=pg_socket_dir, user="postgres", dbname="postgres", autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    barrier = threading.Barrier(2)
    errors = []

    def run():
        with psycopg.connect(host=pg_socket_dir, user="postgres", dbname=name, autocommit=True) as conn:
            barrier.wait()
            try:
                db.migrate(conn)
            except Exception as e:
                errors.append(e)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


def test_liked_tweets_and_media(conn, data_dir, write_meta, write_media):
    write_meta("likes", TEXT_ONLY, content="本文だけ")
    write_meta("likes", WITH_PHOTOS, content="写真付き", count=2)
    write_media(WITH_PHOTOS, 1, b"first")
    write_media(WITH_PHOTOS, 2, b"second", extension="png")
    write_media(WITH_PHOTOS, 3, b"partial", extension="jpg.part")

    ingest(conn, data_dir)

    assert {t: liked for t, (liked, _) in tweets(conn).items()} == {TEXT_ONLY: True, WITH_PHOTOS: True}
    media = conn.execute("SELECT num, kind, sha256, size FROM media ORDER BY num").fetchall()
    assert media == [
        (1, "photo", hashlib.sha256(b"first").hexdigest(), 5),
        (2, "photo", hashlib.sha256(b"second").hexdigest(), 6),
    ]
    assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == 2

    seen = conn.execute("SELECT id, first_seen_at FROM tweets ORDER BY id").fetchall()
    ingest(conn, data_dir)
    assert conn.execute("SELECT id, first_seen_at FROM tweets ORDER BY id").fetchall() == seen

    (data_dir / "media" / f"{WITH_PHOTOS}_2.png").unlink()
    ingest(conn, data_dir, accept_changed=True)
    assert "incomplete_media: 1" in status_lines(conn)


def test_quote_chain(conn, data_dir, write_meta):
    write_meta("likes", L, content="いいねした")
    write_meta("likes", Q, quote_id=L, content="引用元")
    write_meta("quotes", Q, content="引用元")
    write_meta("quotes", R, quote_id=Q, content="引用元の引用元")

    ingest(conn, data_dir)

    assert dict(conn.execute("SELECT quoting_id, quoted_id FROM quotes").fetchall()) == {L: Q, Q: R}
    state = tweets(conn)
    assert state[Q] == (False, "")
    assert state[R] == (False, "")
    assert state[L] == (True, "いいねした\n引用元\n引用元の引用元\n@author Author\n@author Author\n@author Author")


def test_orphan_quote_is_not_registered(conn, data_dir, write_meta):
    write_meta("quotes", Q, quote_id=L, content="孤立")
    ingest(conn, data_dir)
    assert tweets(conn) == {}


def test_liked_tweet_stays_liked_when_quoted(conn, data_dir, write_meta):
    write_meta("likes", L, content="A")
    write_meta("likes", Q, content="B")
    write_meta("quotes", Q, quote_id=L, content="B")
    ingest(conn, data_dir)
    assert tweets(conn)[Q][0] is True
    assert dict(conn.execute("SELECT quoting_id, quoted_id FROM quotes").fetchall()) == {L: Q}


def test_ocr_text_is_searchable(conn, data_dir, write_meta, write_media):
    write_meta("likes", WITH_PHOTOS, content="スライド", count=1)
    write_media(WITH_PHOTOS, 1, b"slide")
    ingest(conn, data_dir)

    conn.execute("UPDATE images SET ocr_text = '並行サブエージェントに分割します'")
    refresh_search_text(conn)

    assert tweets(conn)[WITH_PHOTOS][1] == "スライド\n並行サブエージェントに分割します\n@author Author"
    conn.execute("SET enable_seqscan = off")
    found = conn.execute("SELECT id FROM tweets WHERE search_text &@~ 'サブエージェント'").fetchall()
    assert found == [(WITH_PHOTOS,)]
    # 投稿者の ID でも見つかる。
    assert conn.execute("SELECT id FROM tweets WHERE search_text &@~ 'author'").fetchall() == [(WITH_PHOTOS,)]


def test_failed_ingest_is_recorded(conn, data_dir, write_meta):
    write_meta("likes", L, content="ok")
    (data_dir / "meta" / "likes" / "broken_0.json").write_text("{not json", encoding="utf-8")

    assert cli.main(["ingest"]) == 1

    ok, error = conn.execute("SELECT ok, error FROM runs WHERE kind = 'ingest'").fetchone()
    assert ok is False
    assert "broken_0.json" in error
    assert tweets(conn) == {}


def test_bookmark_memberships_are_independent_and_context_is_shared(conn, data_dir, write_meta):
    write_meta("likes", L, content="like", reply_id=R)
    write_meta("bookmarks", Q, content="bookmark", reply_id=R)
    write_meta("replies", R, content="shared")
    ingest(conn, data_dir)
    assert conn.execute("SELECT id, liked, bookmarked FROM tweets ORDER BY id").fetchall() == [
        (L, True, False), (Q, False, True), (R, False, False)]
    write_meta("bookmarks", L, content="like", reply_id=R)
    write_meta("likejs", Q, content="bookmark", reply_id=R)
    ingest(conn, data_dir)
    assert conn.execute("SELECT id, liked, bookmarked FROM tweets ORDER BY id").fetchall() == [
        (L, True, True), (Q, True, True), (R, False, False)]
    from xsaved.ingest import load_chains

    assert load_chains(conn, source="bookmarks")[1] == {L: [L, R], Q: [Q, R]}
    assert "shared" in tweets(conn)[Q][1]


def test_005_preserves_legacy_data_and_vectors(pg_socket_dir):
    from xsaved.embed import vector_literal

    name = f"t_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(host=pg_socket_dir, user="postgres", dbname="postgres", autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    with psycopg.connect(host=pg_socket_dir, user="postgres", dbname=name, autocommit=True) as legacy:
        scripts = Path(db.__file__).parent / "sql"
        legacy.execute("CREATE TABLE schema_migrations (version text PRIMARY KEY)")
        for script in sorted(scripts.glob("00[1-4]_*.sql")):
            legacy.execute(script.read_text())
            legacy.execute("INSERT INTO schema_migrations VALUES (%s)", (script.stem,))
        legacy.execute("INSERT INTO tweets (id, liked, metadata, media_count, search_text)"
                       " VALUES (%s, true, '{\"content\":\"legacy\"}', 1, 'legacy OCR')", (L,))
        legacy.execute("INSERT INTO images (sha256, ocr_text, ocr_at) VALUES ('sha', 'OCR', now())")
        legacy.execute("INSERT INTO media VALUES (%s, 1, 'legacy.jpg', 'photo', 'sha', 10)", (L,))
        for table, key, value, size in (("tweet_ruri", "tweet_id", L, 768),
                                        ("tweet_qwen", "tweet_id", L, 2048),
                                        ("image_qwen", "sha256", "sha", 2048)):
            legacy.execute(f"INSERT INTO {table} ({key}, embedding, model, input_hash)"
                           " VALUES (%s, %s::vector, 'legacy', 'hash')",
                           (value, vector_literal([1.0] + [0.0] * (size - 1))))
        tables = ("tweets", "media", "images", "tweet_ruri", "tweet_qwen", "image_qwen")
        before = {table: legacy.execute(f"SELECT * FROM {table}").fetchall() for table in tables}
        db.migrate(legacy)
        db.migrate(legacy)
        assert legacy.execute("SELECT bookmarked FROM tweets").fetchall() == [(False,)]
        for table in tables:
            after = legacy.execute(f"SELECT * FROM {table}").fetchall()
            if table == "tweets":
                after = [row[:len(old)] for row, old in zip(after, before[table], strict=True)]
            assert after == before[table]


def test_bookmark_status_counts_saved_union_and_context(conn, data_dir, write_meta):
    write_meta("likes", L, content="like")
    write_meta("bookmarks", Q, content="bookmark")
    write_meta("bookmarks", L, content="both")
    write_meta("bookmarks", R, quote_id=Q, content="quote")
    ingest(conn, data_dir)
    lines = status_lines(conn)
    assert "liked: 1" in lines
    assert "bookmarked: 2" in lines
    assert "saved: 2" in lines
    assert "quoted: 1" in lines
    assert "tweets_without_ruri: 2" in lines
    assert "tweets_without_qwen: 2" in lines


def test_load_chains_selects_roots_by_source_and_quotes_keep_bookmarks(conn, data_dir, write_meta):
    from xsaved.ingest import load_chains

    write_meta("likes", L, content="like")
    write_meta("bookmarks", Q, content="bookmark")
    write_meta("bookmarks", R, quote_id=Q, content="quoted")
    ingest(conn, data_dir)
    assert load_chains(conn, source="likes")[1] == {L: [L]}
    assert load_chains(conn, source="bookmarks")[1] == {Q: [Q, R]}
    assert conn.execute("SELECT liked, bookmarked FROM tweets WHERE id = %s", (R,)).fetchone() == (False, False)
    (data_dir / "meta" / "bookmarks" / f"{Q}_0.json").unlink()
    write_meta("quotes", Q, quote_id=L, content="bookmark")
    ingest(conn, data_dir)
    assert conn.execute("SELECT liked, bookmarked FROM tweets WHERE id = %s", (Q,)).fetchone() == (False, True)


def test_unchanged_ingest_preserves_row_versions(conn, data_dir, write_meta, write_media):
    write_meta("likes", L, count=2, reply_id=R)
    write_meta("likes", Q, quote_id=L, mtime=1)
    write_meta("likes", Q, mtime=2)
    write_meta("replies", R)
    write_media(L, 1, b"image")
    write_media(L, 2, b"video", extension="mp4")
    ingest(conn, data_dir)

    def versions():
        return {
            table: conn.execute(f"SELECT xmin::text, * FROM {table} ORDER BY 2, 3").fetchall()
            for table in ("tweets", "quotes", "replies", "media", "images", "videos")
        }

    before = versions()
    assert all(before.values())
    ingest(conn, data_dir)
    assert versions() == before

    write_meta("bookmarks", L, count=2, reply_id=R)
    ingest(conn, data_dir)
    assert conn.execute("SELECT liked, bookmarked FROM tweets WHERE id = %s", (L,)).fetchone() == (True, True)


def test_legacy_metadata_hash_is_backfilled_once(conn, data_dir, write_meta):
    import json

    path = write_meta("likes", L, content="本文")
    meta = json.loads(path.read_text(encoding="utf-8"))
    conn.execute("INSERT INTO tweets (id, liked, metadata, media_count) VALUES (%s, true, %s::jsonb, 0)",
                 (L, json.dumps(meta)))

    def version():
        return conn.execute("SELECT xmin::text, metadata_sha256 FROM tweets WHERE id = %s", (L,)).fetchone()

    old_xmin, old_hash = version()
    assert old_hash is None
    ingest(conn, data_dir)
    xmin, digest = version()
    assert xmin != old_xmin
    assert digest == hashlib.sha256(
        json.dumps(meta, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    ingest(conn, data_dir)
    assert version() == (xmin, digest)
