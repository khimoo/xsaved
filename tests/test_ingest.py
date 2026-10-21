import hashlib
import threading
import uuid
from pathlib import Path

import psycopg

from xlikes import cli, db
from xlikes.ingest import ingest, refresh_search_text
from xlikes.status import status_lines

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
    ingest(conn, data_dir)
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
    assert state[L] == (True, "いいねした\n引用元\n引用元の引用元")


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

    assert tweets(conn)[WITH_PHOTOS][1] == "スライド\n並行サブエージェントに分割します"
    conn.execute("SET enable_seqscan = off")
    found = conn.execute("SELECT id FROM tweets WHERE search_text &@~ 'サブエージェント'").fetchall()
    assert found == [(WITH_PHOTOS,)]


def test_failed_ingest_is_recorded(conn, data_dir, write_meta):
    write_meta("likes", L, content="ok")
    (data_dir / "meta" / "likes" / "broken_0.json").write_text("{not json", encoding="utf-8")

    assert cli.main(["ingest"]) == 1

    ok, error = conn.execute("SELECT ok, error FROM runs WHERE kind = 'ingest'").fetchone()
    assert ok is False
    assert "broken_0.json" in error
    assert tweets(conn) == {}
