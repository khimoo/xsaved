import sqlite3

import pytest

from xsaved import cli
from xsaved.ingest import ingest

L, M, Q, R = (1_900_000_000_000_000_020 + i for i in range(4))


def ids(conn):
    return {t for (t,) in conn.execute("SELECT id FROM tweets")}


def make_archive(data_dir, *tweet_ids):
    with sqlite3.connect(data_dir / "gallery-dl-archive.sqlite3") as archive:
        archive.execute("CREATE TABLE archive (entry TEXT PRIMARY KEY) WITHOUT ROWID")
        archive.executemany("INSERT INTO archive VALUES (?)", [(f"twitter{t}_0_1",) for t in tweet_ids])


def archive_entries(data_dir):
    with sqlite3.connect(data_dir / "gallery-dl-archive.sqlite3") as archive:
        return {entry for (entry,) in archive.execute("SELECT entry FROM archive")}


def test_delete_keeps_shared_quotes_until_last_reference(conn, data_dir, write_meta, write_media):
    write_meta("likes", L, content="L")
    write_meta("likes", M, content="M")
    write_meta("likes", Q, quote_id=L, content="Q")
    write_meta("likes", Q, quote_id=M, content="Q")
    write_meta("quotes", R, quote_id=Q, content="R", count=1)
    write_media(L, 1, b"l-photo")
    write_media(R, 1, b"r-photo")
    make_archive(data_dir, L, M, Q, R)
    ingest(conn, data_dir)
    assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == 2

    assert cli.main(["delete", str(L)]) == 0
    assert ids(conn) == {M, Q, R}
    assert not (data_dir / "media" / f"{L}_1.jpg").exists()
    assert not (data_dir / "meta" / "likes" / f"{L}_0.json").exists()
    assert not (data_dir / "meta" / "likes" / f"{Q}_{L}.json").exists()
    assert (data_dir / "meta" / "likes" / f"{Q}_{M}.json").exists()
    assert archive_entries(data_dir) == {f"twitter{t}_0_1" for t in (M, Q, R)}
    assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == 1

    assert cli.main(["delete", str(M)]) == 0
    assert ids(conn) == set()
    assert list((data_dir / "media").iterdir()) == []
    assert list((data_dir / "meta").glob("*/*.json")) == []
    assert archive_entries(data_dir) == set()
    assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == 0

    # 削除済みの ID を渡しても、途中で止まった削除のやり直しとして成功する。
    assert cli.main(["delete", str(M)]) == 0

    # メタデータのファイルが消えているので、取り込み直しても何も戻らない。
    ingest(conn, data_dir)
    assert ids(conn) == set()


def test_delete_refuses_quoted_tweet(conn, data_dir, write_meta):
    write_meta("likes", L, content="L")
    write_meta("likes", Q, quote_id=L, content="Q")
    ingest(conn, data_dir)

    assert cli.main(["delete", str(Q)]) == 1
    assert ids(conn) == {L, Q}
    assert (data_dir / "meta" / "likes" / f"{Q}_{L}.json").exists()


def test_delete_removes_reply_parents_unless_another_like_needs_them(conn, data_dir, write_meta):
    # A と B はどちらも P への返信で、P はルート R への返信。
    A, B, P, R = (1_900_000_000_000_000_200 + i for i in range(4))
    write_meta("likes", A, content="a", reply_id=P)
    write_meta("likes", B, content="b", reply_id=P)
    write_meta("replies", P, content="p", reply_id=R)
    write_meta("replies", R, content="r")
    ingest(conn, data_dir)

    assert cli.main(["delete", str(A)]) == 0
    assert {t for (t,) in conn.execute("SELECT id FROM tweets")} == {B, P, R}
    assert cli.main(["delete", str(B)]) == 0
    assert conn.execute("SELECT count(*) FROM tweets").fetchone() == (0,)


def test_delete_preserves_other_bookmark_root_and_shared_context(conn, data_dir, write_meta, write_media):
    write_meta("likes", L, content="like", reply_id=Q)
    write_meta("bookmarks", M, content="bookmark", reply_id=Q)
    write_meta("bookmarks", Q, content="bookmarked parent", reply_id=R)
    write_meta("replies", R, content="shared context", count=1)
    write_media(R, 1, b"shared")
    ingest(conn, data_dir)
    assert cli.main(["delete", str(L)]) == 0
    assert ids(conn) == {M, Q, R}
    assert (data_dir / "media" / f"{R}_1.jpg").exists()
    ingest(conn, data_dir)
    assert ids(conn) == {M, Q, R}
    assert cli.main(["delete", str(M)]) == 0
    assert ids(conn) == {Q, R}
    assert cli.main(["delete", str(Q)]) == 0
    assert ids(conn) == set()


def test_delete_dual_membership_removes_entire_local_tweet(conn, data_dir, write_meta):
    write_meta("likes", L, content="both")
    write_meta("bookmarks", L, content="both")
    ingest(conn, data_dir)
    assert cli.main(["delete", str(L)]) == 0
    assert ids(conn) == set()
    assert list((data_dir / "meta").glob("*/*.json")) == []
    ingest(conn, data_dir)
    assert ids(conn) == set()


@pytest.mark.parametrize("exit_code", [0, 9])
def test_delete_unpublishes_relative_paths_before_removing_local_data(
    conn, data_dir, write_meta, write_media, monkeypatch, tmp_path, capsys, exit_code
):
    import shlex
    import sys

    meta = write_meta("likes", L, count=1)
    image = write_media(L, 1, b"image")
    make_archive(data_dir, L)
    ingest(conn, data_dir)
    received = tmp_path / "received"
    script = tmp_path / "unpublisher.py"
    script.write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "import psycopg\n"
        "root = Path(os.environ['XSAVED_DATA_DIR'])\n"
        "paths = sys.stdin.read()\n"
        "assert all((root / path).is_file() for path in paths.splitlines())\n"
        "with psycopg.connect(os.environ['XSAVED_DATABASE_URL']) as conn:\n"
        "    assert conn.execute('SELECT count(*) FROM tweets').fetchone() == (1,)\n"
        "Path(sys.argv[1]).write_text(paths)\n"
        "raise SystemExit(int(sys.argv[2]))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("XSAVED_UNPUBLISH", shlex.join([sys.executable, str(script), str(received), str(exit_code)]))

    assert cli.main(["delete", str(L)]) == int(exit_code != 0)
    paths = received.read_text(encoding="utf-8")
    assert paths.endswith("\n")
    assert sorted(paths.splitlines()) == [f"media/{L}_1.jpg", f"meta/likes/{L}_0.json"]
    if exit_code:
        assert "XSAVED_UNPUBLISH" in capsys.readouterr().err
        assert ids(conn) == {L}
        assert image.is_file() and meta.is_file()
        assert archive_entries(data_dir) == {f"twitter{L}_0_1"}
    else:
        assert ids(conn) == set()
        assert not image.exists() and not meta.exists()
        assert archive_entries(data_dir) == set()


def test_delete_unpublishes_registered_media_missing_locally(conn, data_dir, write_meta, write_media, monkeypatch, tmp_path):
    # 手元のメディアが欠けていても、DB に登録されたファイル名でサーバーの写しを消す。
    import shlex
    import sys

    write_meta("likes", L, count=1)
    image = write_media(L, 1, b"image")
    ingest(conn, data_dir)
    image.unlink()
    received = tmp_path / "received"
    script = tmp_path / "unpublisher.py"
    script.write_text("import sys\nfrom pathlib import Path\nPath(sys.argv[1]).write_text(sys.stdin.read())\n", encoding="utf-8")
    monkeypatch.setenv("XSAVED_UNPUBLISH", shlex.join([sys.executable, str(script), str(received)]))

    assert cli.main(["delete", str(L)]) == 0
    assert sorted(received.read_text(encoding="utf-8").splitlines()) == [f"media/{L}_1.jpg", f"meta/likes/{L}_0.json"]
    assert ids(conn) == set()
