import json
import os
import shutil
import subprocess
import tempfile
import uuid

import psycopg
import pytest

from xsaved import db


@pytest.fixture(scope="session")
def pg_socket_dir():
    bin_dir = os.environ.get("XSAVED_TEST_PG_BIN")
    if not bin_dir:
        pytest.fail("XSAVED_TEST_PG_BIN must point to the bin directory of Postgres with pgvector and PGroonga")
    # Unix ソケットのパスは 107 バイトまでなので、tmp_path ではなく /tmp 直下に置く。
    root = tempfile.mkdtemp(prefix="xlpg", dir="/tmp")
    data = os.path.join(root, "data")
    subprocess.run(
        [f"{bin_dir}/initdb", "-D", data, "-U", "postgres", "--auth=trust", "--no-sync", "-E", "UTF8", "--locale=C.UTF-8"],
        check=True, capture_output=True,
    )
    subprocess.run(
        [f"{bin_dir}/pg_ctl", "-D", data, "-l", os.path.join(root, "log"), "-w",
         "-o", f"-F -c listen_addresses='' -c unix_socket_directories={root}", "start"],
        check=True, capture_output=True,
    )
    yield root
    subprocess.run([f"{bin_dir}/pg_ctl", "-D", data, "-w", "-m", "fast", "stop"], capture_output=True)
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def conn(pg_socket_dir, monkeypatch):
    name = f"t_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(host=pg_socket_dir, user="postgres", dbname="postgres", autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    monkeypatch.setenv("XSAVED_DATABASE_URL", f"host={pg_socket_dir} user=postgres dbname={name}")
    with db.connect() as connection:
        db.migrate(connection)
        yield connection


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    directory = tmp_path / "data"
    (directory / "media").mkdir(parents=True)
    monkeypatch.setenv("XSAVED_DATA_DIR", str(directory))
    return directory


@pytest.fixture
def write_meta(data_dir):
    def write(source, tweet_id, quote_id=0, content="", count=0, mtime=None, reply_id=0):
        directory = data_dir / "meta" / source
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{tweet_id}_{quote_id}.json"
        meta = {"tweet_id": tweet_id, "quote_id": quote_id, "reply_id": reply_id, "content": content, "count": count,
                "author": {"id": 1, "name": "author", "nick": "Author"}}
        path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        if mtime is not None:
            os.utime(path, (mtime, mtime))
        return path
    return write


@pytest.fixture
def write_media(data_dir):
    def write(tweet_id, num, payload, extension="jpg"):
        path = data_dir / "media" / f"{tweet_id}_{num}.{extension}"
        path.write_bytes(payload)
        return path
    return write
