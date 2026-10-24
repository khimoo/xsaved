import os
from importlib import resources

import psycopg


def connect() -> psycopg.Connection:
    # 空の conninfo なら libpq が PG* 環境変数を読む。
    return psycopg.connect(os.environ.get("XSAVED_DATABASE_URL", ""), autocommit=True)


MIGRATION_LOCK = 0x786C696B  # "xlik"


def migrate(conn: psycopg.Connection) -> None:
    # 定期実行のサービスがそれぞれ始めに migrate を実行するので、同時に来ても同じ SQL を二度流さないようにする。
    conn.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK,))
    try:
        apply_migrations(conn)
    finally:
        conn.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK,))


def apply_migrations(conn: psycopg.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations"
        " (version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
    )
    applied = {version for (version,) in conn.execute("SELECT version FROM schema_migrations")}
    scripts = sorted(
        (p for p in (resources.files("xsaved") / "sql").iterdir() if p.name.endswith(".sql")),
        key=lambda p: p.name,
    )
    for script in scripts:
        version = script.name.removesuffix(".sql")
        if version in applied:
            continue
        with conn.transaction():
            conn.execute(script.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))


def start_run(conn: psycopg.Connection, kind: str) -> int:
    (run_id,) = conn.execute("INSERT INTO runs (kind) VALUES (%s) RETURNING id", (kind,)).fetchone()
    return run_id


def finish_run(conn: psycopg.Connection, run_id: int, error: str | None = None) -> None:
    conn.execute(
        "UPDATE runs SET finished_at = now(), ok = %s, error = %s WHERE id = %s",
        (error is None, error, run_id),
    )
