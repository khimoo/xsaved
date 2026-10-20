import argparse
import os
import sys
from pathlib import Path

from . import db
from .delete import DeleteError, delete
from .ingest import ingest
from .status import status_lines


def data_dir() -> Path:
    value = os.environ.get("XLIKES_DATA_DIR")
    if not value:
        raise SystemExit("XLIKES_DATA_DIR is not set")
    return Path(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="xlikes")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="apply pending schema migrations")
    commands.add_parser("ingest", help="register gallery-dl metadata and media in the database")
    delete_parser = commands.add_parser("delete", help="delete liked tweets from the database and disk")
    delete_parser.add_argument("tweet_ids", nargs="+", type=int)
    commands.add_parser("status", help="show counts of unfinished work and the last runs")
    args = parser.parse_args(argv)

    with db.connect() as conn:
        if args.command == "migrate":
            db.migrate(conn)
        elif args.command == "ingest":
            try:
                ingest(conn, data_dir())
            except Exception as e:
                print(f"ingest failed: {e}", file=sys.stderr)
                return 1
        elif args.command == "delete":
            directory = data_dir()
            for tweet_id in args.tweet_ids:
                try:
                    deleted = delete(conn, directory, tweet_id)
                except DeleteError as e:
                    print(e, file=sys.stderr)
                    return 1
                print(f"deleted {' '.join(map(str, deleted))}")
        elif args.command == "status":
            print("\n".join(status_lines(conn)))
    return 0
