import argparse
import os
import sys
from pathlib import Path

from . import db
from .delete import DeleteError, delete
from .fetch import (
    fetch_bookmarks,
    fetch_liked_statuses,
    fetch_likejs,
    fetch_likes,
    fetch_missing_media,
    fetch_quotes,
    fetch_replies,
    forget_unavailable_context,
    incomplete_media,
    unavailable_likes,
)
from .ingest import ingest
from .publish import PublishError, publish
from .search import SEARCH_MODES, SIMILAR_MODES, describe, search, similar
from .status import status_lines


def env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set")
    return value


def run_ingest(conn, data_dir: Path, accept_changed: bool = False) -> bool:
    try:
        publish()
        ingest(conn, data_dir, accept_changed=accept_changed)
    except (OSError, ValueError) as e:
        print(str(e), file=sys.stderr)
        return 1
    except PublishError as e:
        print(f"publish failed: {e}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"ingest failed: {e}", file=sys.stderr)
        return False
    return True


def report_stop(stopped: bool) -> bool:
    if stopped:
        print("gallery-dl stopped partway (account locked or network down?); the rest will be requested again",
              file=sys.stderr)
    return stopped


def report_quotes(missing: list[int], stopped: bool) -> bool:
    if missing:
        print(f"quoted tweets not available: {' '.join(map(str, missing))}", file=sys.stderr)
    return report_stop(stopped)


def follow_replies(conn, data_dir: Path) -> bool:
    """返信先をルートまで取得して登録する。登録に失敗するか、gallery-dl が途中で止まったら False を返す。"""
    # 取得した返信先の reply_id で次の返信先がわかるので、一段ずつ取得と登録を繰り返す。
    while True:
        requested, missing, stopped = fetch_replies(conn, data_dir)
        if missing:
            print(f"replied-to tweets not available: {' '.join(map(str, missing))}", file=sys.stderr)
        if report_stop(stopped):
            return False
        if not requested:
            return True
        if not run_ingest(conn, data_dir):
            return False


def sync(conn, data_dir: Path) -> int:
    # 取得した分は失敗しても登録してから終わる。返信先と引用元の取得は、登録済みの関係を使う。
    # 返信先が引用しているツイートも辿るため、返信先を先に取得する。
    fetched = fetch_likes(conn, data_dir, env("XSAVED_X_USER")) == 0
    fetched = fetch_bookmarks(conn, data_dir) == 0 and fetched
    ok = run_ingest(conn, data_dir) and follow_replies(conn, data_dir)
    if ok:
        stopped = report_quotes(*fetch_quotes(conn, data_dir))
        ok = run_ingest(conn, data_dir) and not stopped
    return 0 if fetched and ok else 1


def retry(conn, data_dir: Path) -> int:
    """取得できなかったいいね、返信先、引用元と、欠けたメディアを取得し直す。"""
    requested, missing, stopped = fetch_liked_statuses(conn, data_dir, unavailable_likes(conn))
    print(f"like.js: requested {len(requested)}, not available {len(missing)}")
    report_stop(stopped)
    forget_unavailable_context(conn)
    ok = run_ingest(conn, data_dir) and follow_replies(conn, data_dir)
    if ok:
        stopped = report_quotes(*fetch_quotes(conn, data_dir)) or stopped
        ok = run_ingest(conn, data_dir)
    if ok:
        requested = fetch_missing_media(conn, data_dir)
        ok = run_ingest(conn, data_dir)
        print(f"media: requested {len(requested)} tweets, still incomplete {len(incomplete_media(conn))}")
    return 0 if ok and not stopped else 1


def query_encoders():
    from .embed import QueryModels

    models = QueryModels(float(os.environ.get("XSAVED_GPU_IDLE_SECONDS", "600")))
    return models.ruri, models.qwen


def nonnegative(value: str) -> int:
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return count


def positive(value: str) -> int:
    count = nonnegative(value)
    if count == 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def chunk_options(parser: argparse.ArgumentParser) -> None:
    bounds = parser.add_mutually_exclusive_group()
    bounds.add_argument("--limit", type=nonnegative, help="process at most this many items")
    bounds.add_argument("--chunk", type=positive, help="like --limit, with exit status 75 after a full chunk")


def chunk_exit(chunk: int | None, completed: int) -> int:
    return 75 if completed == chunk else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="xsaved")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="apply pending schema migrations")
    fetch_parser = commands.add_parser("fetch", help="download tweets with gallery-dl")
    targets = fetch_parser.add_subparsers(dest="target", required=True)
    targets.add_parser("likes", help="newest likes until already downloaded files continue")
    targets.add_parser("bookmarks", help="newest bookmarks until already downloaded files continue")
    targets.add_parser("quotes", help="quoted tweets whose own quotes have not been followed yet")
    targets.add_parser("replies", help="fetch and ingest the parents of saved replies, up to each thread's root")
    likejs_parser = targets.add_parser("likejs", help="liked tweets listed in like.js of the X archive")
    likejs_parser.add_argument("paths", nargs="+", type=Path)
    likejs_parser.add_argument("--limit", type=int, help="request at most this many tweets")
    ingest_parser = commands.add_parser("ingest", help="register gallery-dl metadata and media in the database")
    ingest_parser.add_argument("--accept-changed", action="store_true",
                               help="update or remove media records to match local files")
    commands.add_parser("retry", help="fetch unavailable likes, replied-to and quoted tweets and missing media again")
    commands.add_parser("sync", help="fetch likes and bookmarks, ingest, fetch replies and quotes and ingest again")
    delete_parser = commands.add_parser("delete", help="delete saved tweets from the database and disk")
    delete_parser.add_argument("tweet_ids", nargs="+", type=int)
    commands.add_parser("doctor", help="diagnose Postgres, cookies, inference device and queues")
    commands.add_parser("status", help="show counts of unfinished work and the last runs")
    ocr_parser = commands.add_parser("ocr", help="read text in images that have not been read yet")
    ocr_parser.add_argument("--limit", type=int)
    tag_parser = commands.add_parser("tag", help="tag images that have not been tagged yet with PixAI Tagger")
    chunk_options(tag_parser)
    commands.add_parser("tag-names", help="fetch Danbooru names for tags that have none yet")
    frames_parser = commands.add_parser("frames", help="embed and tag video frames, from coarse to fine intervals")
    chunk_options(frames_parser)
    embed_parser = commands.add_parser("embed", help="compute embeddings that are missing or outdated")
    embed_parser.add_argument("target", choices=("text", "images"))
    chunk_options(embed_parser)
    search_parser = commands.add_parser("search", help="search saved tweets with a sentence")
    search_parser.add_argument("query")
    search_parser.add_argument("--mode", choices=SEARCH_MODES, default="rrf")
    search_parser.add_argument("--limit", type=int, default=20)
    similar_parser = commands.add_parser("similar", help="find saved tweets similar to a saved tweet")
    similar_parser.add_argument("tweet_id", type=int)
    similar_parser.add_argument("--mode", choices=SIMILAR_MODES, default="rrf")
    similar_parser.add_argument("--limit", type=int, default=20)
    serve_parser = commands.add_parser("serve", help="serve the search UI over HTTP")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.add_argument("--preload", action="store_true",
                              help="load embedding models before serving requests")
    for target in (search_parser, similar_parser):
        target.add_argument("--source", choices=("all", "likes", "bookmarks"), default="all")
    args = parser.parse_args(argv)

    try:
        from .config import configuration

        with configuration():
            return _run_command(args)
    except (OSError, ValueError) as e:
        print(str(e), file=sys.stderr)
        return 1
    except PublishError as e:
        print(f"publish failed: {e}", file=sys.stderr)
        return 1


def _run_command(args: argparse.Namespace) -> int:
    if args.command == "doctor":
        from .status import doctor

        return doctor()
    with db.connect() as conn:
        if args.command == "migrate":
            db.migrate(conn)
            return 0
        if args.command == "status":
            print("\n".join(status_lines(conn)))
            return 0
        if args.command == "search":
            found = search(conn, args.query, args.mode, *query_encoders(), source=args.source)[:args.limit]
            print("\n".join(describe(conn, found)))
            return 0
        if args.command == "similar":
            found = similar(conn, args.tweet_id, args.mode, source=args.source)[:args.limit]
            print("\n".join(describe(conn, found)))
            return 0
        data_dir = Path(env("XSAVED_DATA_DIR"))
        if args.command == "serve":
            from .web import serve

            ruri, qwen = query_encoders()
            if args.preload:
                # 実際に検索で使うインスタンスで短文を 1 回推論し、初回検索時のロードと初期化待ちをなくす。
                ruri("warmup")
                qwen("warmup")
            serve(conn, data_dir, args.host, args.port, ruri, qwen)
            return 0
        if args.command == "fetch":
            if args.target == "likes":
                return 0 if fetch_likes(conn, data_dir, env("XSAVED_X_USER")) == 0 else 1
            if args.target == "bookmarks":
                return 0 if fetch_bookmarks(conn, data_dir) == 0 else 1
            if args.target == "quotes":
                return 1 if report_quotes(*fetch_quotes(conn, data_dir)) else 0
            if args.target == "replies":
                return 0 if follow_replies(conn, data_dir) else 1
            requested, missing, stopped = fetch_likejs(conn, data_dir, args.paths, args.limit)
            print(f"requested {len(requested)}, not available {len(missing)}")
            return 1 if report_stop(stopped) else 0
        if args.command == "ingest":
            return 0 if run_ingest(conn, data_dir, accept_changed=args.accept_changed) else 1
        if args.command == "sync":
            return sync(conn, data_dir)
        if args.command == "retry":
            return retry(conn, data_dir)
        if args.command == "ocr":
            from .ocr import rapidocr_reader, run_ocr

            print(f"read {run_ocr(conn, data_dir, rapidocr_reader, limit=args.limit)} images")
            return 0
        if args.command == "tag":
            from .embed import read_image
            from .tagger import pixai_predictor, run_tagging

            limit = args.chunk if args.chunk is not None else args.limit
            done = run_tagging(conn, data_dir, pixai_predictor, limit=limit, prepare=read_image)
            print(f"tagged {done} images")
            return chunk_exit(args.chunk, done)
        if args.command == "tag-names":
            from .tagger import fetch_tag_names

            saved, failed = fetch_tag_names(conn)
            print(f"fetched names for {saved} tags, {failed} failed")
            return 1 if failed else 0
        if args.command == "frames":
            from .embed import QWEN, free_gpu, label, load_qwen, shrink
            from .frames import OpenCvVideo, run_frames
            from .tagger import label as tagger_label
            from .tagger import pixai_predictor

            def load_encoder():
                model = load_qwen()
                return lambda frames: model.encode([shrink(frame) for frame in frames])

            limit = args.chunk if args.chunk is not None else args.limit
            result = run_frames(
                conn, data_dir, OpenCvVideo, load_encoder, pixai_predictor,
                model_label=label(QWEN), tagger_label=tagger_label(), release=free_gpu,
                limit=limit, defer_unreadable=args.chunk is not None)
            print(f"embedded {result.embedded} frames, tagged {result.tagged} frames")
            if result.unreadable:
                print(f"could not read {len(result.unreadable)} frames: "
                      + " ".join(f"{sha256[:12]}#{slot}" for sha256, slot in sorted(result.unreadable)), file=sys.stderr)
            return chunk_exit(args.chunk, result.completed)
        if args.command == "embed":
            from .embed import run_embed_images, run_embed_text

            limit = args.chunk if args.chunk is not None else args.limit
            if args.target == "images":
                done = run_embed_images(conn, data_dir, limit=limit)
                print(f"embedded {done} images")
                return chunk_exit(args.chunk, done)
            (ruri_done, ruri_failed), (qwen_done, qwen_failed), completed = run_embed_text(conn, limit=limit)
            print(f"embedded {ruri_done} tweets with ruri, {qwen_done} with qwen")
            for name, failed in (("ruri", ruri_failed), ("qwen", qwen_failed)):
                if failed:
                    print(f"{name}: out of GPU memory for {' '.join(map(str, failed))}", file=sys.stderr)
            return 1 if ruri_failed or qwen_failed else chunk_exit(args.chunk, completed)
        for tweet_id in args.tweet_ids:
            try:
                deleted = delete(conn, data_dir, tweet_id)
            except DeleteError as e:
                print(e, file=sys.stderr)
                return 1
            print(f"deleted {' '.join(map(str, deleted))}")
    return 0
