"""いいねの検索と似たツイートの検索を、ブラウザから使う Web UI。"""
import html
import mimetypes
import shutil
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import psycopg

from .search import search, similar

LIMIT = 20
# 検索方法ごとに独立した列で見せる。RRF で一本にまとめると、一つの方法だけが見つけたツイート
# （本文のない画像など）が上位に出ないので、Web UI では合算しない。
COLUMNS = (
    ("ruri", "ruri（本文とOCR）"),
    ("qwen3vl-text", "Qwen（本文とOCR）"),
    ("qwen3vl-image", "Qwen（画像）"),
    ("fulltext", "全文検索"),
)
# 引用の連鎖を辿る深さの上限。quotes に輪ができていても止まるようにする。
MAX_DEPTH = 10
# 返信先はルートまで辿るので深さは制限しない。replies に輪ができていても再帰が止まるようにだけ上限を置く。
REPLY_MAX_DEPTH = 10000

STYLE = """
body { font-family: sans-serif; margin: 0 auto; padding: 1rem; line-height: 1.5; }
form { display: flex; gap: .5rem; max-width: 46rem; margin-bottom: 1rem; }
input[name=q] { flex: 1; min-width: 12rem; padding: .4rem; font-size: 1rem; }
.columns { display: grid; grid-template-columns: repeat(auto-fit, minmax(17rem, 1fr)); gap: 1.5rem; align-items: start; }
h2 { font-size: 1rem; margin: 0; border-bottom: 2px solid #888; }
article { border-bottom: 1px solid #ccc; padding: .8rem 0; }
blockquote { border-left: 3px solid #ccc; margin: .5rem 0; padding-left: .8rem; }
.thread { color: #555; border-left: 3px solid #9ab; margin-bottom: .5rem; padding-left: .8rem; }
.media { display: grid; grid-template-columns: repeat(auto-fill, minmax(10rem, 1fr)); gap: .3rem; }
.media img, .media video { width: 100%; border-radius: .3rem; }
header { color: #555; font-size: .9rem; }
p { white-space: pre-wrap; margin: .3rem 0; }
"""


def media_file(media_dir: Path, name: str) -> Path | None:
    """media_dir の直下にあるファイルだけを返す。URL から ../ などで外へ出られないようにする。"""
    path = (media_dir / name).resolve()
    if path.parent != media_dir.resolve() or not path.is_file():
        return None
    return path


TWEET_COLUMNS = ("t.id, t.metadata->'author'->>'name', t.metadata->'author'->>'nick', "
                 "t.metadata->>'date', t.metadata->>'content'")


def load_cards(conn: psycopg.Connection, tweet_ids: list[int]) -> list[dict]:
    """ツイートごとに、返信先（ルートから順）と、本文、メディア、引用の連鎖（近い順）をまとめる。"""
    quoted = conn.execute(
        f"""
        WITH RECURSIVE chain (root, id, depth) AS (
            SELECT id, id, 0 FROM unnest(%s::bigint[]) AS id
            UNION ALL
            SELECT c.root, q.quoted_id, c.depth + 1 FROM chain c JOIN quotes q ON q.quoting_id = c.id
            WHERE c.depth < %s
        )
        SELECT c.root, {TWEET_COLUMNS} FROM chain c JOIN tweets t ON t.id = c.id ORDER BY c.root, c.depth
        """,
        (tweet_ids, MAX_DEPTH),
    ).fetchall()
    ancestors = conn.execute(
        f"""
        WITH RECURSIVE up (root, id, depth) AS (
            SELECT id, id, 0 FROM unnest(%s::bigint[]) AS id
            UNION ALL
            SELECT u.root, r.replied_id, u.depth + 1 FROM up u JOIN replies r ON r.replying_id = u.id
            WHERE u.depth < %s
        )
        SELECT u.root, {TWEET_COLUMNS} FROM up u JOIN tweets t ON t.id = u.id
        WHERE u.depth > 0 ORDER BY u.root, u.depth DESC
        """,
        (tweet_ids, REPLY_MAX_DEPTH),
    ).fetchall()
    media: dict[int, list[tuple[str, str]]] = {}
    for tweet_id, kind, path in conn.execute(
        "SELECT tweet_id, kind, path FROM media WHERE tweet_id = ANY(%s) ORDER BY tweet_id, num",
        ([row[1] for row in quoted + ancestors],),
    ):
        media.setdefault(tweet_id, []).append((kind, path))

    def tweet(tweet_id, name, nick, date, content):
        return {"id": tweet_id, "name": name or "i", "nick": nick or name or "", "date": date or "",
                "content": content or "", "media": media.get(tweet_id, [])}

    cards: dict[int, dict] = {}
    for root, *row in quoted:
        cards.setdefault(root, {"thread": [], "chain": []})["chain"].append(tweet(*row))
    for root, *row in ancestors:
        if root in cards:
            cards[root]["thread"].append(tweet(*row))
    return [cards[t] for t in tweet_ids if t in cards]


def render_tweet(tweet: dict) -> str:
    e = html.escape
    url = f"https://x.com/{e(tweet['name'])}/status/{tweet['id']}"
    items = "".join(
        f'<video controls preload="none" src="/media/{e(path)}"></video>' if kind == "video"
        else f'<a href="/media/{e(path)}"><img loading="lazy" src="/media/{e(path)}" alt=""></a>'
        for kind, path in tweet["media"]
    )
    return (f'<header><a href="{url}">{e(tweet["nick"])} @{e(tweet["name"])}</a> {e(tweet["date"])}</header>'
            f'<p>{e(tweet["content"])}</p>' + (f'<div class="media">{items}</div>' if items else ""))


def render_card(card: dict) -> str:
    liked, *quoted = card["chain"]
    link = "/?" + urlencode({"similar": liked["id"]})
    thread = "".join(f'<div class="thread">{render_tweet(t)}</div>' for t in card["thread"])
    quotes = "".join(f"<blockquote>{render_tweet(t)}</blockquote>" for t in quoted)
    return f'<article>{thread}{render_tweet(liked)}{quotes}<a href="{link}">似たツイート</a></article>'


def render_column(conn: psycopg.Connection, title: str, find: Callable[[], list[int]]) -> str:
    # 一つの方法が失敗しても（夜間の処理と重なった GPU のメモリ不足など）、ほかの列は表示する。
    try:
        found = find()[:LIMIT]
        cards = "".join(render_card(card) for card in load_cards(conn, found)) or "<p>見つかりませんでした。</p>"
    except Exception as e:
        cards = f"<p>検索に失敗しました: {html.escape(f'{type(e).__name__}: {e}')}</p>"
    return f"<section><h2>{html.escape(title)}</h2>{cards}</section>"


def render_page(conn: psycopg.Connection, params: dict[str, str],
                encode_ruri: Callable[[str], list[float]], encode_qwen: Callable[[str], list[float]]) -> str:
    query = params.get("q", "").strip()
    heading, columns = "", ""
    if params.get("similar", "").isdigit():
        source = int(params["similar"])
        heading = "".join(f"<h2>似たツイート</h2>{render_card(c)}" for c in load_cards(conn, [source]))
        # 全文検索は、起点にする文字列がないので使わない。
        columns = "".join(render_column(conn, title, lambda mode=mode: similar(conn, source, mode))
                          for mode, title in COLUMNS if mode != "fulltext")
    elif query:
        columns = "".join(
            render_column(conn, title, lambda mode=mode: search(conn, query, mode, encode_ruri, encode_qwen))
            for mode, title in COLUMNS)
    return (f'<!doctype html><html lang="ja"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>X のいいね</title>'
            f"<style>{STYLE}</style><form><input name=q value=\"{html.escape(query)}\" placeholder=\"検索\">"
            f"<button>検索</button></form>{heading}<div class=columns>{columns}</div></html>")


def serve(conn: psycopg.Connection, data_dir: Path, host: str, port: int,
          encode_ruri: Callable[[str], list[float]], encode_qwen: Callable[[str], list[float]]) -> None:
    media_dir = data_dir / "media"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path.startswith("/media/"):
                path = media_file(media_dir, url.path.removeprefix("/media/"))
                if path is None:
                    self.send_error(404)
                    return
                # shortcut: Range に応えないので動画のシークができない。困ったら Range を実装する。
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(path.stat().st_size))
                self.end_headers()
                with path.open("rb") as f:
                    shutil.copyfileobj(f, self.wfile)
                return
            if url.path != "/":
                self.send_error(404)
                return
            params = {k: v[0] for k, v in parse_qs(url.query).items()}
            page = render_page(conn, params, encode_ruri, encode_qwen).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

    # 一度に一つの要求だけを処理する。モデルとデータベースの接続を要求の間で共有するため。
    HTTPServer((host, port), Handler).serve_forever()
