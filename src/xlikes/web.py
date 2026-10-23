"""いいねの検索と似たツイートの検索を、ブラウザから使う Web UI。"""
import html
import mimetypes
import shutil
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import psycopg

from .search import SEARCH_MODES, SIMILAR_MODES, search, similar

LIMIT = 30
# 引用の連鎖を辿る深さの上限。quotes に輪ができていても止まるようにする。
MAX_DEPTH = 10

STYLE = """
body { font-family: sans-serif; max-width: 46rem; margin: 0 auto; padding: 1rem; line-height: 1.5; }
form { display: flex; gap: .5rem; flex-wrap: wrap; margin-bottom: 1rem; }
input[name=q] { flex: 1; min-width: 12rem; padding: .4rem; font-size: 1rem; }
article { border-bottom: 1px solid #ccc; padding: .8rem 0; }
blockquote { border-left: 3px solid #ccc; margin: .5rem 0; padding-left: .8rem; }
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


def load_cards(conn: psycopg.Connection, tweet_ids: list[int]) -> list[dict]:
    """ツイートごとに、本文、メディア、引用の連鎖（近い順）をまとめる。"""
    rows = conn.execute(
        """
        WITH RECURSIVE chain (root, id, depth) AS (
            SELECT id, id, 0 FROM unnest(%s::bigint[]) AS id
            UNION ALL
            SELECT c.root, q.quoted_id, c.depth + 1 FROM chain c JOIN quotes q ON q.quoting_id = c.id
            WHERE c.depth < %s
        )
        SELECT c.root, c.depth, t.id, t.metadata->'author'->>'name', t.metadata->'author'->>'nick',
               t.metadata->>'date', t.metadata->>'content'
        FROM chain c JOIN tweets t ON t.id = c.id ORDER BY c.root, c.depth
        """,
        (tweet_ids, MAX_DEPTH),
    ).fetchall()
    media: dict[int, list[tuple[str, str]]] = {}
    for tweet_id, kind, path in conn.execute(
        "SELECT tweet_id, kind, path FROM media WHERE tweet_id = ANY(%s) ORDER BY tweet_id, num",
        ([row[2] for row in rows],),
    ):
        media.setdefault(tweet_id, []).append((kind, path))
    chains: dict[int, list[dict]] = {}
    for root, _, tweet_id, name, nick, date, content in rows:
        chains.setdefault(root, []).append({"id": tweet_id, "name": name or "i", "nick": nick or name or "",
                                            "date": date or "", "content": content or "",
                                            "media": media.get(tweet_id, [])})
    return [chains[t] for t in tweet_ids if t in chains]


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


def render_card(chain: list[dict], mode: str) -> str:
    liked, *quoted = chain
    similar_mode = mode if mode in SIMILAR_MODES else "rrf"
    link = "/?" + urlencode({"similar": liked["id"], "mode": similar_mode})
    quotes = "".join(f"<blockquote>{render_tweet(t)}</blockquote>" for t in quoted)
    return f'<article>{render_tweet(liked)}{quotes}<a href="{link}">似たツイート</a></article>'


def render_page(conn: psycopg.Connection, params: dict[str, str],
                encode_ruri: Callable[[str], list[float]], encode_qwen: Callable[[str], list[float]]) -> str:
    query = params.get("q", "").strip()
    mode = params.get("mode", "rrf")
    if mode not in SEARCH_MODES:
        mode = "rrf"
    heading, body = "", ""
    try:
        if params.get("similar", "").isdigit():
            source = int(params["similar"])
            found = similar(conn, source, mode if mode in SIMILAR_MODES else "rrf")[:LIMIT]
            heading = "".join(f"<h2>似たツイート</h2><article>{render_tweet(c[0])}</article>"
                              for c in load_cards(conn, [source]))
        elif query:
            found = search(conn, query, mode, encode_ruri, encode_qwen)[:LIMIT]
        else:
            found = []
        body = "".join(render_card(chain, mode) for chain in load_cards(conn, found))
        if (query or heading) and not found:
            body = "<p>見つかりませんでした。</p>"
    except Exception as e:  # 検索の失敗は画面に出し、サーバーは止めない。
        conn.rollback()
        body = f"<p>検索に失敗しました: {html.escape(f'{type(e).__name__}: {e}')}</p>"
    options = "".join(f'<option{" selected" if m == mode else ""}>{m}</option>' for m in SEARCH_MODES)
    return (f'<!doctype html><html lang="ja"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>X のいいね</title>'
            f"<style>{STYLE}</style><form><input name=q value=\"{html.escape(query)}\" placeholder=\"検索\">"
            f"<select name=mode>{options}</select><button>検索</button></form>{heading}{body}</html>")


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
