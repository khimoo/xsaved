"""保存ツイートの検索と似たツイートの検索を、ブラウザから使う Web UI。"""
import html
import json
import mimetypes
import secrets
import shutil
from collections import OrderedDict
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import psycopg

from .embed import GpuBusy
from .ingest import root_condition
from .search import SIMILAR_MODES, search, similar

LIMIT = 20
# 検索方法ごとに独立した列で見せる。RRF で一本にまとめると、一つの方法だけが見つけたツイート
# （本文のない画像など）が上位に出ないので、Web UI では合算しない。
COLUMNS = (
    ("ruri", "ruri（本文とOCR）"),
    ("qwen3vl-text", "Qwen（本文とOCR）"),
    ("qwen3vl-image", "Qwen（画像と動画）"),
    ("fulltext", "全文検索"),
    ("tags", "PixAI タグ（作品とキャラクター）"),
)
# 引用の連鎖を辿る深さの上限。quotes に輪ができていても止まるようにする。
MAX_DEPTH = 10
# 返信先はルートまで辿るので深さは制限しない。replies に輪ができていても再帰が止まるようにだけ上限を置く。
REPLY_MAX_DEPTH = 10000

STYLE = """
body { font-family: sans-serif; margin: 0 auto; padding: 1rem; line-height: 1.5; }
form { display: flex; flex-wrap: wrap; gap: .5rem; max-width: 46rem; margin-bottom: 1rem; }
form button { white-space: nowrap; }
input[name=q] { flex: 1; min-width: 12rem; padding: .4rem; font-size: 1rem; }
.columns { display: grid; grid-template-columns: repeat(auto-fit, minmax(17rem, 1fr)); gap: 1.5rem; align-items: start; }
.columns section { display: flex; flex-direction: column; min-height: 0; }
.columns [data-result] { display: flex; flex-direction: column; min-height: 0; }
.cards { max-height: 70vh; overflow-y: auto; min-height: 0; }
footer { padding: .5rem 0; }
.error { color: #a22; }
h2 { font-size: 1rem; margin: 0; border-bottom: 2px solid #888; }
article { border-bottom: 1px solid #ccc; padding: .8rem 0; }
blockquote { border-left: 3px solid #ccc; margin: .5rem 0; padding-left: .8rem; }
.thread { color: #555; border-left: 3px solid #9ab; margin-bottom: .5rem; padding-left: .8rem; }
.media { display: grid; grid-template-columns: repeat(auto-fill, minmax(10rem, 1fr)); gap: .3rem; }
.media img, .media video { width: 100%; border-radius: .3rem; }
header { color: #555; font-size: .9rem; }
p { white-space: pre-wrap; margin: .3rem 0; }
"""


SCRIPT = """
document.querySelectorAll('[data-result]').forEach(pane => {
    const button = pane.querySelector('.more');
    const cards = pane.querySelector('.cards');
    const count = pane.querySelector('.count');
    const error = pane.querySelector('.error');
    button.addEventListener('click', async () => {
        if (button.disabled) return;
        button.disabled = true;
        error.textContent = '';
        try {
            const params = new URLSearchParams({result: pane.dataset.result,
                mode: pane.dataset.mode, offset: pane.dataset.offset});
            const response = await fetch('/more?' + params);
            const result = await response.json();
            if (!response.ok) throw new Error(result.error || '追加表示に失敗しました。');
            cards.insertAdjacentHTML('beforeend', result.html);
            pane.dataset.offset = String(result.next_offset);
            count.textContent = cards.querySelectorAll('article').length + '件表示 / 全' + result.total + '件';
            button.hidden = result.next_offset >= result.total;
        } catch (failure) {
            error.textContent = failure.message + ' 再試行できます。';
        } finally {
            button.disabled = false;
        }
    });
});
"""


class ResultCache:
    def __init__(self):
        self.pages: OrderedDict[str, tuple[dict[str, list[int]], str]] = OrderedDict()

    def add(self, rankings: dict[str, list[int]], source: str = "all") -> str:
        token = secrets.token_urlsafe(32)
        self.pages[token] = (rankings, source)
        if len(self.pages) > 8:
            self.pages.popitem(last=False)
        return token

    def get(self, token: str) -> dict[str, list[int]]:
        rankings, _ = self.pages[token]
        self.pages.move_to_end(token)
        return rankings

    def source(self, token: str) -> str:
        return self.pages[token][1]


def more_results(conn: psycopg.Connection, cache: ResultCache, params: dict[str, str]) -> dict:
    offset_text = params.get("offset", "")
    mode = params.get("mode", "")
    if not offset_text.isascii() or not offset_text.isdecimal() or len(offset_text) > 18:
        raise ValueError("表示位置が不正です。")
    if mode not in dict(COLUMNS):
        raise ValueError("検索方法が不正です。")
    rankings = cache.get(params.get("result", ""))
    if mode not in rankings:
        raise ValueError("この列の検索結果はありません。")
    found = rankings[mode]
    offset = int(offset_text)
    if offset > len(found):
        raise ValueError("表示位置が範囲外です。")
    next_offset = min(offset + LIMIT, len(found))
    cards = load_cards(conn, found[offset:next_offset]) if offset < next_offset else []
    return {"html": "".join(render_card(card, source=cache.source(params["result"])) for card in cards),
            "next_offset": next_offset, "total": len(found)}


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


def render_card(card: dict, *, source: str = "all") -> str:
    liked, *quoted = card["chain"]
    link_params = {"similar": liked["id"]}
    if source != "all":
        link_params["source"] = source
    link = "/?" + urlencode(link_params)
    thread = "".join(f'<div class="thread">{render_tweet(t)}</div>' for t in card["thread"])
    quotes = "".join(f"<blockquote>{render_tweet(t)}</blockquote>" for t in quoted)
    return f'<article>{thread}{render_tweet(liked)}{quotes}<a href="{link}">似たツイート</a></article>'


def render_column(conn: psycopg.Connection, title: str, find: Callable[[], list[int]],
                  *, rankings: dict[str, list[int]] | None = None, mode: str = "", token: str = "", source: str = "all") -> str:
    # 一つの方法が失敗しても（夜間の処理と重なった GPU のメモリ不足など）、ほかの列は表示する。
    try:
        found = list(dict.fromkeys(find()))
        initial = load_cards(conn, found[:LIMIT])
        cards = "".join(render_card(card, source=source) for card in initial) or "<p>見つかりませんでした。</p>"
        if rankings is not None:
            rankings[mode] = found
    except Exception as e:
        reason = str(e) if isinstance(e, GpuBusy) else f"検索に失敗しました: {type(e).__name__}: {e}"
        cards = f"<p>{html.escape(reason)}</p>"
        return f'<section><h2>{html.escape(title)}</h2><div class="cards">{cards}</div></section>'
    offset = min(LIMIT, len(found))
    hidden = " hidden" if offset >= len(found) else ""
    return (f'<section><h2>{html.escape(title)}</h2>'
            f'<div data-result="{html.escape(token)}" data-mode="{html.escape(mode)}" data-offset="{offset}">'
            f'<div class="cards">{cards}</div><footer>'
            f'<span class="count">{len(initial)}件表示 / 全{len(found)}件</span> '
            f'<button type="button" class="more"{hidden}>もっと表示</button>'
            f'<p class="error" role="status"></p></footer></div></section>')


def render_page(conn: psycopg.Connection, params: dict[str, str],
                encode_ruri: Callable[[str], list[float]], encode_qwen: Callable[[str], list[float]],
                result_cache: ResultCache | None = None) -> str:
    source = params.get("source", "all")
    root_condition(source)
    query = params.get("q", "").strip()
    show_similar = not query and params.get("similar", "").isdigit()
    heading, columns = "", ""
    cache = result_cache if result_cache is not None else ResultCache()
    rankings: dict[str, list[int]] = {}
    token = cache.add(rankings, source) if query or show_similar else ""
    if show_similar:
        origin = int(params["similar"])
        heading = "".join(f"<h2>似たツイート</h2>{render_card(c, source=source)}" for c in load_cards(conn, [origin]))
        # 全文検索とタグの検索は、起点にする検索語がないので使わない。
        columns = "".join(render_column(conn, title, lambda mode=mode: similar(conn, origin, mode, source=source, candidates=None),
                                        rankings=rankings, mode=mode, token=token, source=source)
                          for mode, title in COLUMNS if mode in SIMILAR_MODES)
    elif query:
        columns = "".join(
            render_column(conn, title, lambda mode=mode: search(
                conn, query, mode, encode_ruri, encode_qwen, source=source, candidates=None),
                          rankings=rankings, mode=mode, token=token, source=source)
            for mode, title in COLUMNS)
    options = "".join(f'<option value="{value}"' + (' selected' if source == value else '') + f'>{label}</option>'
                      for value, label in (("all", "すべて"), ("likes", "いいね"), ("bookmarks", "ブックマーク")))
    # 類似検索の画面で検索対象だけを変えたときは、同じ起点で検索し直す。
    origin_input = f'<input type="hidden" name="similar" value="{origin}">' if show_similar else ""
    return (f'<!doctype html><html lang="ja"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>X の保存ツイート</title>'
            f"<style>{STYLE}</style><form><input name=q value=\"{html.escape(query)}\" placeholder=\"検索\">"
            f'<label>検索対象<select name="source">{options}</select></label>{origin_input}'
            f"<button>検索</button></form>{heading}<div class=columns>{columns}</div><script>{SCRIPT}</script></html>")


def serve(conn: psycopg.Connection, data_dir: Path, host: str, port: int,
          encode_ruri: Callable[[str], list[float]], encode_qwen: Callable[[str], list[float]]) -> None:
    media_dir = data_dir / "media"
    result_cache = ResultCache()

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
            if url.path == "/more":
                params = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
                try:
                    result = more_results(conn, result_cache, params)
                    status = 200
                except ValueError as e:
                    status, result = 400, {"error": str(e)}
                except KeyError:
                    status, result = 404, {"error": "検索結果の保持期限が切れました。再検索してください。"}
                except Exception:
                    status, result = 500, {"error": "追加表示に失敗しました。もう一度お試しください。"}
                body = json.dumps(result, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if url.path != "/":
                self.send_error(404)
                return
            params = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
            try:
                page = render_page(conn, params, encode_ruri, encode_qwen, result_cache).encode("utf-8")
            except ValueError as e:
                self.send_error(400, explain=str(e))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

    # 一度に一つの要求だけを処理する。モデルとデータベースの接続を要求の間で共有するため。
    HTTPServer((host, port), Handler).serve_forever()
