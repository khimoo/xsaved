"""保存ツイートの検索と似たツイートの検索を、ブラウザから使う Web UI。"""
import html
import json
import mimetypes
import secrets
import shutil
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import psycopg

from .embed import GpuBusy, RURI_QUERY_PREFIX
from .ingest import root_condition
from .search import SIMILAR_MODES, ocr_filter, rrf, search, similar

LIMIT = 20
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
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans&family=JetBrains+Mono&family=Noto+Sans+JP&display=swap');
:root { color-scheme: dark; background: #0F172A; color: #e2e8f0; font-family: "IBM Plex Sans", "Noto Sans JP", sans-serif; }
body { max-width: 110rem; margin: auto; padding: clamp(1rem, 3vw, 3rem); }
form, fieldset { display: flex; gap: .75rem; flex-wrap: wrap; align-items: center; }
form { margin-block: 1rem; }
fieldset { border: 0; padding: 0; }
legend { font-size: .85rem; }
input, button, .chip { background: #1B2336; border: 1px solid #64748b; border-radius: .5rem; padding: .55rem; color: inherit; }
button, .chip { cursor: pointer; }
button:hover, .chip:has(:checked) { border-color: #22C55E; }
:focus-visible, article.selected { outline: 2px solid #22C55E; outline-offset: 3px; }
a { color: #22C55E; }
.columns { margin-top: 1rem; }
[data-view=grid] section:has([data-mode]:not([data-mode=rrf])), [data-view=grid] section[data-mode],
[data-view=compare] section:has([data-mode=rrf]) { display: none; }
[data-view=grid] .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(20rem, 100%), 1fr)); gap: 1rem; }
[data-view=compare] .columns { display: grid; grid-auto-flow: column; grid-auto-columns: minmax(18rem, 1fr); gap: 1rem; overflow-x: auto; padding: .4rem; }
article, .banner { background: #1B2336; border-radius: .75rem; padding: 1rem; margin-bottom: .6rem; overflow-wrap: anywhere; }
.banner { border-left: .25rem solid #fbbf24; }
footer, header { color: #b9c5d7; font-family: "JetBrains Mono", "Noto Sans JP", monospace; font-size: .85rem; }
blockquote, .thread { border-left: 2px solid #64748b; margin: .5rem 0; padding-left: .8rem; }
.media { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(8rem, 100%), 1fr)); gap: .4rem; }
.media img, .media video { width: 100%; border-radius: .4rem; }
p { white-space: pre-wrap; }
dialog { position: fixed; inset: 0 0 0 auto; margin: 0; width: min(38rem, 90vw); max-height: 100%; height: 100%; background: #0F172A; border: 0; }
dialog::backdrop { background: #0009; }
"""


SCRIPT = """
function bindMore() {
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
}

const form = document.querySelector('form');
const view = document.querySelector('#view');
const drawer = document.querySelector('dialog');
let selected = null;
const main = () => document.querySelector('main');
function updateView() {
    const compare = main().dataset.view === 'compare';
    view.textContent = compare ? '統合グリッド' : 'モデル比較';
    view.setAttribute('aria-pressed', String(compare));
    form.elements.view.value = main().dataset.view;
}
view.onclick = () => {
    main().dataset.view = main().dataset.view === 'compare' ? 'grid' : 'compare';
    updateView();
};
form.addEventListener('change', event => {
    if (event.target.name !== 'source') return;
    const chips = [...form.querySelectorAll('[name=source]')];
    if (!chips.some(chip => chip.checked)) chips.find(chip => chip !== event.target).checked = true;
    form.requestSubmit();
});
function detail(card) {
    const copy = card.cloneNode(true);
    copy.querySelector('.detail').remove();
    drawer.querySelector('div').replaceChildren(copy);
    drawer.showModal();
}
drawer.querySelector('#close').onclick = () => drawer.close();
drawer.addEventListener('close', () => drawer.querySelector('div').replaceChildren());
document.addEventListener('click', event => {
    const button = event.target.closest('main .detail');
    if (button) detail(button.closest('article'));
});
document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || drawer.open ||
        event.target.closest('input, textarea, button, a, video, [contenteditable]')) return;
    const cards = [...main().querySelectorAll('.columns article')].filter(card => card.offsetWidth);
    if (event.key === '/') form.elements.q.focus();
    else if (event.key === 'v') view.click();
    else if (['j', 'k'].includes(event.key) && cards.length) {
        const index = cards.indexOf(selected);
        selected?.classList.remove('selected');
        selected = cards[Math.max(0, Math.min(cards.length - 1, index + (event.key === 'j' ? 1 : -1)))];
        selected.classList.add('selected');
        selected.scrollIntoView({block: 'nearest'});
    } else if (cards.includes(selected) && event.key === 'Enter') detail(selected);
    else if (cards.includes(selected) && event.key === 's') location.href = selected.querySelector('.similar').href;
    else return;
    event.preventDefault();
});
async function updateResults() {
    if (main().dataset.pending !== 'true') return;
    try {
        const url = new URL(location.href);
        url.searchParams.set('_fragment', '1');
        const response = await fetch(url);
        if (!response.ok) throw new Error();
        const next = new DOMParser().parseFromString(await response.text(), 'text/html').querySelector('main');
        if (next.dataset.pending === 'true') {
            setTimeout(updateResults, 1200);
            return;
        }
        next.dataset.view = main().dataset.view;
        main().replaceWith(next);
        bindMore();
    } catch {
        main().querySelector('.banner').textContent = '検索結果の更新に失敗しました。検索をやり直してください。';
    }
}
bindMore();
updateView();
setTimeout(updateResults, 1200);
"""


class ResultCache:
    def __init__(self):
        self.pages: OrderedDict = OrderedDict()

    def add(self, rankings: dict[str, list[int]], source: str = "all", ocr: str = "", tags: str = "") -> str:
        token = secrets.token_urlsafe(32)
        self.pages[token] = (rankings, {"source": source, "ocr": ocr, "tags": tags})
        if len(self.pages) > 8:
            self.pages.popitem(last=False)
        return token

    def get(self, token: str) -> dict[str, list[int]]:
        rankings, _ = self.pages[token]
        self.pages.move_to_end(token)
        return rankings

    def filters(self, token: str) -> dict:
        return self.pages[token][1]


def more_results(conn: psycopg.Connection, cache: ResultCache, params: dict[str, str]) -> dict:
    offset_text = params.get("offset", "")
    mode = params.get("mode", "")
    if not offset_text.isascii() or not offset_text.isdecimal() or len(offset_text) > 18:
        raise ValueError("表示位置が不正です。")
    if mode != "rrf" and mode not in dict(COLUMNS):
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
    return {"html": "".join(render_card(card, **cache.filters(params["result"])) for card in cards),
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


def render_card(card: dict, *, source: str = "all", ocr: str = "", tags: str = "") -> str:
    liked, *quoted = card["chain"]
    link_params = {"similar": liked["id"]}
    if source != "all":
        link_params["source"] = source
    link_params.update({key: value for key, value in (("ocr", ocr), ("tags", tags)) if value})
    link = "/?" + urlencode(link_params)
    thread = "".join(f'<div class="thread">{render_tweet(t)}</div>' for t in card["thread"])
    quotes = "".join(f"<blockquote>{render_tweet(t)}</blockquote>" for t in quoted)
    return f'<article>{thread}{render_tweet(liked)}{quotes}<a class="similar" href="{link}">似たツイート</a> <button type="button" class="detail">詳細</button></article>'


class SearchPending(RuntimeError):
    pass


def render_column(conn, title, found, mode, token, link_params):
    initial = load_cards(conn, found[:LIMIT]) if found else []
    cards = "".join(render_card(card, **link_params) for card in initial)
    offset = min(LIMIT, len(found))
    hidden = " hidden" if offset >= len(found) else ""
    return (f'<section><h2>{title}</h2>'
            f'<div data-result="{token}" data-mode="{mode}" data-offset="{offset}">'
            f'<div class="cards">{cards or "<p>見つかりませんでした。</p>"}</div><footer>'
            f'<span class="count">{len(initial)}件表示 / 全{len(found)}件</span> '
            f'<button type="button" class="more"{hidden}>もっと表示</button>'
            f'<p class="error" role="status"></p></footer></div></section>')


def render_page(conn, params, encode_ruri, encode_qwen, result_cache=None):
    source = params.get("source", "all")
    root_condition(source)
    query = params.get("q", "").strip()
    ocr, tags = (params.get(key, "").strip() for key in ("ocr", "tags"))
    origin = params.get("similar", "") if not query else ""
    if origin and (not origin.isascii() or not origin.isdecimal() or len(origin) > 19
                   or int(origin) >= 2**63):
        raise ValueError("ツイート ID が不正です。")
    cache = result_cache if result_cache is not None else ResultCache()
    filter_args = {"source": source, "ocr": ocr, "tags": tags}
    eligible = ocr_filter(conn, ocr, source) if ocr else None
    if tags:
        tagged = set(search(conn, tags, "tags", encode_ruri, encode_qwen, source=source))
        eligible = tagged if eligible is None else eligible & tagged

    rankings, errors = {}, {}
    pending = False
    for mode, _ in sorted(COLUMNS, key=lambda column: column[0] not in ("fulltext", "tags")):
        try:
            if origin and mode in SIMILAR_MODES:
                found = similar(conn, int(origin), mode, source=source, candidates=None)
            elif query:
                found = search(conn, query, mode, encode_ruri, encode_qwen, source=source, candidates=None)
            else:
                continue
            rankings[mode] = list(dict.fromkeys(tweet for tweet in found if eligible is None or tweet in eligible))
        except SearchPending:
            pending = True
        except GpuBusy as error:
            errors[mode] = str(error)
        except Exception as error:
            errors[mode] = f"検索に失敗しました: {type(error).__name__}: {error}"
    if pending and params.get("_fragment") == "1":
        return '<main data-pending="true"></main>'
    if not query and not origin and eligible is not None:
        rankings["fulltext"] = sorted(eligible, reverse=True)
    if rankings:
        rankings["rrf"] = rrf(list(rankings.values()))
    view = "compare" if params.get("view") == "compare" else "grid"
    token = cache.add(rankings, source, ocr, tags) if rankings else ""
    columns = ""
    for mode, title in (("rrf", "統合結果"), *COLUMNS):
        if mode in rankings:
            columns += render_column(conn, title, rankings[mode], mode, token, filter_args)
        elif mode in errors:
            columns += f'<section data-mode="{mode}"><h2>{title}</h2><p>{html.escape(errors[mode])}</p></section>'
    banner = ("検索モデルを準備中です。利用できる結果を表示しています。" if pending
              else "一部の検索モデルを利用できません。" if errors else "")
    if errors and not pending:
        banner += " " + " ".join(dict.fromkeys(errors.values()))
    heading = ""
    if origin:
        heading = "".join(f"<h2>似たツイート</h2>{render_card(card, **filter_args)}"
                          for card in load_cards(conn, [int(origin)]))
    selected = {"likes", "bookmarks"} if source == "all" else set(source.split(","))
    chips = "".join(f'<label class="chip"><input type="checkbox" name="source" value="{value}"'
                    f'{" checked" if value in selected else ""}>{label}</label>'
                    for value, label in (("likes", "いいね"), ("bookmarks", "ブックマーク")))
    e = html.escape
    origin_input = f'<input type="hidden" name="similar" value="{origin}">' if origin else ""
    results = (f'<main data-view="{view}" data-pending="{str(pending).lower()}">'
               f'<p class="banner" role="status"{" hidden" if not banner else ""}>{e(banner)}</p>'
               f'{heading}<div class="columns">{columns}</div></main>')
    if params.get("_fragment") == "1":
        return results
    return (f'<!doctype html><html lang="ja"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>X の保存ツイート</title>'
            f'<style>{STYLE}</style><h1>保存ツイート</h1><form><input name=q value="{e(query)}" aria-label="検索" placeholder="検索">'
            f'<fieldset><legend>検索対象</legend>{chips}</fieldset>{origin_input}'
            f'<label>OCR <input name="ocr" value="{e(ocr)}"></label>'
            f'<label>PixAI タグ <input name="tags" value="{e(tags)}"></label>'
            f'<input type="hidden" name="view" value="{view}"><button>検索</button></form>'
            f'<button type="button" id="view">モデル比較</button>{results}'
            f'<dialog aria-label="ツイート詳細"><button type="button" id="close">閉じる</button><div></div></dialog>'
            f'<script>{SCRIPT}</script></html>')


def serve(conn: psycopg.Connection, data_dir: Path, host: str, port: int,
          encode_ruri: Callable[[str], list[float]], encode_qwen: Callable[[str], list[float]]) -> None:
    media_dir = data_dir / "media"
    result_cache = ResultCache()

    futures = OrderedDict()
    executor = ThreadPoolExecutor(max_workers=1)

    def infer(encoder, text):
        try:
            return encoder(text), None, ""
        except GpuBusy as error:
            return None, GpuBusy, str(error)
        except Exception as error:
            return None, RuntimeError, f"{type(error).__name__}: {error}"

    def background(encoder):
        def encode(text):
            key = encoder, text
            if key not in futures:
                if len(futures) >= 64:
                    oldest = next((job for job, future in futures.items() if future.done()), None)
                    if oldest is None:
                        raise GpuBusy("検索モデルの待ち行列が満杯です。")
                    del futures[oldest]
                futures[key] = executor.submit(infer, encoder, text)
            futures.move_to_end(key)
            future = futures[key]
            if not future.done():
                raise SearchPending()
            values, failure, message = future.result()
            if failure is not None:
                raise failure(message)
            return values
        return encode

    async_ruri, async_qwen = background(encode_ruri), background(encode_qwen)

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
            sources = parse_qs(url.query, keep_blank_values=True).get("source")
            if sources:
                params["source"] = ",".join(sources)
            fragment = params.get("_fragment") == "1"
            if not fragment:
                for key, future in list(futures.items()):
                    if future.done() and future.result()[1] is not None:
                        del futures[key]
            try:
                root_condition(params.get("source", "all"))
                query = params.get("q", "").strip()
                jobs = ((encode_ruri, RURI_QUERY_PREFIX + query), (encode_qwen, query))
                if fragment and query and any(key in futures and not futures[key].done() for key in jobs):
                    page = b'<main data-pending="true"></main>'
                else:
                    page = render_page(conn, params, async_ruri, async_qwen, result_cache).encode("utf-8")
            except ValueError as e:
                self.send_error(400, explain=str(e))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

    # 一度に一つの要求だけを処理する。モデルとデータベースの接続を要求の間で共有するため。
    try:
        with HTTPServer((host, port), Handler) as server:
            server.serve_forever()
    finally:
        executor.shutdown(cancel_futures=True)
