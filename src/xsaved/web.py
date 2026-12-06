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

MODEL_LABELS = dict(zip(
    ("rrf", *(mode for mode, _ in COLUMNS)),
    ("RRF", "ruri-v3", "VL-Text", "VL-Image", "PGroonga", "PixAI"),
))
ICONS = {
    "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/>',
    "heart": '<path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0l-1 1-1-1a5.5 5.5 0 0 0-7.8 7.8L12 21l8.8-8.6a5.5 5.5 0 0 0 0-7.8Z"/>',
    "bookmark": '<path d="M6 4h12v16l-6-4-6 4Z"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/>'
            '<rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
    "compare": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16m6-16v16"/>',
    "close": '<path d="m6 6 12 12M18 6 6 18"/>',
    "detail": '<path d="M14 4h6v6m0-6-7 7M10 20H4v-6m0 6 7-7"/>',
    "similar": '<path d="M12 3l2.4 6.6L21 12l-6.6 2.4L12 21l-2.4-6.6L3 12l6.6-2.4Z"/>',
    "alert": '<path d="M12 3 2 21h20Z"/><path d="M12 9v4m0 4h.01"/>',
    "link": '<path d="m10 13 4-4m-6 6-2 2a4 4 0 0 0 6 5l4-4a4 4 0 0 0 0-6m0-3 2-2a4 4 0 0 0-6-5L8 6a4 4 0 0 0 0 6"/>',
}


def icon(name: str) -> str:
    return ('<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


STYLE = """
:root {
  color-scheme: dark;
  --bg: #0F172A;
  --surface: #1B2336;
  --surface-hover: #202C43;
  --surface-elevated: #1C2740;
  --border: rgba(148, 163, 184, 0.14);
  --border-strong: rgba(148, 163, 184, 0.28);
  --fg: #F1F5F9;
  --fg-muted: #94A3B8;
  --fg-dim: #64748B;
  --accent: #22C55E;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body {
  margin: 0;
  min-height: 100vh;
  display: flex;
  flex-direction: column;
  background: var(--bg);
  color: var(--fg);
  font-family: "IBM Plex Sans", "Noto Sans JP", system-ui, -apple-system, sans-serif;
  -webkit-font-smoothing: antialiased;
}
button, input { font: inherit; color: inherit; }
button, .chip { cursor: pointer; }
button:disabled { cursor: wait; }
button, a, input, label { -webkit-tap-highlight-color: transparent; }
a { color: inherit; text-decoration: none; }
a:hover { color: #86efac; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
svg { width: 1rem; height: 1rem; flex-shrink: 0; vertical-align: middle; }
p { white-space: pre-wrap; }
.shell, main, .shortcuts { width: min(100%, 1360px); margin-inline: auto; padding-inline: 24px; }
.topbar {
  position: sticky; top: 0; z-index: 30;
  background: #0F172Aeb; backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
}
.search-row, .model-row, .search-box, .sources, .view-switch, .model-tabs, .refinements {
  display: flex; align-items: center;
}
.search-row { min-height: 56px; gap: 16px; }
.brand, .model-tabs, .count, .tweet-meta, kbd {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, monospace;
}
.brand { font-size: 15px; font-weight: 600; }
.search-box {
  flex: 1; min-width: 0; max-width: 672px; margin-inline: auto; min-height: 40px;
  gap: 8px; padding-inline: 12px; border-radius: 12px;
  background: var(--surface); border: 1px solid var(--border-strong); color: var(--fg-muted);
}
.search-box:focus-within {
  border-color: #22c55eb3; box-shadow: 0 0 0 2px #22c55e33;
}
.search-box input, .refinements input {
  background: transparent; border: 0; width: 100%; min-width: 0; color: var(--fg); font-size: 14px;
}
.search-box input:focus { outline: none; }
.icon-toggle, .model-tabs button, .detail, .similar, .more, .reset {
  display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  border: 0; border-radius: 8px; background: transparent; color: var(--fg-muted);
  padding: 6px 8px; white-space: nowrap;
  transition: color 140ms ease, background-color 140ms ease, box-shadow 140ms ease;
}
.icon-toggle:hover, .model-tabs button:hover, .detail:hover, .similar:hover, .more:hover, .reset:hover {
  color: var(--fg); background: rgba(148, 163, 184, 0.1);
}
.icon-toggle[aria-pressed=true], .chip:has(:checked), .model-tabs button[aria-pressed=true] {
  color: #86efac; background: #22c55e2e; box-shadow: inset 0 0 0 1px #22c55e73;
}
.view-switch { background: var(--surface); border: 1px solid var(--border-strong); padding: 2px; border-radius: 12px; }
.view-switch button { width: 32px; height: 32px; }
.sources { gap: 4px; border-left: 1px solid var(--border-strong); padding-left: 8px; }
.chip { font-size: 12px; position: relative; }
.chip input { position: absolute; width: 1px; height: 1px; opacity: 0; }
.chip:has(:focus-visible) { outline: 2px solid var(--accent); outline-offset: 2px; }
.model-row { justify-content: space-between; gap: 12px; padding: 2px 0 10px; }
.model-tabs { gap: 4px; overflow-x: auto; padding: 3px; scrollbar-width: none; }
.model-tabs button { font-size: 12px; padding: 4px 10px; }
.refinements { gap: 4px; }
.refinements input { width: 8rem; padding: 4px 8px; border: 1px solid var(--border); border-radius: 8px; background: var(--surface); font-size: 12px; }
.warmup-bar {
  position: absolute; bottom: 0; left: 0; right: 0; height: 2px;
  background: linear-gradient(90deg, transparent 0%, #F59E0B 45%, #FBBF24 55%, transparent 100%);
  background-size: 200% 100%; animation: sweep 1.6s linear infinite;
}
@keyframes sweep {
  0% { background-position: 100% 0; }
  100% { background-position: -100% 0; }
}
body:not(:has(main[data-pending=true])) .warmup-bar { display: none; }
main { flex: 1; padding-block: 24px; }
.banner {
  display: flex; align-items: start; gap: 8px;
  margin: 0 0 24px; padding: 12px 16px;
  border: 1px solid #fbbf2440; border-radius: 12px;
  background: #fbbf2414; color: #fde68a; font-size: 13px;
}
.banner[data-state=degraded] { background: #fb923c14; color: #fed7aa; border-color: #fb923c40; }
.columns > section[hidden] { display: none; }
h2 { margin: 0; font-size: 14px; font-weight: 500; }
[data-view=grid] .columns h2 { position: absolute; clip-path: inset(50%); }
[data-view=grid] .cards { columns: 3; column-gap: 20px; }
[data-view=compare] .columns { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; align-items: start; }
[data-view=compare] .columns > section {
  min-width: 0; border: 1px solid var(--border); border-radius: 16px; background: #101727;
}
[data-view=compare] h2 { padding: 12px 16px; border-bottom: 1px solid var(--border); }
[data-view=compare] h2::before {
  content: ""; display: inline-block; width: 6px; height: 6px; margin-right: 8px;
  border-radius: 50%; background: var(--accent); vertical-align: middle;
}
[data-view=compare] .cards { padding: 12px; max-height: 65vh; overflow-y: auto; scrollbar-width: thin; }
article {
  position: relative; display: inline-block; width: 100%; overflow: hidden; overflow-wrap: anywhere;
  margin-bottom: 20px; border-radius: 16px; background: var(--surface);
  border: 1px solid var(--border); cursor: pointer;
  transition: border-color 160ms ease, background-color 160ms ease, box-shadow 160ms ease;
}
article:not(:has(> .media)) { border-left: 2px solid #22c55e80; }
article:hover { background: var(--surface-hover); border-color: var(--border-strong); }
article.selected { border-color: #22c55ed9; box-shadow: 0 0 0 1px #22c55e73; }
article > p, article > .tweet-meta, article > blockquote, article > .thread { margin-inline: 20px; }
article p { font-size: 15px; line-height: 1.625; margin-block: 12px; }
.tweet-meta { display: flex; justify-content: space-between; gap: 8px; font-size: 11px; color: var(--fg-muted); margin-block: 12px; }
.tweet-meta a { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tweet-meta time { flex-shrink: 0; }
blockquote, .thread { border-left: 2px solid var(--border-strong); padding-left: 10px; margin: 10px 0; }
.media { display: grid; gap: 4px; grid-template-columns: repeat(auto-fit, minmax(min(8rem, 100%), 1fr)); background: #080C16; }
.media img, .media video { display: block; width: 100%; aspect-ratio: 4 / 3; object-fit: cover; }
[data-view=compare] article { margin-bottom: 12px; }
[data-view=compare] article p { font-size: 13px; }
article > .media + p, [data-view=compare] article > p {
  display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 4; overflow: hidden;
}
article > .media + p { font-size: 13px; -webkit-line-clamp: 2; }
.hover-actions {
  position: absolute; top: 10px; right: 10px; display: flex; gap: 4px;
  opacity: 0; transform: translateY(2px);
  transition: opacity 150ms ease, transform 150ms ease;
}
article:hover .hover-actions, article:focus-within .hover-actions, article.selected .hover-actions {
  opacity: 1; transform: translateY(0);
}
.hover-actions > * { background: #0F172Ae8; color: var(--fg); border: 1px solid var(--border); }
.hover-actions > *:hover { background: var(--accent); color: var(--bg); }
.columns footer { padding: 8px 12px; color: var(--fg-muted); font-size: 12px; }
.error:empty { display: none; }
.empty { padding-block: 72px; text-align: center; color: var(--fg-muted); }
.anchor { max-width: 672px; margin: 0 auto 24px; }
.anchor h2 { margin-bottom: 8px; }
.anchor article { border-color: #22c55e66; }
.shortcuts { padding-block: 12px; color: var(--fg-muted); font-size: 12px; }
.shortcuts span { display: inline-block; margin: 3px 12px 3px 0; }
kbd { border: 1px solid var(--border-strong); border-radius: 4px; padding: 1px 4px; }
dialog {
  width: min(calc(100% - 24px), 1024px); max-width: none; max-height: 88dvh;
  padding: 0; border: 1px solid var(--border-strong); border-radius: 16px;
  background: var(--surface); color: var(--fg); box-shadow: 0 24px 48px #0008;
}
dialog::backdrop { background: #000c; backdrop-filter: blur(4px); }
.inspector { display: grid; grid-template-columns: minmax(0, 62fr) minmax(0, 38fr); }
.inspector.text-only { grid-template-columns: 1fr; }
.inspector.text-only .stage { display: none; }
.inspector.text-only .inspector-panel { border-left: 0; }
dialog:has(.inspector.text-only) { width: min(calc(100% - 24px), 640px); }
.stage { display: grid; gap: 12px; align-content: center; background: #080C16; padding: 20px; min-height: 240px; overflow: auto; max-height: 86dvh; }
.stage img, .stage video { object-fit: contain; max-height: 72dvh; aspect-ratio: auto; }
.stage p { margin: 0; overflow-wrap: anywhere; }
.inspector-panel { display: flex; flex-direction: column; max-height: 86dvh; min-width: 0; border-left: 1px solid var(--border); }
.inspector-header, .inspector-footer { display: flex; align-items: center; justify-content: space-between; padding: 12px 20px; }
.inspector-header .tweet-meta { flex: 1; min-width: 0; margin: 0 8px 0 0; }
.inspector-content { padding: 0 20px 16px; overflow-y: auto; overflow-wrap: anywhere; flex: 1; }
.inspector-footer { border-top: 1px solid var(--border); }
.inspector-footer .similar { background: var(--accent); color: var(--bg); font-size: 12px; font-weight: 600; }
@media (max-width: 1279px) { [data-view=compare] .columns { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 1023px) { [data-view=grid] .cards { columns: 2; } }
@media (max-width: 767px) {
  .shell, main, .shortcuts { padding-inline: 16px; }
  .search-row, .model-row { flex-wrap: wrap; gap: 6px; padding-block: 6px; }
  .search-box { order: 1; flex-basis: 100%; max-width: none; }
  .view-switch { margin-left: auto; }
  .chip span { position: absolute; clip-path: inset(50%); width: 1px; overflow: hidden; }
  [data-view=compare] .columns { grid-template-columns: 1fr; }
  .inspector { grid-template-columns: 1fr; }
  .stage { max-height: 42dvh; min-height: 0; }
  .stage img, .stage video { max-height: 36dvh; }
  .inspector-panel { max-height: 42dvh; border-left: 0; border-top: 1px solid var(--border); }
}
@media (max-width: 639px) { [data-view=grid] .cards { columns: 1; } }
@media (hover: none) { .hover-actions { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; }
}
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
            const currentUrl = new URL(location.href);
            const currentLimit = Number(currentUrl.searchParams.get('limit') || 0);
            if (result.next_offset > currentLimit) {
                currentUrl.searchParams.set('limit', String(result.next_offset));
                history.replaceState(null, '', currentUrl);
            }
        } catch (failure) {
            error.textContent = failure.message + ' 再試行できます。';
        } finally {
            button.disabled = false;
        }
    });
});
}

const form = document.querySelector('form');
const viewButtons = [...form.querySelectorAll('[data-show]')];
const modelButtons = [...form.querySelectorAll('[data-model]')];
const drawer = document.querySelector('dialog');
let selected = null;
let model = 'rrf';
const main = () => document.querySelector('main');
function updateView() {
    const compare = main().dataset.view === 'compare';
    const panes = [...main().querySelectorAll('.columns > section')];
    for (const pane of panes) {
        const mode = pane.querySelector('[data-mode]').dataset.mode;
        pane.hidden = !compare && mode !== model;
    }
    for (const button of viewButtons) {
        button.setAttribute('aria-pressed', String(button.dataset.show === main().dataset.view));
    }
    for (const button of modelButtons) {
        button.setAttribute('aria-pressed', String(!compare && button.dataset.model === model));
    }
    form.elements.view.value = main().dataset.view;
}
function showView(view) {
    selected?.classList.remove('selected');
    selected = null;
    main().dataset.view = view;
    updateView();
}
for (const button of viewButtons) button.onclick = () => showView(button.dataset.show);
for (const button of modelButtons) button.onclick = () => {
    model = button.dataset.model;
    showView('grid');
};
const clearSearch = form.querySelector('#clear-search');
form.elements.q.addEventListener('input', () => clearSearch.hidden = !form.elements.q.value);
clearSearch.onclick = () => {
    form.elements.q.value = '';
    clearSearch.hidden = true;
    form.elements.q.focus();
};
form.addEventListener('change', event => {
    if (event.target.name !== 'source') return;
    const chips = [...form.querySelectorAll('[name=source]')];
    if (!chips.some(chip => chip.checked)) chips.find(chip => chip !== event.target).checked = true;
    form.requestSubmit();
});
function detail(card) {
    const copy = card.cloneNode(true);
    const inspector = drawer.querySelector('.inspector');
    const body = drawer.querySelector('.inspector-content');
    const stage = drawer.querySelector('.stage');
    const author = copy.querySelector(':scope > .tweet-meta');
    const mediaBlocks = [...copy.querySelectorAll('.media')];
    const actions = copy.querySelector('.hover-actions');
    drawer.querySelector('.inspector-header').prepend(author);
    drawer.querySelector('.inspector-footer .similar').href = actions.querySelector('.similar').href;
    actions.remove();
    inspector.classList.toggle('text-only', mediaBlocks.length === 0);
    stage.replaceChildren(...mediaBlocks);
    body.replaceChildren(...copy.childNodes);
    drawer.showModal();
}
drawer.querySelector('#close').onclick = () => drawer.close();
drawer.querySelector('#copy-url').onclick = async event => {
    const button = event.currentTarget;
    const status = drawer.querySelector('[role=status]');
    try {
        await navigator.clipboard.writeText(drawer.querySelector('.tweet-meta a').href);
        status.textContent = 'コピーしました';
    } catch {
        status.textContent = 'コピーできませんでした';
    }
    button.focus();
};
drawer.addEventListener('click', event => {
    if (event.target === drawer) drawer.close();
});
drawer.addEventListener('close', () => {
    for (const selector of ['.stage', '.inspector-content', '[role=status]']) {
        drawer.querySelector(selector).replaceChildren();
    }
    drawer.querySelector('.inspector').classList.remove('text-only');
    drawer.querySelector('.tweet-meta')?.remove();
});
document.addEventListener('click', event => {
    const card = event.target.closest('main article');
    if (card && (event.target.closest('.detail') || !event.target.closest('a, button, video'))) detail(card);
});
document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || drawer.open ||
        event.target.closest('input, textarea, button, a, video, [contenteditable]')) return;
    const cards = [...main().querySelectorAll('.columns article')].filter(card => card.offsetWidth);
    if (event.key === '/') form.elements.q.focus();
    else if (event.key === 'v') showView(main().dataset.view === 'compare' ? 'grid' : 'compare');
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
        for (const button of modelButtons) {
            button.hidden = !next.querySelector('[data-mode="' + button.dataset.model + '"]');
        }
        if (!next.querySelector('[data-mode="' + model + '"]')) model = 'rrf';
        bindMore();
        updateView();
    } catch {
        main().dataset.pending = 'false';
        const banner = main().querySelector('.banner');
        banner.dataset.state = 'degraded';
        banner.querySelector('span').textContent = '検索結果の更新に失敗しました。検索をやり直してください。';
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
        else f'<a href="/media/{e(path)}" target="_blank" rel="noopener"><img loading="lazy" src="/media/{e(path)}" alt=""></a>'
        for kind, path in tweet["media"]
    )
    return ((f'<div class="media">{items}</div>' if items else "")
            + f'<p>{e(tweet["content"])}</p>'
            + f'<header class="tweet-meta"><a href="{url}" target="_blank" rel="noopener">{e(tweet["nick"])} @{e(tweet["name"])}</a>'
              f'<time>{e(tweet["date"])}</time></header>')


def render_card(card: dict, *, source: str = "all", ocr: str = "", tags: str = "") -> str:
    liked, *quoted = card["chain"]
    link_params = {"similar": liked["id"]}
    if source != "all":
        link_params["source"] = source
    link_params.update({key: value for key, value in (("ocr", ocr), ("tags", tags)) if value})
    link = "/?" + urlencode(link_params)
    thread = "".join(f'<div class="thread">{render_tweet(t)}</div>' for t in card["thread"])
    quotes = "".join(f"<blockquote>{render_tweet(t)}</blockquote>" for t in quoted)
    return (f'<article>{thread}{render_tweet(liked)}{quotes}<div class="hover-actions">'
            f'<a class="similar" href="{link}" aria-label="似たツイート" title="似たツイート (s)">{icon("similar")}</a>'
            f'<button type="button" class="detail" aria-label="詳細" title="詳細">{icon("detail")}</button>'
            '</div></article>')


class SearchPending(RuntimeError):
    pass


def render_column(conn, title, found, mode, token, link_params, limit=LIMIT):
    initial = load_cards(conn, found[:limit]) if found else []
    cards = "".join(render_card(card, **link_params) for card in initial)
    offset = min(limit, len(found))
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
    limit_text = params.get("limit", "")
    limit = int(limit_text) if limit_text.isascii() and limit_text.isdecimal() and int(limit_text) > 0 else LIMIT
    limit = min(limit, 500)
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
    model_buttons = ""
    for mode, title in (("rrf", "統合結果"), *COLUMNS):
        if mode in rankings:
            columns += render_column(conn, title, rankings[mode], mode, token, filter_args, limit=limit)
        elif mode in errors:
            columns += (f'<section><h2>{title}</h2><div data-mode="{mode}" class="cards">'
                        f'<p>{html.escape(errors[mode])}</p></div></section>')
        model_buttons += (f'<button type="button" data-model="{mode}"'
                          f'{" hidden" if mode not in rankings and mode not in errors else ""}'
                          f' title="{title if mode in rankings or mode in errors else MODEL_LABELS[mode]}">'
                          f'{MODEL_LABELS[mode]}</button>')
    banner = ("検索モデルを準備中です。利用できる結果を表示しています。" if pending
              else "一部の検索モデルを利用できません。" if errors else "")
    if errors and not pending:
        banner += " " + " ".join(dict.fromkeys(errors.values()))
    heading = ""
    if origin:
        heading = "".join(f'<div class="anchor"><h2>似たツイート</h2>{render_card(card, **filter_args)}</div>'
                          for card in load_cards(conn, [int(origin)]))
    selected = {"likes", "bookmarks"} if source == "all" else set(source.split(","))
    chips = "".join(f'<label class="chip icon-toggle"><input type="checkbox" name="source" value="{value}"'
                    f'{" checked" if value in selected else ""}>{icon(glyph)}<span>{label}</span></label>'
                    for value, label, glyph in (("likes", "いいね", "heart"), ("bookmarks", "ブックマーク", "bookmark")))
    e = html.escape
    origin_input = f'<input type="hidden" name="similar" value="{origin}">' if origin else ""
    state = "warmup" if pending else "degraded"
    empty = ('<div class="empty"><p>保存したツイートを検索</p></div>'
             if not columns and not banner and not heading else "")
    results = (f'<main data-view="{view}" data-pending="{str(pending).lower()}">'
               f'<div class="banner" data-state="{state}" role="status"{" hidden" if not banner else ""}>'
               f'{icon("alert")}<span>{e(banner)}</span></div>'
               f'{heading}<div class="columns">{columns}</div>{empty}</main>')
    if params.get("_fragment") == "1":
        return results
    return (f'<!doctype html><html lang="ja"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>X の保存ツイート</title>'
            f'<style>{STYLE}</style></head><body><header class="topbar"><div class="shell">'
            f'<form role="search"><div class="search-row"><a class="brand" href="/">xsaved</a>'
            f'<div class="search-box">{icon("search")}'
            f'<input type="search" name="q" value="{e(query)}" aria-label="検索" placeholder="検索…" autocomplete="off">'
            f'<button type="button" class="icon-toggle" id="clear-search" aria-label="検索語をクリア"'
            f'{" hidden" if not query else ""}>{icon("close")}</button>'
            f'<div class="sources" role="group" aria-label="保存元">{chips}</div></div>'
            f'<div class="view-switch" role="group" aria-label="表示切替">'
            f'<button type="button" class="icon-toggle" data-show="grid" aria-label="グリッド表示" title="グリッド (v)">{icon("grid")}</button>'
            f'<button type="button" class="icon-toggle" data-show="compare" aria-label="モデル比較" title="モデル比較 (v)">{icon("compare")}</button>'
            f'</div></div><div class="model-row">'
            f'<div class="model-tabs" role="group" aria-label="検索モデル">{model_buttons}</div>'
            f'<div class="refinements"><input name="ocr" aria-label="OCR" placeholder="OCR" value="{e(ocr)}">'
            f'<input name="tags" aria-label="PixAI タグ" placeholder="PixAI タグ" value="{e(tags)}">'
            f'<button class="icon-toggle" aria-label="検索を実行" title="検索を実行">{icon("search")}</button></div></div>'
            f'{origin_input}<input type="hidden" name="view" value="{view}"></form>'
            f'</div><div class="warmup-bar" aria-hidden="true"></div></header>{results}'
            f'<footer class="shortcuts" aria-label="キーボードショートカット">'
            f'<span><kbd>/</kbd> 検索</span><span><kbd>j</kbd> <kbd>k</kbd> 投稿を選択</span>'
            f'<span><kbd>Enter</kbd> 詳細</span><span><kbd>s</kbd> 似たツイート</span>'
            f'<span><kbd>v</kbd> 表示切替</span><span><kbd>Esc</kbd> 閉じる</span></footer>'
            f'<dialog aria-label="ツイート詳細"><div class="inspector"><div class="stage"></div>'
            f'<div class="inspector-panel"><header class="inspector-header">'
            f'<button type="button" id="close" class="icon-toggle" aria-label="閉じる" autofocus>{icon("close")}</button></header>'
            f'<div class="inspector-content"></div><footer class="inspector-footer">'
            f'<a class="similar">{icon("similar")}似たツイート</a><span role="status"></span>'
            f'<button type="button" id="copy-url" class="icon-toggle" aria-label="URL をコピー">{icon("link")}</button>'
            f'</footer></div></div></dialog><script>{SCRIPT}</script></body></html>')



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
