from xsaved.ingest import ingest
from xsaved.web import COLUMNS, media_file, render_page

L, Q = 1_900_000_000_000_000_100, 1_900_000_000_000_000_101


def setup(conn, data_dir, write_meta, write_media):
    # ファイル名の quote_id は、そのツイートを引用したツイート。L が Q を引用している。
    write_meta("likes", L, content="猫の写真 <b>太字</b>", count=1)
    write_meta("likes", Q, quote_id=L, content="引用された猫")
    write_media(L, 1, b"cat")
    ingest(conn, data_dir)


def test_page_shows_one_column_per_method_with_quotes_media_and_a_similar_link(conn, data_dir, write_meta,
                                                                               write_media):
    setup(conn, data_dir, write_meta, write_media)
    page = render_page(conn, {"q": "猫"}, lambda text: [1.0] + [0.0] * 767, lambda text: [1.0] + [0.0] * 2047)
    assert page.count("<section>") == len(COLUMNS)
    assert "全文検索" in page and "Qwen（画像と動画）" in page
    # 埋め込みのない列は空になり、全文検索の列に結果が出る。
    assert "見つかりませんでした" in page
    assert "猫の写真 &lt;b&gt;太字&lt;/b&gt;" in page
    assert "<blockquote>" in page and "引用された猫" in page
    assert f'src="/media/{L}_1.jpg"' in page
    assert f'href="/?similar={L}"' in page


def test_a_failing_method_does_not_hide_the_other_columns(conn, data_dir, write_meta, write_media):
    setup(conn, data_dir, write_meta, write_media)

    def broken(text):
        raise RuntimeError("out of GPU memory")

    page = render_page(conn, {"q": "猫"}, broken, broken)
    assert page.count("検索に失敗しました: RuntimeError: out of GPU memory") == 3
    assert "猫の写真" in page


def test_busy_gpu_is_reported_without_hiding_fulltext(conn, data_dir, write_meta, write_media):
    from xsaved.embed import GpuBusy

    setup(conn, data_dir, write_meta, write_media)

    def busy(text):
        raise GpuBusy("GPU を使うほかの計算が終わるまで待つ")

    page = render_page(conn, {"q": "猫"}, busy, busy)
    assert page.count("<p>GPU を使うほかの計算が終わるまで待つ</p>") == 3
    assert "検索に失敗しました" not in page
    assert "猫の写真" in page


def test_similar_page_has_no_fulltext_column(conn, data_dir, write_meta, write_media):
    setup(conn, data_dir, write_meta, write_media)
    page = render_page(conn, {"similar": str(L)}, None, None)
    assert page.count("<section>") == 3
    assert "全文検索" not in page


def test_media_file_stays_inside_the_media_directory(data_dir, write_media):
    write_media(L, 1, b"cat")
    (data_dir / "secret.txt").write_text("x")
    media_dir = data_dir / "media"
    assert media_file(media_dir, f"{L}_1.jpg") == (media_dir / f"{L}_1.jpg").resolve()
    assert media_file(media_dir, "../secret.txt") is None
    assert media_file(media_dir, "missing.jpg") is None


def test_reply_parents_are_shown_above_the_liked_tweet(conn, data_dir, write_meta):
    P = 1_900_000_000_000_000_102
    write_meta("likes", L, content="いいねした返信", reply_id=P)
    write_meta("replies", P, content="返信先の本文")
    ingest(conn, data_dir)

    # 全文検索は返信先の文字も対象にするので、返信先の語でいいねした返信が見つかる。
    page = render_page(conn, {"q": "返信先の本文"}, lambda text: [1.0] + [0.0] * 767,
                       lambda text: [1.0] + [0.0] * 2047)
    assert '<div class="thread">' in page
    assert page.index("返信先の本文</p>") < page.index("いいねした返信</p>")


def test_cached_columns_load_only_slices_and_never_repeat_search(monkeypatch):
    import re

    from xsaved import web

    ids = list(range(L, L + 125))
    searched, loaded = [], []

    def find(conn, query, mode, ruri, qwen, *, source="all", candidates=100):
        searched.append((mode, candidates))
        return ids + ids[:3]

    def cards(conn, selected):
        loaded.append(selected)
        return [{"thread": [], "chain": [{"id": t, "name": "a", "nick": "a", "date": "",
                 "content": f"card-{t}", "media": []}]} for t in selected if t != ids[25]]

    monkeypatch.setattr(web, "search", find)
    monkeypatch.setattr(web, "load_cards", cards)
    cache = web.ResultCache()
    page = web.render_page(None, {"q": "猫"}, None, None, cache)
    token = re.search(r'data-result="([^"]+)"', page)[1]
    assert searched == [(mode, None) for mode, _ in web.COLUMNS]
    assert loaded == [ids[:20]] * len(web.COLUMNS)
    assert page.count("<article>") == 20 * len(web.COLUMNS)
    assert f"card-{ids[20]}" not in page
    assert "overflow-y: auto" in page
    searched.clear()
    batches = [web.more_results(None, cache, {"result": token, "mode": "ruri", "offset": str(offset)})
               for offset in range(20, 125, 20)]
    assert [b["next_offset"] for b in batches] == [40, 60, 80, 100, 120, 125]
    assert batches[0]["html"].count("<article>") == 19
    assert batches[-1]["html"].count("<article>") == 5
    assert all(b["total"] == 125 for b in batches)
    other = web.more_results(None, cache, {"result": token, "mode": "fulltext", "offset": "20"})
    assert other["html"] == batches[0]["html"]
    assert web.more_results(None, cache, {"result": token, "mode": "ruri", "offset": "125"})["html"] == ""
    assert searched == []


def test_result_cache_evicts_whole_pages_and_refreshes_on_read():
    import pytest

    from xsaved.web import ResultCache

    cache = ResultCache()
    tokens = [cache.add({"ruri": [i], "fulltext": [i + 1]}) for i in range(8)]
    assert cache.get(tokens[0]) == {"ruri": [0], "fulltext": [1]}
    cache.add({"ruri": [9]})
    with pytest.raises(KeyError):
        cache.get(tokens[1])
    assert cache.get(tokens[0])["fulltext"] == [1]


def test_more_rejects_invalid_offsets_modes_and_missing_results():
    import pytest

    from xsaved.web import ResultCache, more_results

    cache = ResultCache()
    token = cache.add({"ruri": [L], "fulltext": []})
    for offset in ("-1", "2", "1.5", "bad", "", "١"):
        with pytest.raises(ValueError):
            more_results(None, cache, {"result": token, "mode": "ruri", "offset": offset})
    with pytest.raises(ValueError):
        more_results(None, cache, {"result": token, "mode": "rrf", "offset": "0"})
    with pytest.raises(KeyError):
        more_results(None, cache, {"result": "expired", "mode": "ruri", "offset": "0"})
    assert more_results(None, cache, {"result": token, "mode": "fulltext", "offset": "0"}) == {
        "html": "", "next_offset": 0, "total": 0,
    }


def test_more_http_returns_utf8_json_and_preserves_results_after_failure(monkeypatch, tmp_path):
    import json
    import re
    import threading
    from http.server import HTTPServer
    from urllib.error import HTTPError
    from urllib.request import urlopen

    import pytest

    from xsaved import web

    servers = []

    class Server(HTTPServer):
        def serve_forever(self):
            servers.append(self)

    monkeypatch.setattr(web, "HTTPServer", Server)
    ids = list(range(L, L + 43))
    searches = []
    fail = False

    def find(*args, **kwargs):
        searches.append(kwargs)
        return ids

    def cards(conn, selected):
        if fail:
            raise RuntimeError("temporary load failure")
        return [{"thread": [], "chain": [{"id": t, "name": "a", "nick": "a", "date": "",
                 "content": "猫 <script>", "media": []}]} for t in selected]

    monkeypatch.setattr(web, "search", find)
    monkeypatch.setattr(web, "load_cards", cards)
    web.serve(None, tmp_path, "127.0.0.1", 0, None, None)
    server = servers[0]
    thread = threading.Thread(target=HTTPServer.serve_forever, args=(server,))
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def get(path):
        with urlopen(base + path, timeout=5) as response:
            return response.headers, response.read().decode("utf-8")

    try:
        _, page = get("/?q=cat")
        token = re.search(r'data-result="([^"]+)"', page)[1]
        path = f"/more?result={token}&mode=ruri&offset=20"
        fail = True
        with pytest.raises(HTTPError) as error:
            get(path)
        assert error.value.code == 500
        assert "追加表示に失敗" in json.loads(error.value.read())["error"]
        fail = False
        headers, body = get(path)
        result = json.loads(body)
        assert headers["Content-Type"] == "application/json; charset=utf-8"
        assert "猫 &lt;script&gt;" in result["html"]
        assert result["next_offset"] == 40 and result["total"] == 43
        assert result["html"].count("<article>") == 20
        _, body = get(f"/more?result={token}&mode=ruri&offset=40")
        assert json.loads(body)["html"].count("<article>") == 3
        assert len(searches) == len(web.COLUMNS)
        for suffix, status in ((f"result={token}&mode=rrf&offset=0", 400),
                               (f"result={token}&mode=ruri&offset=-1", 400),
                               (f"result={token}&mode=ruri&offset=44", 400),
                               (f"result={token}&mode=ruri&offset=no", 400),
                               ("result=expired&mode=ruri&offset=0", 404)):
            with pytest.raises(HTTPError) as error:
                get("/more?" + suffix)
            assert error.value.code == status
            message = json.loads(error.value.read())["error"]
            if status == 404:
                assert "再検索" in message
        for _ in range(8):
            get("/?q=new")
        with pytest.raises(HTTPError) as error:
            get(path)
        assert error.value.code == 404
    finally:
        server.shutdown()
        thread.join(5)
        server.server_close()


def test_bookmark_http_selector_links_and_more_snapshot(conn, data_dir, monkeypatch):
    import json
    import re
    import threading
    from http.server import HTTPServer
    from urllib.error import HTTPError
    from urllib.request import urlopen

    import pytest

    from xsaved import web

    servers = []

    class Server(HTTPServer):
        def serve_forever(self):
            servers.append(self)

    monkeypatch.setattr(web, "HTTPServer", Server)
    ids = list(range(L, L + 43))
    for tweet_id in ids:
        conn.execute("INSERT INTO tweets (id, liked, bookmarked, metadata, media_count, search_text)"
                     " VALUES (%s, false, true, '{\"content\":\"bookmark cat\"}', 0, 'cat')", (tweet_id,))
    encoded = []

    def encode(size):
        def query(text):
            encoded.append(text)
            return [1.0] + [0.0] * (size - 1)
        return query

    web.serve(conn, data_dir, "127.0.0.1", 0, encode(768), encode(2048))
    server = servers[0]
    thread = threading.Thread(target=HTTPServer.serve_forever, args=(server,))
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def get(path):
        with urlopen(base + path, timeout=5) as response:
            return response.read().decode("utf-8")

    try:
        page = get("/?q=cat&source=bookmarks")
        assert '<option value="bookmarks" selected>' in page
        assert 'name=q value="cat"' in page
        assert '検索対象' in page and '保存ツイート' in page
        assert page.count("<article>") == 20
        assert f'/?similar={L}&source=bookmarks' in page
        token = re.search(r'data-result="([^"]+)"', page)[1]
        assert len(encoded) == 3
        conn.execute("UPDATE tweets SET bookmarked = false, liked = true")
        batch = json.loads(get(f"/more?result={token}&mode=fulltext&offset=20&source=likes"))
        assert batch["html"].count("<article>") == 20
        assert f'/?similar={ids[20]}&source=bookmarks' in batch["html"]
        assert batch["total"] == 43 and batch["next_offset"] == 40
        assert len(encoded) == 3
        empty = json.loads(get(f"/more?result={token}&mode=ruri&offset=0"))
        assert empty == {"html": "", "next_offset": 0, "total": 0}
        for path in ("/?source=bad", "/?source=", "/?source=%E7%8C%AB", "/?q=cat&source=bad",
                     f"/?similar={L}&source=bad"):
            with pytest.raises(HTTPError) as error:
                get(path)
            assert error.value.code == 400
        assert len(encoded) == 3
        page = get(f"/?similar={L}&q=&source=bookmarks")
        assert '<option value="bookmarks" selected>' in page
        assert f'name="similar" value="{L}"' in page
        assert 'name=q value=""' in page
        assert f'/?similar={L}&source=bookmarks' in page
        assert 'Number(' not in web.SCRIPT and 'parseInt(' not in web.SCRIPT
    finally:
        server.shutdown()
        thread.join(5)
        server.server_close()


def test_bookmark_page_displays_quotes_and_reply_thread(conn, data_dir, write_meta):
    parent = Q + 1
    write_meta("bookmarks", L, content="bookmark", reply_id=parent)
    write_meta("bookmarks", Q, quote_id=L, content="quote")
    write_meta("replies", parent, content="parent")
    ingest(conn, data_dir)
    page = render_page(conn, {"q": "quote", "source": "bookmarks"},
                       lambda _: [1.0] + [0.0] * 767, lambda _: [1.0] + [0.0] * 2047)
    assert "<blockquote>" in page
    assert 'class="thread"' in page
    assert page.index("parent</p>") < page.index("bookmark</p>")
    assert f'/?similar={L}&source=bookmarks' in page


def test_nonempty_query_returns_from_similar_to_regular_search(conn, data_dir, write_meta):
    write_meta("bookmarks", L, content="new query")
    ingest(conn, data_dir)
    page = render_page(conn, {"similar": str(L), "q": "new query", "source": "bookmarks"},
                       lambda _: [1.0] + [0.0] * 767, lambda _: [1.0] + [0.0] * 2047)
    assert page.count("<section>") == len(COLUMNS)
    assert "全文検索" in page
    assert "new query</p>" in page
    assert '<h2>似たツイート</h2>' not in page
    assert 'type="hidden" name="similar"' not in page
    assert 'name=q value="new query"' in page
    assert '<option value="bookmarks" selected>' in page
    assert f'/?similar={L}&source=bookmarks' in page


def test_empty_query_keeps_similar_when_source_changes(conn, data_dir, write_meta):
    write_meta("bookmarks", L, content="origin")
    ingest(conn, data_dir)
    for query in ("", "   "):
        for source in ("bookmarks", "likes", "all"):
            page = render_page(conn, {"similar": str(L), "q": query, "source": source}, None, None)
            assert page.count("<section>") == 3
            assert "全文検索" not in page
            assert '<h2>似たツイート</h2>' in page
            assert "origin</p>" in page
            assert f'type="hidden" name="similar" value="{L}"' in page
            assert f'<option value="{source}" selected>' in page


def test_tag_column_is_in_search_but_not_in_similar(conn, data_dir, write_meta, write_media):
    setup(conn, data_dir, write_meta, write_media)

    def broken(text):
        raise RuntimeError("out of GPU memory")

    page = render_page(conn, {"q": "猫"}, broken, broken)
    assert "PixAI タグ（作品とキャラクター）" in page
    # タグの検索はモデルを使わないので、意味検索が失敗しても動く。
    assert page.count("検索に失敗しました") == 3
    assert "PixAI タグ" not in render_page(conn, {"similar": str(L)}, None, None)


def test_serve_preload_runs_both_encoders_before_serving(conn, data_dir, monkeypatch):
    import sys
    import types

    from xsaved import cli, embed, web

    events = []

    def make_encoders():
        return (
            lambda text: events.append(("ruri", text)) or [0.0],
            lambda text: events.append(("qwen", text)) or [0.0],
        )

    def fake_serve(c, d, host, port, ruri, qwen):
        events.append(("serve", host, port))

    monkeypatch.setattr(cli, "query_encoders", make_encoders)
    monkeypatch.setattr(web, "serve", fake_serve)

    assert cli.main(["serve", "--port", "9999"]) == 0
    assert events == [("serve", "127.0.0.1", 9999)]

    events.clear()
    assert cli.main(["serve", "--port", "9999", "--preload"]) == 0
    assert events == [("ruri", "warmup"), ("qwen", "warmup"), ("serve", "127.0.0.1", 9999)]

    monkeypatch.delenv("XSAVED_DEVICE", raising=False)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)))
    assert embed.inference_device() == "cpu"
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True)))
    assert embed.inference_device() == "cuda"
    monkeypatch.setenv("XSAVED_DEVICE", "cpu")
    assert embed.inference_device() == "cpu"
