from xlikes.ingest import ingest
from xlikes.web import media_file, render_page

L, Q = 1_900_000_000_000_000_100, 1_900_000_000_000_000_101


def test_page_shows_quotes_media_and_a_similar_link(conn, data_dir, write_meta, write_media):
    # ファイル名の quote_id は、そのツイートを引用したツイート。L が Q を引用している。
    write_meta("likes", L, content="猫の写真 <b>太字</b>", count=1)
    write_meta("likes", Q, quote_id=L, content="引用された猫")
    write_media(L, 1, b"cat")
    ingest(conn, data_dir)

    page = render_page(conn, {"q": "猫", "mode": "fulltext"}, None, None)
    assert "猫の写真 &lt;b&gt;太字&lt;/b&gt;" in page
    assert "<blockquote>" in page and "引用された猫" in page
    assert f'src="/media/{L}_1.jpg"' in page
    assert f'href="/?similar={L}&mode=rrf"' in page


def test_search_errors_are_shown_on_the_page(conn):
    def broken(text):
        raise RuntimeError("model is not loaded")

    page = render_page(conn, {"q": "猫", "mode": "ruri"}, broken, broken)
    assert "検索に失敗しました: RuntimeError: model is not loaded" in page


def test_media_file_stays_inside_the_media_directory(data_dir, write_media):
    write_media(L, 1, b"cat")
    (data_dir / "secret.txt").write_text("x")
    media_dir = data_dir / "media"
    assert media_file(media_dir, f"{L}_1.jpg") == (media_dir / f"{L}_1.jpg").resolve()
    assert media_file(media_dir, "../secret.txt") is None
    assert media_file(media_dir, "missing.jpg") is None
