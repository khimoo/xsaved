from xlikes.ingest import ingest
from xlikes.web import media_file, render_page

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
    assert page.count("<section>") == 4
    assert "全文検索" in page and "Qwen（画像）" in page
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
