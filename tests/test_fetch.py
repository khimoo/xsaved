import json
import shlex
import sys
from pathlib import Path

import pytest

from xsaved import cli
from xsaved.fetch import ABORT_AFTER, STOPPED_AFTER
from xsaved.ingest import ingest

L, Q, R, S = (1_900_000_000_000_000_040 + i for i in range(4))
LIKES_URL = "https://x.com/someone/likes"
BOOKMARKS_URL = "https://x.com/i/bookmarks"


def status_url(tweet_id):
    return f"https://x.com/i/status/{tweet_id}"


@pytest.fixture
def gallery_dl(tmp_path, monkeypatch):
    """シナリオを受け取り、gallery-dl の代わりのスクリプトを使うように設定して、呼び出しの記録を返す関数を返す。"""
    wrapper = tmp_path / "gallery-dl"
    fake = Path(__file__).with_name("fake_gallery_dl.py")
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    log = tmp_path / "gallery-dl.log"
    scenario = tmp_path / "scenario.json"
    monkeypatch.setenv("XSAVED_GALLERY_DL", str(wrapper))
    monkeypatch.setenv("XSAVED_X_USER", "someone")
    monkeypatch.setenv("FAKE_GDL_LOG", str(log))
    monkeypatch.setenv("FAKE_GDL_SCENARIO", str(scenario))

    def configure(entries):
        # sync はブックマーク欄も取得するので、シナリオになければ空のブックマーク欄を返す。
        scenario.write_text(json.dumps({BOOKMARKS_URL: {"returncode": 0, "tweets": []}, **entries}), encoding="utf-8")
        return lambda: [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return configure


def ids(conn, liked):
    return {t for (t,) in conn.execute("SELECT id FROM tweets WHERE liked = %s", (liked,))}


def test_fetch_likes_passes_layout_and_abort(conn, data_dir, gallery_dl):
    calls = gallery_dl({LIKES_URL: {"returncode": 0, "tweets": [
        {"tweet_id": L, "content": "いいね"}, {"tweet_id": Q, "quote_id": L, "content": "引用元"}]}})

    assert cli.main(["fetch", "likes"]) == 0

    (call,) = calls()
    assert call["urls"] == [LIKES_URL]
    assert call["args"][call["args"].index("-d") + 1] == str(data_dir / "media")
    assert call["args"][call["args"].index("--download-archive") + 1] == str(data_dir / "gallery-dl-archive.sqlite3")
    assert call["args"][call["args"].index("--cookies-from-browser") + 1] == "firefox"
    extractor = call["config"]["extractor"]
    assert extractor["skip"] == f"abort:{ABORT_AFTER}"
    assert extractor["twitter"]["text-tweets"] is True
    assert extractor["twitter"]["quoted"] is True
    assert (data_dir / "meta" / "likes" / f"{Q}_{L}.json").exists()
    assert conn.execute("SELECT ok FROM runs WHERE kind = 'fetch-likes'").fetchone() == (True,)


def test_fetch_likes_failure_is_recorded(conn, data_dir, gallery_dl):
    gallery_dl({LIKES_URL: {"returncode": 4, "tweets": []}})
    assert cli.main(["fetch", "likes"]) == 1
    assert conn.execute("SELECT ok, error FROM runs WHERE kind = 'fetch-likes'").fetchone() == (
        False, "gallery-dl exited with 4")


def test_sync_follows_quote_chain_once(conn, data_dir, gallery_dl):
    calls = gallery_dl({
        LIKES_URL: {"returncode": 0, "tweets": [
            {"tweet_id": L, "content": "いいね"}, {"tweet_id": Q, "quote_id": L, "content": "引用元"}]},
        status_url(Q): {"returncode": 0, "tweets": [
            {"tweet_id": Q, "content": "引用元"}, {"tweet_id": R, "quote_id": Q, "content": "引用元の引用元"}]},
    })

    assert cli.main(["sync"]) == 0
    assert ids(conn, True) == {L}
    assert ids(conn, False) == {Q, R}
    assert conn.execute("SELECT search_text FROM tweets WHERE id = %s", (L,)).fetchone() == (
        "いいね\n引用元\n引用元の引用元",)

    # R は Q の取得で連鎖の終わりまで辿られているので、二度目の同期では引用元を取り直さない。
    assert cli.main(["sync"]) == 0
    assert [call["urls"] for call in calls()] == [
        [LIKES_URL], [BOOKMARKS_URL], [status_url(Q)], [LIKES_URL], [BOOKMARKS_URL]]


def test_unavailable_quote_is_not_retried(conn, data_dir, gallery_dl):
    calls = gallery_dl({LIKES_URL: {"returncode": 0, "tweets": [
        {"tweet_id": L, "content": "いいね"}, {"tweet_id": Q, "quote_id": L, "content": "消えた引用元"}]}})

    assert cli.main(["sync"]) == 0
    assert cli.main(["sync"]) == 0

    assert conn.execute("SELECT tweet_id, ok FROM quote_fetches").fetchall() == [(Q, False)]
    assert [call["urls"] for call in calls()] == [
        [LIKES_URL], [BOOKMARKS_URL], [status_url(Q)], [LIKES_URL], [BOOKMARKS_URL]]


def test_fetch_likejs_skips_known_likes(conn, data_dir, gallery_dl, tmp_path):
    calls = gallery_dl({
        LIKES_URL: {"returncode": 0, "tweets": [{"tweet_id": L, "content": "既知"}]},
        status_url(R): {"returncode": 0, "tweets": [{"tweet_id": R, "content": "古いいいね"}]},
    })
    assert cli.main(["sync"]) == 0
    likejs = tmp_path / "like.js"
    items = [{"like": {"tweetId": str(t), "fullText": "", "expandedUrl": ""}} for t in (L, R, S)]
    likejs.write_text("window.YTD.like.part0 = " + json.dumps(items), encoding="utf-8")

    assert cli.main(["fetch", "likejs", str(likejs)]) == 0
    assert calls()[-1]["urls"] == [status_url(R), status_url(S)]
    assert cli.main(["ingest"]) == 0
    assert ids(conn, True) == {L, R}


def write_likejs(path, tweet_ids):
    items = [{"like": {"tweetId": str(t), "fullText": "", "expandedUrl": ""}} for t in tweet_ids]
    path.write_text("window.YTD.like.part0 = " + json.dumps(items), encoding="utf-8")
    return path


def test_fetch_likejs_resumes_and_does_not_retry_unavailable(conn, data_dir, gallery_dl, tmp_path):
    # 全件では数万件になるので、件数を区切って何度も実行する。
    calls = gallery_dl({
        status_url(L): {"returncode": 0, "tweets": [{"tweet_id": L, "content": "一件目"}]},
        status_url(R): {"returncode": 0, "tweets": [{"tweet_id": R, "content": "三件目"}]},
    })
    likejs = write_likejs(tmp_path / "like.js", [L, Q, R, S])

    assert cli.main(["fetch", "likejs", "--limit", "2", str(likejs)]) == 0
    assert calls()[-1]["urls"] == [status_url(L), status_url(Q)]
    # 取得できなかった Q は記録して、次からは取り直さない。登録前の L も、メタデータがあるので取り直さない。
    assert cli.main(["fetch", "likejs", "--limit", "2", str(likejs)]) == 0
    assert calls()[-1]["urls"] == [status_url(R), status_url(S)]
    assert cli.main(["fetch", "likejs", str(likejs)]) == 0
    assert len(calls()) == 2
    assert cli.main(["ingest"]) == 0
    assert ids(conn, True) == {L, R}
    assert dict(conn.execute("SELECT tweet_id, ok FROM likejs_fetches").fetchall()) == {L: True, Q: False, R: True, S: False}


def test_fetch_likejs_does_not_record_tail_after_a_stop(conn, data_dir, gallery_dl, tmp_path):
    # アカウントのロックや回線の切断で途中から全部失敗したら、その先を取得できないものとして記録しない。
    tweet_ids = [2_000_000_000_000_000_000 + i for i in range(STOPPED_AFTER + 2)]
    gallery_dl({status_url(t): {"returncode": 0, "tweets": [{"tweet_id": t}]} for t in tweet_ids[:2]})
    likejs = write_likejs(tmp_path / "like.js", tweet_ids)

    assert cli.main(["fetch", "likejs", str(likejs)]) == 1
    assert dict(conn.execute("SELECT tweet_id, ok FROM likejs_fetches").fetchall()) == {
        tweet_ids[0]: True, tweet_ids[1]: True}


def test_quotes_after_a_stop_are_fetched_again(conn, data_dir, gallery_dl):
    liked = [2_100_000_000_000_000_000 + i for i in range(STOPPED_AFTER + 1)]
    quoted = [2_200_000_000_000_000_000 + i for i in range(STOPPED_AFTER + 1)]
    timeline = [{"tweet_id": t} for t in liked] + [{"tweet_id": q, "quote_id": t} for t, q in zip(liked, quoted)]
    calls = gallery_dl({
        LIKES_URL: {"returncode": 0, "tweets": timeline},
        status_url(quoted[0]): {"returncode": 0, "tweets": [{"tweet_id": quoted[0]}]},
    })

    assert cli.main(["sync"]) == 1
    assert conn.execute("SELECT tweet_id, ok FROM quote_fetches").fetchall() == [(quoted[0], True)]
    assert cli.main(["sync"]) == 1
    assert calls()[-1]["urls"] == [status_url(q) for q in quoted[1:]]


def test_sync_follows_replies_to_the_root_once(conn, data_dir, gallery_dl):
    # L は R への返信で、R は S への返信。S はルートで、引用元 Q を持つ。
    calls = gallery_dl({
        LIKES_URL: {"returncode": 0, "tweets": [{"tweet_id": L, "reply_id": R, "content": "返信"}]},
        status_url(R): {"returncode": 0, "tweets": [{"tweet_id": R, "reply_id": S, "content": "返信先"}]},
        status_url(S): {"returncode": 0, "tweets": [
            {"tweet_id": S, "content": "ルート"}, {"tweet_id": Q, "quote_id": S, "content": "ルートの引用元"}]},
        status_url(Q): {"returncode": 0, "tweets": [{"tweet_id": Q, "content": "ルートの引用元"}]},
    })

    assert cli.main(["sync"]) == 0
    assert ids(conn, True) == {L}
    assert ids(conn, False) == {R, S, Q}
    assert conn.execute("SELECT replying_id, replied_id FROM replies ORDER BY 1").fetchall() == [(L, R), (R, S)]
    assert conn.execute("SELECT search_text FROM tweets WHERE id = %s", (L,)).fetchone() == (
        "返信\n返信先\nルート\nルートの引用元",)

    assert cli.main(["sync"]) == 0
    urls = [call["urls"] for call in calls()]
    assert urls[:4] == [[LIKES_URL], [BOOKMARKS_URL], [status_url(R)], [status_url(S)]]
    assert urls.count([status_url(R)]) == 1 and urls.count([status_url(S)]) == 1


def test_unavailable_reply_parent_is_not_retried(conn, data_dir, gallery_dl):
    calls = gallery_dl({LIKES_URL: {"returncode": 0, "tweets": [{"tweet_id": L, "reply_id": R, "content": "返信"}]}})

    assert cli.main(["sync"]) == 0
    assert cli.main(["sync"]) == 0

    assert conn.execute("SELECT tweet_id, ok FROM reply_fetches").fetchall() == [(R, False)]
    assert [call["urls"] for call in calls()] == [
        [LIKES_URL], [BOOKMARKS_URL], [status_url(R)], [LIKES_URL], [BOOKMARKS_URL]]



@pytest.mark.parametrize("failed", ["likes", "bookmarks", None])
def test_sync_fetches_both_timelines_and_ingests_even_if_one_fails(conn, data_dir, gallery_dl, failed):
    calls = gallery_dl({
        LIKES_URL: {"returncode": 4 if failed == "likes" else 0, "tweets": [{"tweet_id": L, "content": "like"}]},
        BOOKMARKS_URL: {"returncode": 4 if failed == "bookmarks" else 0,
                        "tweets": [{"tweet_id": Q, "content": "bookmark", "reply_id": R}]},
        status_url(R): {"returncode": 0, "tweets": [{"tweet_id": R, "content": "parent"}]},
    })
    assert cli.main(["sync"]) == (0 if failed is None else 1)
    assert conn.execute("SELECT liked, bookmarked FROM tweets WHERE id = %s", (L,)).fetchone() == (True, False)
    assert conn.execute("SELECT liked, bookmarked, search_text FROM tweets WHERE id = %s", (Q,)).fetchone() == (
        False, True, "bookmark\nparent")
    assert [call["urls"] for call in calls()] == [[LIKES_URL], [BOOKMARKS_URL], [status_url(R)]]
    assert conn.execute("SELECT ok FROM runs WHERE kind = 'fetch-bookmarks'").fetchone() == (failed != "bookmarks",)


def test_skip_filter_counts_only_tweets_saved_from_the_same_timeline(conn, data_dir, write_meta, gallery_dl, monkeypatch):
    write_meta("likes", L)
    write_meta("likejs", R)
    write_meta("bookmarks", Q)
    write_meta("bookmarks", S, quote_id=Q)
    (data_dir / "meta" / "bookmarks" / "bad_0.json").write_text("{}")
    calls = gallery_dl({LIKES_URL: {"returncode": 0, "tweets": []}})
    # ブックマーク欄はクッキーのアカウントのものなので、ユーザー名は要らない。
    monkeypatch.delenv("XSAVED_X_USER")
    assert cli.main(["fetch", "bookmarks"]) == 0
    monkeypatch.setenv("XSAVED_X_USER", "someone")
    assert cli.main(["fetch", "likes"]) == 0
    for call, known in zip(calls(), ({Q}, {L, R}), strict=True):
        assert call["config"]["extractor"]["skip"] == f"abort:{ABORT_AFTER}"
        expression = call["config"]["extractor"]["skip-filter"]
        for tweet_id in (L, Q, R, S):
            assert bool(eval(expression, {"__builtins__": {}}, {"tweet_id": tweet_id, "quote_id": 0})) == (tweet_id in known)
            assert not eval(expression, {"__builtins__": {}}, {"tweet_id": tweet_id, "quote_id": Q})


@pytest.mark.parametrize("source,other", [("likes", "bookmarks"), ("bookmarks", "likes")])
def test_media_saved_by_the_other_timeline_does_not_stop_the_fetch(conn, data_dir, write_meta, gallery_dl, source, other):

    new = list(range(L, L + ABORT_AFTER + 5))
    known = list(range(L + 100, L + 100 + ABORT_AFTER))
    older = L + 200
    for tweet_id in new:
        write_meta(other, tweet_id, content="shared")
    for tweet_id in known:
        write_meta(source, tweet_id, content="known")
    url = LIKES_URL if source == "likes" else BOOKMARKS_URL
    gallery_dl({url: {"returncode": 0, "tweets": [
        {"tweet_id": tweet_id, "content": "shared", "skipped": True} for tweet_id in new + known + [older]]}})
    assert cli.main(["fetch", source]) == 0
    ingest(conn, data_dir)
    assert conn.execute("SELECT count(*) FROM tweets WHERE liked AND bookmarked").fetchone() == (len(new),)
    assert not (data_dir / "meta" / source / f"{older}_0.json").exists()


def test_first_fetch_of_a_timeline_never_aborts(conn, data_dir, gallery_dl):
    calls = gallery_dl({})
    assert cli.main(["fetch", "bookmarks"]) == 0
    assert calls()[0]["config"]["extractor"]["skip-filter"] == "False"


def test_sync_follows_quotes_and_replies_of_bookmarks(conn, data_dir, gallery_dl):
    calls = gallery_dl({
        LIKES_URL: {"returncode": 0, "tweets": []},
        BOOKMARKS_URL: {"returncode": 0, "tweets": [
            {"tweet_id": L, "content": "bookmark", "reply_id": R},
            {"tweet_id": Q, "quote_id": L, "content": "quoted"}]},
        status_url(R): {"returncode": 0, "tweets": [{"tweet_id": R, "content": "parent"}]},
        status_url(Q): {"returncode": 0, "tweets": [
            {"tweet_id": Q, "content": "quoted"}, {"tweet_id": S, "quote_id": Q, "content": "deep"}]},
    })
    assert cli.main(["sync"]) == 0
    assert conn.execute("SELECT liked, bookmarked, search_text FROM tweets WHERE id = %s", (L,)).fetchone() == (
        False, True, "bookmark\nquoted\ndeep\nparent")
    assert [call["urls"] for call in calls()] == [[LIKES_URL], [BOOKMARKS_URL], [status_url(R)], [status_url(Q)]]


def test_retry_requests_unavailable_likes_and_reply_parents_again(conn, data_dir, gallery_dl, tmp_path):
    calls = gallery_dl({LIKES_URL: {"returncode": 0, "tweets": [{"tweet_id": L, "reply_id": R, "content": "返信"}]}})
    assert cli.main(["sync"]) == 0
    assert cli.main(["fetch", "likejs", str(write_likejs(tmp_path / "like.js", [S]))]) == 0
    before = len(calls())
    assert conn.execute("SELECT tweet_id, ok FROM reply_fetches").fetchall() == [(R, False)]
    assert conn.execute("SELECT tweet_id, ok FROM likejs_fetches").fetchall() == [(S, False)]

    calls = gallery_dl({
        status_url(R): {"returncode": 0, "tweets": [{"tweet_id": R, "content": "返信先"}]},
        status_url(S): {"returncode": 0, "tweets": [{"tweet_id": S, "content": "古いいいね"}]},
    })
    assert cli.main(["retry"]) == 0
    assert [call["urls"] for call in calls()[before:]] == [[status_url(S)], [status_url(R)]]
    assert conn.execute("SELECT tweet_id, ok FROM reply_fetches").fetchall() == [(R, True)]
    assert conn.execute("SELECT tweet_id, ok FROM likejs_fetches").fetchall() == [(S, True)]
    assert ids(conn, True) == {L, S}
    assert conn.execute("SELECT search_text FROM tweets WHERE id = %s", (L,)).fetchone() == ("返信\n返信先",)


def test_retry_downloads_missing_media_without_keeping_its_metadata(
    conn, data_dir, write_meta, gallery_dl, tmp_path, monkeypatch
):
    write_meta("bookmarks", L, count=1)
    ingest(conn, data_dir)
    calls = gallery_dl({status_url(L): {"returncode": 0, "tweets": [{"tweet_id": L, "count": 1, "media": "photo"}]}})
    published = tmp_path / "published.txt"
    monkeypatch.setenv("XSAVED_PUBLISH", shlex.join([
        sys.executable, "-c",
        "import os, pathlib; root = pathlib.Path(os.environ['XSAVED_DATA_DIR']);"
        f" open({str(published)!r}, 'a').write(''.join(str(p.relative_to(root)) + chr(10) for p in root.rglob('*.json')))",
    ]))
    assert cli.main(["retry"]) == 0
    assert [call["urls"] for call in calls()] == [[status_url(L)]]
    assert conn.execute("SELECT num, path FROM media WHERE tweet_id = %s", (L,)).fetchall() == [(1, f"{L}_1.jpg")]
    assert not (data_dir / "meta" / "retry-media").exists()
    assert set(published.read_text().split()) == {f"meta/bookmarks/{L}_0.json"}
    assert cli.main(["retry"]) == 0
    assert len(calls()) == 1


@pytest.mark.parametrize("change,expected", [("truncate", [(0,)]), ("remove", []), ("rename", [(5,)])])
def test_changed_media_stops_ingest_and_sync_until_accepted(
    conn, data_dir, write_meta, write_media, gallery_dl, capsys, change, expected
):
    write_meta("likes", L, count=1)
    image = write_media(L, 1, b"image")
    assert cli.main(["ingest"]) == 0
    before = conn.execute("SELECT xmin::text, * FROM media").fetchall()
    write_meta("likes", Q)
    if change == "truncate":
        image.write_bytes(b"")
    elif change == "remove":
        image.unlink()
    else:
        image.rename(image.with_suffix(".png"))
    gallery_dl({LIKES_URL: {"returncode": 0, "tweets": []}})

    for command in ("ingest", "sync"):
        assert cli.main([command]) == 1
        err = capsys.readouterr().err
        assert "rsync" in err
        assert image.name in err
        assert conn.execute("SELECT xmin::text, * FROM media").fetchall() == before
        assert ids(conn, True) == {L}
        ok, error = conn.execute("SELECT ok, error FROM runs WHERE kind = 'ingest' ORDER BY id DESC LIMIT 1").fetchone()
        assert ok is False and error.startswith("MediaChanged")

    assert cli.main(["ingest", "--accept-changed"]) == 0
    assert conn.execute("SELECT size FROM media").fetchall() == expected
    if change == "rename":
        assert conn.execute("SELECT path FROM media").fetchone() == (image.with_suffix(".png").name,)
    assert ids(conn, True) == {L, Q}


@pytest.mark.parametrize("command", ["ingest", "fetch", "sync"])
def test_publish_failure_prevents_registration(conn, data_dir, write_meta, gallery_dl, tmp_path, monkeypatch,
                                               capsys, command):

    monkeypatch.setenv("XSAVED_PUBLISH", shlex.join([sys.executable, "-c", "raise SystemExit(7)"]))
    gallery_dl({
        LIKES_URL: {"returncode": 0, "tweets": [{"tweet_id": L}]},
        status_url(Q): {"returncode": 0, "tweets": [{"tweet_id": Q}]},
    })
    write_meta("likes", L)
    args = ["fetch", "likejs", str(write_likejs(tmp_path / "like.js", [Q]))] if command == "fetch" else [command]

    assert cli.main(args) == 1
    assert "publish failed: XSAVED_PUBLISH exited with 7" in capsys.readouterr().err
    assert conn.execute("SELECT id FROM tweets").fetchall() == []
    assert conn.execute("SELECT tweet_id FROM likejs_fetches").fetchall() == []
    if command == "fetch":
        assert conn.execute(
            "SELECT ok, error FROM runs WHERE kind = 'fetch-likejs' ORDER BY id DESC LIMIT 1"
        ).fetchone() == (False, "XSAVED_PUBLISH exited with 7")


def test_sync_publishes_downloads_before_fetch_records_and_ingest(
    conn, data_dir, gallery_dl, tmp_path, monkeypatch
):

    calls = gallery_dl({
        LIKES_URL: {"returncode": 0, "tweets": [{"tweet_id": L}, {"tweet_id": Q, "quote_id": L}]},
        status_url(Q): {"returncode": 0, "tweets": [{"tweet_id": Q}]},
    })
    script = tmp_path / "publisher.py"
    script.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "import psycopg\n"
        "root = Path(os.environ['XSAVED_DATA_DIR'])\n"
        "with psycopg.connect(os.environ['XSAVED_DATABASE_URL']) as conn:\n"
        "    tweets = conn.execute('SELECT id FROM tweets ORDER BY id').fetchall()\n"
        "    fetches = conn.execute('SELECT tweet_id FROM quote_fetches').fetchall()\n"
        "with open(os.environ['FAKE_GDL_LOG'], 'a') as log:\n"
        "    log.write(json.dumps({'meta': sorted(p.name for p in root.glob('meta/*/*.json')),"
        " 'tweets': tweets, 'fetches': fetches}) + '\\n')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("XSAVED_PUBLISH", shlex.join([sys.executable, str(script)]))

    assert cli.main(["sync"]) == 0
    events = calls()
    assert [e.get("urls", "publish") for e in events] == [
        [LIKES_URL], "publish", [BOOKMARKS_URL], "publish", "publish", [status_url(Q)], "publish", "publish",
    ]
    for i in (1, 3, 4):
        assert f"{L}_0.json" in events[i]["meta"]
        assert events[i]["tweets"] == []
    assert f"{Q}_0.json" in events[6]["meta"]
    assert events[6]["fetches"] == []
    assert events[7]["fetches"] == [[Q]]

def test_fetch_replies_publish_failure_records_nothing(conn, data_dir, write_meta, gallery_dl, monkeypatch, capsys):
    write_meta("likes", L, reply_id=R)
    ingest(conn, data_dir)
    gallery_dl({status_url(R): {"returncode": 0, "tweets": [{"tweet_id": R}]}})
    monkeypatch.setenv("XSAVED_PUBLISH", shlex.join([sys.executable, "-c", "raise SystemExit(7)"]))
    assert cli.main(["fetch", "replies"]) == 1
    assert conn.execute("SELECT * FROM reply_fetches").fetchall() == []
    assert conn.execute("SELECT id FROM tweets").fetchall() == [(L,)]
    assert conn.execute("SELECT ok FROM runs WHERE kind='fetch-replies'").fetchall() == [(False,)]


def test_retry_publish_failure_keeps_fetch_records(conn, data_dir, write_meta, gallery_dl, monkeypatch, tmp_path):
    gallery_dl({status_url(Q): {"returncode": 0, "tweets": []}})
    assert cli.main(["fetch", "likejs", str(write_likejs(tmp_path / "like.js", [Q]))]) == 0
    before = conn.execute("SELECT tweet_id, ok, fetched_at FROM likejs_fetches").fetchall()
    assert before and before[0][1] is False
    gallery_dl({status_url(Q): {"returncode": 0, "tweets": [{"tweet_id": Q}]}})
    monkeypatch.setenv("XSAVED_PUBLISH", shlex.join([sys.executable, "-c", "raise SystemExit(7)"]))
    assert cli.main(["retry"]) == 1
    assert conn.execute("SELECT tweet_id, ok, fetched_at FROM likejs_fetches").fetchall() == before
    assert conn.execute("SELECT id FROM tweets").fetchall() == []


def test_retry_stops_on_changed_media(conn, data_dir, write_meta, write_media, gallery_dl, capsys):
    write_meta("likes", L, count=1)
    image = write_media(L, 1, b"image")
    ingest(conn, data_dir)
    image.write_bytes(b"")
    gallery_dl({})
    assert cli.main(["retry"]) == 1
    assert "rsync" in capsys.readouterr().err
    assert conn.execute("SELECT size FROM media").fetchall() == [(5,)]


def test_empty_new_media_stops_ingest_until_accepted(conn, data_dir, write_meta, write_media, capsys):
    write_meta("likes", L, count=1)
    write_media(L, 1, b"")
    assert cli.main(["ingest"]) == 1
    assert f"{L}_1.jpg: 0 bytes, not registered yet" in capsys.readouterr().err
    assert conn.execute("SELECT count(*) FROM tweets").fetchone() == (0,)
    assert cli.main(["ingest", "--accept-changed"]) == 0
    assert conn.execute("SELECT size FROM media").fetchall() == [(0,)]


def test_media_restored_next_to_a_renamed_copy_passes_the_check(conn, data_dir, write_meta, write_media):
    write_meta("likes", L, count=1)
    image = write_media(L, 1, b"image")
    assert cli.main(["ingest"]) == 0
    before = conn.execute("SELECT xmin::text, * FROM media").fetchall()
    image.rename(image.with_suffix(".png"))
    assert cli.main(["ingest"]) == 1
    image.write_bytes(b"image")
    assert cli.main(["ingest"]) == 0
    assert conn.execute("SELECT xmin::text, * FROM media").fetchall() == before
