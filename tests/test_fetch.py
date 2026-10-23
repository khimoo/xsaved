import json
import sys
from pathlib import Path

import pytest

from xlikes import cli
from xlikes.fetch import ABORT_AFTER, STOPPED_AFTER

L, Q, R, S = (1_900_000_000_000_000_040 + i for i in range(4))
LIKES_URL = "https://x.com/someone/likes"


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
    monkeypatch.setenv("XLIKES_GALLERY_DL", str(wrapper))
    monkeypatch.setenv("XLIKES_X_USER", "someone")
    monkeypatch.setenv("FAKE_GDL_LOG", str(log))
    monkeypatch.setenv("FAKE_GDL_SCENARIO", str(scenario))

    def configure(entries):
        scenario.write_text(json.dumps(entries), encoding="utf-8")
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
    assert [call["urls"] for call in calls()] == [[LIKES_URL], [status_url(Q)], [LIKES_URL]]


def test_unavailable_quote_is_not_retried(conn, data_dir, gallery_dl):
    calls = gallery_dl({LIKES_URL: {"returncode": 0, "tweets": [
        {"tweet_id": L, "content": "いいね"}, {"tweet_id": Q, "quote_id": L, "content": "消えた引用元"}]}})

    assert cli.main(["sync"]) == 0
    assert cli.main(["sync"]) == 0

    assert conn.execute("SELECT tweet_id, ok FROM quote_fetches").fetchall() == [(Q, False)]
    assert [call["urls"] for call in calls()] == [[LIKES_URL], [status_url(Q)], [LIKES_URL]]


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
    assert urls[:3] == [[LIKES_URL], [status_url(R)], [status_url(S)]]
    assert urls.count([status_url(R)]) == 1 and urls.count([status_url(S)]) == 1


def test_unavailable_reply_parent_is_not_retried(conn, data_dir, gallery_dl):
    calls = gallery_dl({LIKES_URL: {"returncode": 0, "tweets": [{"tweet_id": L, "reply_id": R, "content": "返信"}]}})

    assert cli.main(["sync"]) == 0
    assert cli.main(["sync"]) == 0

    assert conn.execute("SELECT tweet_id, ok FROM reply_fetches").fetchall() == [(R, False)]
    assert [call["urls"] for call in calls()] == [[LIKES_URL], [status_url(R)], [LIKES_URL]]
