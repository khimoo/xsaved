import http.client
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request

from xsaved.ingest import ingest
from xsaved.search import search
from xsaved.tagger import DANBOORU, Danbooru, fetch_tag_names, run_tagging

L, M, Q = 1_900_000_000_000_000_300, 1_900_000_000_000_000_301, 1_900_000_000_000_000_302


def setup(conn, data_dir, write_meta, write_media):
    # M は Q を引用している。L と Q はそれぞれ画像を持つ。
    write_meta("likes", L, content="", count=1)
    write_meta("likes", M, content="引用")
    write_meta("likes", Q, quote_id=M, content="", count=1)
    write_media(L, 1, b"hoshino")
    write_media(Q, 1, b"miku")
    ingest(conn, data_dir)
    return {payload: sha for sha, payload in conn.execute(
        "SELECT sha256, CASE tweet_id WHEN %s THEN 'hoshino' ELSE 'miku' END FROM media", (L,))}


def tag(conn, sha256, tag_name, category, prob, names):
    conn.execute("INSERT INTO image_tags (sha256, tag, category, prob) VALUES (%s, %s, %s, %s)",
                 (sha256, tag_name, category, prob))
    conn.execute("INSERT INTO tag_names (tag, names) VALUES (%s, %s) ON CONFLICT DO NOTHING", (tag_name, names))


def test_tag_search_matches_every_word_against_tags_and_their_names(conn, data_dir, write_meta, write_media):
    sha = setup(conn, data_dir, write_meta, write_media)
    tag(conn, sha["hoshino"], "blue_archive", "copyright", 1.0, ["ブルーアーカイブ", "ブルアカ"])
    tag(conn, sha["hoshino"], "hoshino_(blue_archive)", "character", 0.9, ["小鳥遊ホシノ"])
    tag(conn, sha["miku"], "vocaloid", "copyright", 0.9, ["ボーカロイド"])
    tag(conn, sha["miku"], "hatsune_miku", "character", 0.8, ["初音ミク"])

    def find(query):
        return search(conn, query, "tags", None, None)

    assert find("ブルアカ") == [L]
    assert find("ブルアカ ホシノ") == [L]
    assert find("ブルアカ ミク") == []
    # 引用元の画像に当たったときは、引用している保存ツイートを返す。
    assert find("HATSUNE") == [M]
    # % はそのままの文字として扱い、すべてのタグには当たらない。
    assert find("%") == []


def test_tagging_records_each_image_once_per_model(conn, data_dir, write_meta, write_media):
    sha = setup(conn, data_dir, write_meta, write_media)
    seen = []

    def predict(path):
        seen.append(path.name)
        return [("character", "hatsune_miku", 0.8)] if path.name.startswith(str(Q)) else []

    assert run_tagging(conn, data_dir, lambda: predict, model="m1") == 2
    assert run_tagging(conn, data_dir, lambda: predict, model="m1") == 0
    assert conn.execute("SELECT sha256, tag FROM image_tags").fetchall() == [(sha["miku"], "hatsune_miku")]
    # モデルを変えると、すべての画像にかけ直す。
    assert run_tagging(conn, data_dir, lambda: predict, model="m2") == 2
    assert len(seen) == 4


def test_names_are_fetched_once_and_failures_are_retried(conn, data_dir, write_meta, write_media):
    sha = setup(conn, data_dir, write_meta, write_media)
    conn.execute("INSERT INTO image_tags (sha256, tag, category, prob) VALUES"
                 " (%s, 'blue_archive', 'copyright', 1), (%s, 'no_wiki', 'character', 1)", (sha["hoshino"], sha["miku"]))
    asked = []

    def lookup(tag_name):
        asked.append(tag_name)
        return None if len(asked) == 1 else (["ブルアカ"] if tag_name == "blue_archive" else [])

    assert fetch_tag_names(conn, lookup) == (1, 1)
    assert fetch_tag_names(conn, lookup) == (1, 0)
    assert dict(conn.execute("SELECT tag, names FROM tag_names").fetchall()) == {
        "blue_archive": ["ブルアカ"], "no_wiki": []}
    assert fetch_tag_names(conn, lookup) == (0, 0)


def alias_url(tag_name):
    return f"{DANBOORU}/tag_aliases.json?" + urllib.parse.urlencode(
        {"search[antecedent_name]": tag_name, "search[status]": "active"})


def fake_danbooru(monkeypatch, responses):
    """URL ごとの JSON を返す。responses にない URL は 404 にする。"""
    requested = []

    def urlopen(request, timeout):
        requested.append((request.full_url, time.monotonic()))
        if request.full_url not in responses:
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)
        return io.BytesIO(json.dumps(responses[request.full_url]).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return requested


def test_renamed_tag_takes_names_from_the_wiki_of_its_new_name(monkeypatch):
    fake_danbooru(monkeypatch, {
        alias_url("ace_of_diamond"): [{"consequent_name": "daiya_no_ace"}],
        f"{DANBOORU}/wiki_pages/daiya_no_ace.json": {"other_names": ["ダイヤのA"]},
    })
    assert Danbooru(interval=0).names("ace_of_diamond") == ["ダイヤのA"]


def test_tag_without_wiki_or_alias_has_empty_names(monkeypatch):
    fake_danbooru(monkeypatch, {alias_url("no_wiki"): []})
    assert Danbooru(interval=0).names("no_wiki") == []


def test_requests_to_danbooru_are_spaced_by_the_interval(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    requested = fake_danbooru(monkeypatch, {
        alias_url("ace_of_diamond"): [{"consequent_name": "daiya_no_ace"}],
        f"{DANBOORU}/wiki_pages/daiya_no_ace.json": {"other_names": []},
    })
    Danbooru(interval=1).names("ace_of_diamond")
    assert [at for _, at in requested] == [100.0, 101.0, 102.0]


def test_dropped_danbooru_connection_counts_as_failed_lookup(monkeypatch):
    def urlopen(request, timeout):
        raise http.client.RemoteDisconnected("Remote end closed connection without response")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert Danbooru(interval=0).names("blue_archive") is None


def test_tagging_loads_predictor_once_for_pending_image(conn, data_dir, write_meta, write_media):
    write_meta("likes", L, count=1)
    write_media(L, 1, b"image")
    ingest(conn, data_dir)
    loads = []

    def load():
        loads.append(True)
        return lambda path: [("character", "cat", 0.9)]

    assert run_tagging(conn, data_dir, load) == 1
    assert run_tagging(conn, data_dir, load) == 0
    assert loads == [True]
