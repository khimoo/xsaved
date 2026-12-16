from xsaved.delete import delete
from xsaved.embed import embed_images
from xsaved.frames import read_frame_near, run_frames, slot_count
from xsaved.ingest import ingest
from xsaved.search import search, similar
from xsaved.status import status_lines
from xsaved.tagger import fetch_tag_names

PHOTO, OLD, NEW = (1_900_000_000_000_000_400 + i for i in range(3))
DURATIONS = {b"old": 20.0, b"new": 9.0, b"broken": 0.0}


def axis(index, size=2048):
    vector = [0.0] * size
    vector[index] = 1.0
    return vector


class FakeVideo:
    def __init__(self, path, unreadable=()):
        self.name = path.read_bytes().decode()
        self.duration = DURATIONS[path.read_bytes()]
        self.unreadable = unreadable

    def frame(self, seconds):
        if (self.name, seconds) in self.unreadable:
            return None
        return (self.name, seconds)


def setup(conn, data_dir, write_meta, write_media):
    # OLD と NEW は動画を、PHOTO は画像を一つずつ持つ。tweet_id が大きいほど新しい。
    write_meta("likes", OLD, content="", count=1)
    write_meta("likes", NEW, content="", count=1)
    write_meta("likes", PHOTO, content="", count=1)
    write_media(OLD, 1, b"old", extension="mp4")
    write_media(NEW, 1, b"new", extension="mp4")
    write_media(PHOTO, 1, b"photo")
    ingest(conn, data_dir)
    return dict(conn.execute("SELECT tweet_id, sha256 FROM media").fetchall())


def run(conn, data_dir, encode=lambda frames: [axis(0) for _ in frames], predict=lambda frame: [], **kwargs):
    loaded = []

    def load_encoder():
        loaded.append("qwen")
        return encode

    def load_predictor():
        loaded.append("pixai")
        return predict

    result = run_frames(conn, data_dir, FakeVideo, load_encoder, load_predictor,
                        model_label="qwen", tagger_label="pixai", release=lambda: loaded.append("release"), **kwargs)
    return (result.embedded, result.tagged, sorted(result.unreadable)), loaded


def test_slot_count_takes_one_frame_a_second_between_4_and_64_frames():
    assert [slot_count(d) for d in (0.0, 0.8, 4.0, 19.1, 64.9, 140.0)] == [0, 4, 4, 19, 64, 64]


def test_a_frame_that_cannot_be_sought_is_read_a_little_earlier():
    tried = []

    def read(index):
        tried.append(index)
        return f"frame {index}" if index < 90 else None

    assert read_frame_near(read, 100, step=5, limit=30) == "frame 85"
    assert tried == [100, 95, 90, 85]


def test_reading_a_frame_stops_at_the_limit_and_the_first_frame():
    tried = []

    def read(index):
        tried.append(index)

    assert read_frame_near(read, 100, step=5, limit=20) is None
    assert tried == [100, 95, 90, 85, 80]
    tried.clear()
    assert read_frame_near(read, 7, step=5, limit=20) is None
    assert tried == [7, 2]


def test_frames_are_computed_coarse_step_first_and_newest_video_first(conn, data_dir, write_meta, write_media):
    setup(conn, data_dir, write_meta, write_media)
    seen = []

    def encode(frames):
        seen.extend(frames)
        return [axis(0) for _ in frames]

    (embedded, tagged, unreadable), loaded = run(conn, data_dir, encode=encode, steps=(8, 4))
    # NEW は 9 秒で 9 個、OLD は 20 秒で 20 個の位置。8 個おきの位置をすべて終えてから 4 個おきに進む。
    assert [(name, round(seconds, 1)) for name, seconds in seen] == [
        ("new", 0.5), ("new", 8.5), ("old", 0.5), ("old", 8.5), ("old", 16.5),
        ("new", 4.5), ("old", 4.5), ("old", 12.5)]
    assert (embedded, tagged, unreadable) == (8, 8, [])
    assert loaded == ["qwen", "release", "pixai", "release"] * 2
    # 次の実行は、細かい段階の残りだけを計算し、終わった段階ではモデルを読み込まない。
    seen.clear()
    (embedded, tagged, _), loaded = run(conn, data_dir, encode=encode, steps=(8, 4, 2))
    assert (embedded, tagged) == (7, 7)
    assert [round(seconds, 1) for _, seconds in seen] == [2.5, 6.5, 2.5, 6.5, 10.5, 14.5, 18.5]
    assert loaded == ["qwen", "release", "pixai", "release"]


def test_only_unreadable_frames_left_loads_no_model(conn, data_dir, write_meta, write_media, monkeypatch):
    setup(conn, data_dir, write_meta, write_media)
    run(conn, data_dir, steps=(8,))
    monkeypatch.setattr(FakeVideo, "frame", lambda self, seconds: None)
    (embedded, tagged, unreadable), loaded = run(conn, data_dir, steps=(8, 4))
    assert (embedded, tagged) == (0, 0)
    assert len(unreadable) == 3
    assert loaded == []


def test_unreadable_frames_are_reported_and_retried(conn, data_dir, write_meta, write_media):
    setup(conn, data_dir, write_meta, write_media)

    def opener(path):
        return FakeVideo(path, unreadable={("old", 8.5)})

    result = run_frames(conn, data_dir, opener, lambda: lambda frames: [axis(0) for _ in frames],
                        lambda: lambda frame: [], model_label="qwen", tagger_label="pixai", steps=(8,))
    sha = conn.execute("SELECT sha256 FROM videos WHERE duration = 20").fetchone()[0]
    assert (result.embedded, result.tagged) == (4, 4)
    assert result.unreadable == {(sha, 8)}
    (embedded, tagged, unreadable), _ = run(conn, data_dir, steps=(8,))
    assert (embedded, tagged, unreadable) == (1, 1, [])


def test_videos_that_cannot_be_read_get_no_frames(conn, data_dir, write_meta, write_media):
    write_meta("likes", OLD, content="", count=1)
    write_media(OLD, 1, b"broken", extension="mp4")
    ingest(conn, data_dir)
    (embedded, tagged, _), loaded = run(conn, data_dir)
    assert (embedded, tagged, loaded) == (0, 0, [])
    assert conn.execute("SELECT duration, slots FROM videos").fetchone() == (0.0, 0)


def test_image_search_ranks_a_video_by_its_nearest_frame(conn, data_dir, write_meta, write_media):
    setup(conn, data_dir, write_meta, write_media)
    embed_images(conn, data_dir, "qwen", lambda: lambda paths: [axis(2) for _ in paths])
    # NEW の 4.5 秒のフレームだけが検索語の向き（軸 1）を向く。OLD のフレームは軸 3 を向く。
    run(conn, data_dir, encode=lambda frames: [axis(1) if f == ("new", 4.5) else axis(3) for f in frames],
        steps=(8, 4))
    found = search(conn, "猫", "qwen3vl-image", None, lambda text: [0.0, 1.0, 0.5] + [0.0] * 2045)
    assert found == [NEW, PHOTO, OLD]


def test_similar_uses_the_coarsest_frames_of_a_source_video(conn, data_dir, write_meta, write_media):
    setup(conn, data_dir, write_meta, write_media)
    embed_images(conn, data_dir, "qwen", lambda: lambda paths: [axis(5) for _ in paths])

    def encode(frames):
        # NEW の 4.5 秒（4 個おきの段階）のフレームだけが画像と同じ向きを向き、NEW の残りは軸 6 を向く。
        # OLD のフレームは、軸 6 に近い向きを向く。
        return [axis(5) if f == ("new", 4.5) else axis(6) if f[0] == "new" else [0.0] * 6 + [0.8, 0.6] + [0.0] * 2040
                for f in frames]

    run(conn, data_dir, encode=encode, steps=(8, 4))
    # NEW の 4.5 秒のフレームも元にすると、PHOTO も 1 位になり、ID の小さい PHOTO が先に来る。
    assert similar(conn, NEW, "qwen3vl-image") == [OLD, PHOTO]
    # 探される側の動画は、すべてのフレームで比べる。
    assert similar(conn, PHOTO, "qwen3vl-image") == [NEW, OLD]


def test_tag_search_ranks_videos_by_the_share_of_frames_with_the_tag(conn, data_dir, write_meta, write_media):
    setup(conn, data_dir, write_meta, write_media)

    def predict(frame):
        name, seconds = frame
        if name == "new":
            return [("copyright", "touhou", 0.9)]
        # OLD の 3 枚のうち 1 枚にだけ、誤ったタグが付く。
        return [("copyright", "touhou", 1.0)] if seconds == 0.5 else []

    run(conn, data_dir, predict=predict, steps=(8,))
    conn.execute("INSERT INTO tag_names (tag, names) VALUES ('touhou', '{東方}')")
    assert search(conn, "東方", "tags", None, None) == [NEW, OLD]


def test_tag_names_are_fetched_for_tags_found_only_in_frames(conn, data_dir, write_meta, write_media):
    setup(conn, data_dir, write_meta, write_media)
    run(conn, data_dir, predict=lambda frame: [("character", "hakurei_reimu", 0.9)], steps=(8,))
    assert fetch_tag_names(conn, lambda tag: ["博麗霊夢"]) == (1, 0)


def test_deleting_a_tweet_removes_its_video_frames(conn, data_dir, write_meta, write_media):
    setup(conn, data_dir, write_meta, write_media)
    run(conn, data_dir, predict=lambda frame: [("copyright", "touhou", 0.9)], steps=(8,))
    delete(conn, data_dir, OLD)
    assert conn.execute("SELECT count(*) FROM videos").fetchone()[0] == 1
    assert conn.execute("SELECT count(DISTINCT sha256) FROM frame_qwen").fetchone()[0] == 1
    assert conn.execute("SELECT count(DISTINCT sha256) FROM frame_tags").fetchone()[0] == 1


def test_status_counts_frames_left_to_compute(conn, data_dir, write_meta, write_media):
    setup(conn, data_dir, write_meta, write_media)
    assert "videos_without_duration: 2" in status_lines(conn)
    run(conn, data_dir, steps=(8,))
    lines = status_lines(conn)
    # 9 + 20 = 29 個の位置のうち、8 個おきの 2 + 3 = 5 個を計算した。
    assert {"videos_without_duration: 0", "frames_without_qwen: 24", "frames_without_tags: 24"} <= set(lines)
