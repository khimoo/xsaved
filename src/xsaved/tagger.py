"""PixAI Tagger で、画像に作品とキャラクターのタグを付ける。"""
import http.client
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

import psycopg

from . import db

TAGGER = ("pixai-labs/pixai-tagger-v1.0", "9fe10addf9326e292da8a85a98ea74cd91b41771")
CATEGORIES = ("copyright", "character")
DANBOORU_WIKI = "https://danbooru.donmai.us/wiki_pages/{}.json"
# Danbooru の API に、一つずつ間を空けて問い合わせる。
DANBOORU_INTERVAL = 1.0

Predictor = Callable[[Path], list[tuple[str, str, float]]]


def label() -> str:
    return f"{TAGGER[0]}@{TAGGER[1]}"


def pixai_predictor() -> Predictor:
    """画像ごとに (カテゴリ, タグ, 確率) のリストを返す関数を返す。確率はカテゴリごとの推奨しきい値で切る。"""
    import PIL.Image as Image
    import torch
    import torchvision.transforms.functional as vF
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(TAGGER[0], revision=TAGGER[1], allow_patterns=["*.json", "*.py", "model.safetensors"])
    # モデルの定義はリポジトリの tagger_pipeline.py にしかない。revision を固定したものを読み込む。
    sys.path.insert(0, snapshot)
    import tagger_pipeline

    model = tagger_pipeline.ViTDetCls.from_pretrained(snapshot, dtype=torch.float16).to("cuda").eval()
    config = model.config
    spans, start = {}, 0
    for category, count in config.tags_split:
        spans[category] = (start, start + count)
        start += count

    def predict(path: Path) -> list[tuple[str, str, float]]:
        image = Image.open(path)
        if image.mode != "RGB":
            # 透過部分は、配布元の前処理と同じく白で埋める。
            image = image.convert("RGBA")
            canvas = Image.new("RGBA", image.size, (255, 255, 255))
            canvas.alpha_composite(image)
            image = canvas.convert("RGB")
        x = tagger_pipeline.rescale_pad(vF.to_tensor(image), config.img_size)
        x = vF.normalize(x, [0.5] * 3, [0.5] * 3).unsqueeze(0).to("cuda", torch.float16)
        with torch.no_grad():
            probs = model(x).float().sigmoid()[0].cpu()
        tags = []
        for category in CATEGORIES:
            first, last = spans[category]
            threshold = config.category_best_threshold[category]
            for index in (probs[first:last] > threshold).nonzero().flatten().tolist():
                tags.append((category, config.tags[first + index], float(probs[first + index])))
        return tags

    return predict


def run_tagging(conn: psycopg.Connection, data_dir: Path, predict: Predictor,
                model: str | None = None, limit: int | None = None) -> int:
    model = model or label()
    run_id = db.start_run(conn, "tag")
    done = 0
    try:
        images = conn.execute(
            "SELECT i.sha256, min(m.path) FROM images i JOIN media m USING (sha256)"
            " WHERE NOT EXISTS (SELECT 1 FROM image_taggings g WHERE g.sha256 = i.sha256 AND g.model = %s)"
            " GROUP BY i.sha256 ORDER BY i.sha256 LIMIT %s",
            (model, limit),
        ).fetchall()
        # 一枚ずつ記録するので、途中で止めても次の実行は残りから始まる。
        for sha256, path in images:
            tags = predict(data_dir / "media" / path)
            with conn.transaction():
                conn.execute("DELETE FROM image_tags WHERE sha256 = %s", (sha256,))
                with conn.cursor() as cursor:
                    cursor.executemany(
                        "INSERT INTO image_tags (sha256, tag, category, prob) VALUES (%s, %s, %s, %s)",
                        [(sha256, tag, category, prob) for category, tag, prob in tags],
                    )
                conn.execute(
                    "INSERT INTO image_taggings (sha256, model) VALUES (%s, %s)"
                    " ON CONFLICT (sha256) DO UPDATE SET model = EXCLUDED.model, tagged_at = now()",
                    (sha256, model),
                )
            done += 1
    except BaseException as e:
        db.finish_run(conn, run_id, error=f"{type(e).__name__}: {e}")
        raise
    db.finish_run(conn, run_id)
    return done


def danbooru_names(tag: str) -> list[str] | None:
    """Danbooru の wiki に登録されたタグの別名を返す。wiki がなければ空、問い合わせに失敗したら None を返す。"""
    request = urllib.request.Request(DANBOORU_WIKI.format(urllib.parse.quote(tag, safe="")),
                                     headers={"User-Agent": "xsaved"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return list(json.load(response).get("other_names") or [])
    except urllib.error.HTTPError as e:
        return [] if e.code == 404 else None
    except (OSError, http.client.HTTPException, ValueError):
        return None


def fetch_tag_names(conn: psycopg.Connection, lookup: Callable[[str], list[str] | None] = danbooru_names,
                    interval: float = DANBOORU_INTERVAL) -> tuple[int, int]:
    """別名をまだ持たないタグについて、別名を取得して保存する。保存した件数と、取得に失敗した件数を返す。"""
    tags = [tag for (tag,) in conn.execute(
        "SELECT DISTINCT tag FROM image_tags t WHERE NOT EXISTS (SELECT 1 FROM tag_names n WHERE n.tag = t.tag)"
        " ORDER BY tag")]
    saved = failed = 0
    for i, tag in enumerate(tags):
        if i:
            time.sleep(interval)
        names = lookup(tag)
        if names is None:
            # 回線や Danbooru の障害は、次の実行で問い合わせ直す。
            failed += 1
            continue
        conn.execute("INSERT INTO tag_names (tag, names) VALUES (%s, %s) ON CONFLICT (tag) DO NOTHING", (tag, names))
        saved += 1
    return saved, failed
