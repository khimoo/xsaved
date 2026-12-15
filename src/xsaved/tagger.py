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
from typing import Any

import psycopg

from . import db
from .embed import inference_device

TAGGER = ("pixai-labs/pixai-tagger-v1.0", "9fe10addf9326e292da8a85a98ea74cd91b41771")
CATEGORIES = ("copyright", "character")
DANBOORU = "https://danbooru.donmai.us"
# Danbooru の API の説明（help:api）は、長く続ける読み取りを毎秒 1 回程度に抑えるよう求めている。
DANBOORU_INTERVAL = 1.0

Predictor = Callable[[Any], list[tuple[str, str, float]]]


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

    device = inference_device()
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = tagger_pipeline.ViTDetCls.from_pretrained(snapshot, dtype=dtype).to(device).eval()
    config = model.config
    spans, start = {}, 0
    for category, count in config.tags_split:
        spans[category] = (start, start + count)
        start += count

    def predict(source) -> list[tuple[str, str, float]]:
        # source は画像のファイルか、動画から取り出したフレーム（PIL の画像）。
        image = source if isinstance(source, Image.Image) else Image.open(source)
        if image.mode != "RGB":
            # 透過部分は、配布元の前処理と同じく白で埋める。
            image = image.convert("RGBA")
            canvas = Image.new("RGBA", image.size, (255, 255, 255))
            canvas.alpha_composite(image)
            image = canvas.convert("RGB")
        x = tagger_pipeline.rescale_pad(vF.to_tensor(image), config.img_size)
        x = vF.normalize(x, [0.5] * 3, [0.5] * 3).unsqueeze(0).to(device, dtype)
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


def run_tagging(conn: psycopg.Connection, data_dir: Path, load_predictor: Callable[[], Predictor],
                model: str | None = None, limit: int | None = None, *,
                prepare: Callable = lambda path: path) -> int:
    if limit == 0:
        return 0
    model = model or label()
    run_id = db.start_run(conn, "tag")
    done = 0
    try:
        images = conn.execute(
            "SELECT i.sha256, min(m.path) FROM images i JOIN media m USING (sha256)"
            " WHERE NOT EXISTS (SELECT 1 FROM image_taggings g WHERE g.sha256 = i.sha256 AND g.model = %s)"
            " GROUP BY i.sha256 ORDER BY i.sha256",
            (model,),
        )
        predict = None
        # 一枚ずつ記録するので、途中で止めても次の実行は残りから始まる。
        for sha256, path in images:
            image = prepare(data_dir / "media" / path)
            if image is None:
                continue
            if predict is None:
                predict = load_predictor()
            tags = predict(image)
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
            if done == limit:
                break
    except BaseException as e:
        db.finish_run(conn, run_id, error=f"{type(e).__name__}: {e}")
        raise
    db.finish_run(conn, run_id)
    return done


class Danbooru:
    """Danbooru の API を、問い合わせの間を interval 秒以上空けて呼ぶ。"""

    def __init__(self, interval: float = DANBOORU_INTERVAL):
        self.interval = interval
        self.last = None

    def get(self, path: str, **params: str):
        """path の JSON を返す。404 なら None を返し、ほかの失敗は例外にする。"""
        if self.last is not None:
            time.sleep(max(0.0, self.last + self.interval - time.monotonic()))
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        request = urllib.request.Request(f"{DANBOORU}/{path}.json{query}", headers={"User-Agent": "xsaved"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        finally:
            self.last = time.monotonic()

    def wiki(self, tag: str):
        return self.get(f"wiki_pages/{urllib.parse.quote(tag, safe='')}")

    def names(self, tag: str) -> list[str] | None:
        """タグの wiki に登録された別名を返す。別名がなければ空、問い合わせに失敗したら None を返す。"""
        try:
            page = self.wiki(tag)
            if page is None:
                # PixAI Tagger の語彙には、Danbooru で改名される前のタグ名がある。古い名前には wiki がないので、
                # 改名先の wiki を読む。
                aliases = self.get("tag_aliases", **{"search[antecedent_name]": tag, "search[status]": "active"})
                if aliases:
                    page = self.wiki(aliases[0]["consequent_name"])
        except (OSError, http.client.HTTPException, ValueError, KeyError):
            return None
        return list((page or {}).get("other_names") or [])


def fetch_tag_names(conn: psycopg.Connection, lookup: Callable[[str], list[str] | None] | None = None
                    ) -> tuple[int, int]:
    """別名をまだ持たないタグについて、別名を取得して保存する。保存した件数と、取得に失敗した件数を返す。"""
    lookup = lookup or Danbooru().names
    tags = [tag for (tag,) in conn.execute(
        "SELECT tag FROM (SELECT tag FROM image_tags UNION SELECT tag FROM frame_tags) t"
        " WHERE NOT EXISTS (SELECT 1 FROM tag_names n WHERE n.tag = t.tag) ORDER BY tag")]
    saved = failed = 0
    for tag in tags:
        names = lookup(tag)
        if names is None:
            # 回線や Danbooru の障害は、次の実行で問い合わせ直す。
            failed += 1
            continue
        conn.execute("INSERT INTO tag_names (tag, names) VALUES (%s, %s) ON CONFLICT (tag) DO NOTHING", (tag, names))
        saved += 1
    return saved, failed
