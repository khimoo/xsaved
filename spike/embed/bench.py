"""RX 6600 で二つの埋め込みモデルが動くか、処理時間と VRAM を測る使い捨ての試験。

使い方: bench.py <gallery-dl -j の出力> <画像のディレクトリ>
"""
import glob
import json
import sys
import time

import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

dump_path, image_dir = sys.argv[1], sys.argv[2]
texts = [m[1]["content"] for m in json.load(open(dump_path)) if m[0] == 2 and m[1].get("content")]
images = sorted(glob.glob(f"{image_dir}/*.jpg"))
print(f"torch {torch.__version__}, device {torch.cuda.get_device_name(0)}, texts {len(texts)}, images {len(images)}")


def measure(name, fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        out = torch.as_tensor(fn())
    except Exception as e:
        print(f"{name}: FAILED {type(e).__name__}: {str(e)[:300]}")
        return None
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(f"{name}: {elapsed:.2f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
          f"shape {tuple(out.shape)}, finite {bool(torch.isfinite(out).all())}")
    return out


ruri = SentenceTransformer("cl-nagoya/ruri-v3-310m", device="cuda")
docs = ["検索文書: " + t for t in texts]
measure("ruri warmup", lambda: ruri.encode(docs[:8]))
measure(f"ruri {len(docs)} docs", lambda: ruri.encode(docs, batch_size=32))
# モデルカードの例文で、関係のある文書が一番近くなるかを見る。
probe = ["検索文書: 瑠璃色（るりいろ）は、紫みを帯びた濃い青。名は、半貴石の瑠璃（ラピスラズリ）による。"] + docs[:50]
sims = ruri.similarity(ruri.encode(["検索クエリ: 瑠璃色はどんな色？"]), ruri.encode(probe))[0]
print(f"ruri sanity: related {sims[0]:.3f}, best unrelated {sims[1:].max():.3f}")
del ruri
torch.cuda.empty_cache()

qwen = SentenceTransformer("Qwen/Qwen3-VL-Embedding-2B", device="cuda", model_kwargs={"dtype": torch.bfloat16})
print(f"qwen max_seq_length {qwen.max_seq_length}")
measure("qwen warmup", lambda: qwen.encode(texts[:4]))
measure("qwen 32 texts", lambda: qwen.encode(texts[:32], batch_size=8))
for chars in (1000, 2000, 4000):
    measure(f"qwen long text ({chars} chars)", lambda: qwen.encode(["あいうえおかきくけこ" * (chars // 10)]))
torch.cuda.empty_cache()


def shrink(path, side):
    image = Image.open(path).convert("RGB")
    image.thumbnail((side, side))
    return image


# 原寸の画像は視覚トークンが多すぎて VRAM に収まらなかったので、長辺を縮めて測る。
for side in (512, 768, 1024):
    measure(f"qwen 8 text+image (max side {side})", lambda: qwen.encode(
        [{"text": t, "image": shrink(p, side)} for t, p in zip(texts, images[:8])], batch_size=1))
    measure(f"qwen text+4 images (max side {side})", lambda: qwen.encode(
        [{"text": texts[0], "image": [shrink(p, side) for p in images[:4]]}]))
    torch.cuda.empty_cache()
# モデルカードの例。1 行目のクエリが犬と浜辺の文書に、2 行目より近くなるはず。
queries = ["A woman playing with her dog on a beach at sunset.",
           "City skyline view from a high-rise building at night."]
documents = ["A woman shares a joyful moment with her golden retriever on a sun-drenched beach at sunset.",
             {"text": "A woman with her dog on a beach.", "image": shrink(images[0], 768)}]
print("qwen sanity (row 0 should be higher than row 1):")
print(qwen.similarity(qwen.encode(queries), qwen.encode(documents)))
