"""GPU の VRAM に収まらない入力を、CPU の Qwen3-VL-Embedding で処理したときの時間を測る使い捨ての試験。

使い方: cpu_bench.py <画像のディレクトリ>
"""
import glob
import resource
import sys
import time

import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

images = sorted(glob.glob(f"{sys.argv[1]}/*.jpg"))
largest = max(images, key=lambda p: Image.open(p).size[0] * Image.open(p).size[1])
print(f"torch threads {torch.get_num_threads()}, largest image {Image.open(largest).size}")


def measure(name, fn):
    start = time.perf_counter()
    out = torch.as_tensor(fn())
    print(f"{name}: {time.perf_counter() - start:.1f}s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB, "
          f"finite {bool(torch.isfinite(out).all())}")


def shrink(path, side):
    image = Image.open(path).convert("RGB")
    image.thumbnail((side, side))
    return image


# Zen 1 には bf16 の命令がないので fp32 で動かす。
qwen = SentenceTransformer("Qwen/Qwen3-VL-Embedding-2B", device="cpu", model_kwargs={"dtype": torch.float32})
measure("cpu warmup text", lambda: qwen.encode(["こんにちは"]))
measure("cpu text 6000 chars", lambda: qwen.encode(["あいうえおかきくけこ" * 600]))
measure("cpu image max side 768", lambda: qwen.encode([{"text": "画像", "image": shrink(largest, 768)}]))
# 前処理が 1,310,720 画素まで縮めるので、これがモデルの扱える最大の大きさになる。
measure("cpu image at processor max", lambda: qwen.encode([{"text": "画像", "image": Image.open(largest).convert("RGB")}]))
