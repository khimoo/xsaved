"""Qwen3-VL-Embedding を fp16 と bf16 で動かし、速度と結果の差を比べる使い捨ての試験。

RDNA2 には bf16 の行列演算命令がないので、fp16 の方が速い可能性がある。
使い方: dtype_bench.py <画像のディレクトリ>
"""
import glob
import sys
import time

import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

images = sorted(glob.glob(f"{sys.argv[1]}/*.jpg"))[:8]


def shrink(path, side):
    image = Image.open(path).convert("RGB")
    image.thumbnail((side, side))
    return image


inputs = [{"text": "画像", "image": shrink(p, 768)} for p in images]
results = {}
for dtype in (torch.float16, torch.bfloat16):
    model = SentenceTransformer("Qwen/Qwen3-VL-Embedding-2B", device="cuda", model_kwargs={"dtype": dtype})
    model.encode(inputs[:1])
    torch.cuda.synchronize()
    start = time.perf_counter()
    results[dtype] = torch.as_tensor(model.encode(inputs, batch_size=1)).float()
    torch.cuda.synchronize()
    print(f"{dtype}: {(time.perf_counter() - start) / len(inputs):.2f}s per image, "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, finite {bool(torch.isfinite(results[dtype]).all())}")
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
cos = torch.nn.functional.cosine_similarity(results[torch.float16], results[torch.bfloat16])
print(f"fp16 vs bf16 cosine: min {cos.min():.4f}, mean {cos.mean():.4f}")
