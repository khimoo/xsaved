"""OCR の候補を、取得済みの画像で速度と読み取り結果を比べる使い捨ての試験。

使い方: bench.py <画像のディレクトリ> <結果を書き出すディレクトリ>
"""
import glob
import os
import shutil
import subprocess
import sys
import time

from paddleocr import PaddleOCR

image_dir, out_dir = sys.argv[1], sys.argv[2]
images = sorted(glob.glob(f"{image_dir}/*.jpg"))
os.makedirs(out_dir, exist_ok=True)


def run(name, read):
    read(images[0])
    start = time.perf_counter()
    for path in images:
        with open(f"{out_dir}/{os.path.basename(path)}.{name}.txt", "w") as f:
            f.write(read(path))
    print(f"{name}: {(time.perf_counter() - start) / len(images):.2f}s per image")


def paddle(variant):
    ocr = PaddleOCR(
        text_detection_model_name=f"PP-OCRv5_{variant}_det",
        text_recognition_model_name=f"PP-OCRv5_{variant}_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
        # paddlepaddle 3.3.1 の oneDNN 経路は ConvertPirAttribute2RuntimeAttribute の NotImplementedError で落ちる。
        enable_mkldnn=False,
    )
    return lambda path: "\n".join(text for page in ocr.predict(path) for text in page["rec_texts"])


def tesseract(path):
    return subprocess.run(["tesseract", path, "-", "-l", "jpn+jpn_vert+eng"],
                          capture_output=True, text=True, check=True).stdout


if "--tesseract-only" not in sys.argv:
    run("paddle-mobile", paddle("mobile"))
    run("paddle-server", paddle("server"))
if shutil.which("tesseract"):
    run("tesseract", tesseract)
