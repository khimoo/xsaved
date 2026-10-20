"""PP-OCRv5 のモデルを ONNX Runtime で動かす RapidOCR の速度と読み取り結果を見る使い捨ての試験。

使い方: rapid_bench.py <画像のディレクトリ> <結果を書き出すディレクトリ>
"""
import glob
import os
import sys
import time

from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

image_dir, out_dir = sys.argv[1], sys.argv[2]
images = sorted(glob.glob(f"{image_dir}/*.jpg"))

for model_type in (ModelType.MOBILE, ModelType.SERVER):
    engine = RapidOCR(params={
        "Det.engine_type": EngineType.ONNXRUNTIME, "Det.lang_type": LangDet.CH,
        "Det.ocr_version": OCRVersion.PPOCRV5, "Det.model_type": model_type,
        "Rec.engine_type": EngineType.ONNXRUNTIME, "Rec.lang_type": LangRec.CH,
        "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": model_type,
    })
    engine(images[0])
    start = time.perf_counter()
    for path in images:
        result = engine(path)
        with open(f"{out_dir}/{os.path.basename(path)}.rapid-{model_type.value}.txt", "w") as f:
            f.write("\n".join(result.txts or ()))
    print(f"rapid-{model_type.value}: {(time.perf_counter() - start) / len(images):.2f}s per image")
