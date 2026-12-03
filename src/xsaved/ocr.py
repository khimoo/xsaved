from collections.abc import Callable
from pathlib import Path

import psycopg

from . import db
from .ingest import refresh_search_text

ENGINE = "rapidocr-3.10.0/PP-OCRv5-mobile"


def rapidocr_reader() -> Callable[[Path], str]:
    from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

    engine = RapidOCR(params={
        "Det.engine_type": EngineType.ONNXRUNTIME, "Det.lang_type": LangDet.CH,
        "Det.ocr_version": OCRVersion.PPOCRV5, "Det.model_type": ModelType.MOBILE,
        "Rec.engine_type": EngineType.ONNXRUNTIME, "Rec.lang_type": LangRec.CH,
        "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": ModelType.MOBILE,
    })
    return lambda path: "\n".join(engine(str(path)).txts or ())


def pending_images(conn: psycopg.Connection, limit: int | None) -> list[tuple[str, str]]:
    return conn.execute(
        "SELECT i.sha256, min(m.path) FROM images i JOIN media m USING (sha256)"
        " WHERE i.ocr_at IS NULL GROUP BY i.sha256 ORDER BY i.sha256 LIMIT %s",
        (limit,),
    ).fetchall()


def run_ocr(conn: psycopg.Connection, data_dir: Path, load_reader: Callable[[], Callable[[Path], str]],
            engine: str = ENGINE, limit: int | None = None) -> int:
    run_id = db.start_run(conn, "ocr")
    done = 0
    try:
        images = pending_images(conn, limit)
        if images:
            read = load_reader()
        # 一枚ずつ記録するので、途中で止めても次の実行は残りから始まる。
        for sha256, path in images:
            text = read(data_dir / "media" / path)
            conn.execute(
                "UPDATE images SET ocr_text = %s, ocr_engine = %s, ocr_at = now() WHERE sha256 = %s",
                (text, engine, sha256),
            )
            done += 1
        # 前回の実行が途中で止まっていても反映されるよう、件数にかかわらず作り直す。
        refresh_search_text(conn)
    except BaseException as e:
        db.finish_run(conn, run_id, error=f"{type(e).__name__}: {e}")
        raise
    db.finish_run(conn, run_id)
    return done
