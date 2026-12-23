"""基于 FastAPI 的智能 OCR 识别系统标准 REST API 服务。"""

import io
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
import torch

from core.engines import get_available_engines, get_engine_spec, run_benchmark, run_ocr
from core.history_store import DEFAULT_DB_PATH, HistoryStore
from core.pdf_processor import get_pdf_page_count, render_pdf_pages
from core.postprocessor import apply_layout_reconstruction, extract_structured_fields
from core.schemas import compute_cer_metrics
from utils.image_processing import apply_system_preprocess, assess_image_quality


def _open_uploaded_image(raw_bytes: bytes) -> Image.Image:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="上传文件为空")
    try:
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"无效的图像文件：{exc}") from exc


def _validate_engine_id(engine_id: str) -> None:
    try:
        get_engine_spec(engine_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app(history_db_path: str = DEFAULT_DB_PATH) -> FastAPI:
    """创建可配置数据库路径的 FastAPI 应用实例，便于生产部署与单测隔离。"""
    api = FastAPI(
        title="智能 OCR 识别系统 REST API",
        description="提供通用中英文图片识别、PDF 逐页识别、结构化字段抽取、多模型横向评测与本地历史管理接口。",
        version="2.0.0",
    )
    api.state.history_db_path = history_db_path

    def _get_store() -> HistoryStore:
        return HistoryStore(db_path=api.state.history_db_path)

    @api.get("/health", tags=["系统状态"])
    def health_check():
        engines = get_available_engines()
        cuda = torch.cuda.is_available()
        return {
            "status": "ok",
            "cuda_available": cuda,
            "device": torch.cuda.get_device_name(0) if cuda else "CPU",
            "available_engines": sum(1 for e in engines if e["available"]),
            "total_engines": len(engines),
        }

    @api.get("/api/v1/engines", tags=["引擎管理"])
    def list_engines():
        return {"engines": get_available_engines()}

    @api.post("/api/v1/ocr/image", tags=["OCR 识别"])
    async def ocr_image(
        file: UploadFile = File(..., description="待识别图片文件"),
        engine_id: str = Form("rapidocr"),
        min_confidence: float = Form(0.0),
        skew_correction: bool = Form(False),
        remove_shadows: bool = Form(False),
        auto_invert: bool = Form(False),
        denoise: bool = Form(False),
        enhance_contrast: bool = Form(False),
        sharpen: bool = Form(False),
        binarize: bool = Form(False),
        layout_reconstruct: bool = Form(True),
        extract_template: str = Form("auto"),
        save_history: bool = Form(False),
    ):
        _validate_engine_id(engine_id)
        raw_bytes = await file.read()
        image_pil = _open_uploaded_image(raw_bytes)
        quality = assess_image_quality(image_pil)

        proc_img, proc_meta = apply_system_preprocess(
            image_pil,
            skew_correction=skew_correction,
            denoise=denoise,
            enhance_contrast=enhance_contrast,
            binarize=binarize,
            remove_shadows=remove_shadows,
            auto_invert=auto_invert,
            sharpen=sharpen,
        )

        res = run_ocr(
            proc_img,
            engine_id=engine_id,
            source_name=file.filename or "upload.png",
            source_type="image",
            page_num=1,
        )
        if res.error:
            raise HTTPException(status_code=500, detail=f"OCR 推理失败：{res.error}")

        if min_confidence > 0:
            res = res.filter_by_confidence(min_confidence)
        if layout_reconstruct:
            res = apply_layout_reconstruction(res)

        structured = extract_structured_fields(res.full_text, res.boxes, template=extract_template)
        history_id = _get_store().save_record(res, image_pil=proc_img) if save_history else None

        return {
            "result": res.to_dict(),
            "quality": quality,
            "preprocess": proc_meta,
            "structured": structured,
            "history_id": history_id,
        }

    @api.post("/api/v1/ocr/pdf", tags=["OCR 识别"])
    async def ocr_pdf(
        file: UploadFile = File(..., description="待识别 PDF 文件"),
        engine_id: str = Form("rapidocr"),
        dpi: int = Form(180),
        start_page: int = Form(1),
        end_page: Optional[int] = Form(None),
        min_confidence: float = Form(0.0),
        layout_reconstruct: bool = Form(True),
        save_history: bool = Form(False),
    ):
        _validate_engine_id(engine_id)
        pdf_bytes = await file.read()
        try:
            total_pages = get_pdf_page_count(pdf_bytes)
            pages = render_pdf_pages(pdf_bytes, dpi=dpi, start_page=start_page, end_page=end_page)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"PDF 解析失败：{exc}") from exc

        store = _get_store() if save_history else None
        items = []
        for pnum, pimg in pages:
            res = run_ocr(
                pimg,
                engine_id=engine_id,
                source_name=file.filename or "document.pdf",
                source_type="pdf",
                page_num=pnum,
            )
            if min_confidence > 0 and res.error is None:
                res = res.filter_by_confidence(min_confidence)
            if layout_reconstruct and res.error is None:
                res = apply_layout_reconstruction(res)
            hid = store.save_record(res, image_pil=pimg) if (store and res.error is None) else None
            items.append({"page_num": pnum, "result": res.to_dict(), "history_id": hid})

        return {
            "source_name": file.filename or "document.pdf",
            "total_pdf_pages": total_pages,
            "processed_pages": len(items),
            "combined_text": "\n\n".join(x["result"]["full_text"] for x in items),
            "pages": items,
        }

    @api.post("/api/v1/benchmark", tags=["模型评测"])
    async def benchmark_engines(
        file: UploadFile = File(..., description="评测样本图片"),
        engine_ids: str = Form("rapidocr,v1_cnn,v2_crnn"),
        ground_truth: str = Form(""),
    ):
        ids = [x.strip() for x in engine_ids.split(",") if x.strip()]
        if not ids:
            raise HTTPException(status_code=400, detail="至少需要指定一个引擎 ID")
        for eid in ids:
            _validate_engine_id(eid)

        image_pil = _open_uploaded_image(await file.read())
        results = run_benchmark(image_pil, ids, source_name=file.filename or "benchmark.png")

        items = []
        gt = ground_truth.strip()
        for r in results:
            entry = r.to_dict()
            if gt:
                entry["metrics"] = compute_cer_metrics(r.full_text, gt)
            items.append(entry)

        return {"source_name": file.filename or "benchmark.png", "ground_truth": gt or None, "items": items}

    @api.get("/api/v1/history", tags=["历史记录"])
    def get_history_list(
        keyword: str = Query(""),
        engine: str = Query(""),
        source_type: str = Query(""),
        limit: int = Query(50, ge=1, le=500),
    ):
        store = _get_store()
        return {
            "stats": store.get_stats(),
            "records": store.list_records(keyword=keyword, engine=engine, source_type=source_type, limit=limit),
        }

    @api.get("/api/v1/history/{record_id}", tags=["历史记录"])
    def get_history_detail(record_id: int):
        rec = _get_store().get_record(record_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"未找到历史记录 #{record_id}")
        rec["boxes"] = [b.to_dict() for b in rec["boxes"]]
        rec.pop("boxes_json", None)
        return rec

    @api.delete("/api/v1/history/{record_id}", tags=["历史记录"])
    def delete_history_item(record_id: int):
        ok = _get_store().delete_record(record_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"未找到历史记录 #{record_id}")
        return {"deleted": True, "id": record_id}

    return api


app = create_app()
