"""智能 OCR 识别系统核心服务层与多引擎端到端自动化测试。"""

import json
import os
import fitz
import pytest
from PIL import Image, ImageDraw, ImageFont

from core.engines import get_available_engines, run_benchmark, run_ocr
from core.exporter import export_json, export_markdown, export_txt
from core.history_store import HistoryStore, decode_thumbnail_b64
from core.pdf_processor import get_pdf_page_count, render_pdf_pages
from core.schemas import OCRBox, OCRResult, compute_cer_metrics
from utils.image_processing import (
    apply_system_preprocess,
    crop_roi_by_ratio,
    draw_ocr_boxes,
    draw_roi_preview,
    load_system_font,
)


def _load_font(size: int = 36, prefer_cjk: bool = False):
    return load_system_font(size, prefer_cjk=prefer_cjk)


def _make_text_image(lines: list[str], size=(560, 180), font_size=36, prefer_cjk=False):
    img = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font, has_ttf = _load_font(font_size, prefer_cjk=prefer_cjk)
    y = 24
    for line in lines:
        draw.text((24, y), line, fill=(15, 15, 15), font=font)
        y += font_size + 22
    return img, has_ttf


def _make_sample_pdf(page_texts: list[str]) -> bytes:
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page(width=595, height=400)
        page.insert_text((60, 120), text, fontsize=28)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_schemas_and_cer_metrics():
    box = OCRBox(box=[[0, 0], [100, 0], [100, 30], [0, 30]], text="OCR测试", confidence=0.95)
    restored = OCRBox.from_dict(box.to_dict())
    assert restored.text == "OCR测试"
    assert restored.confidence == pytest.approx(0.95, abs=1e-4)

    res = OCRResult(
        engine="RapidOCR",
        source_name="demo.png",
        boxes=[
            OCRBox(box=[[0, 0], [50, 0], [50, 20], [0, 20]], text="高置信", confidence=0.92),
            OCRBox(box=[[0, 30], [50, 30], [50, 50], [0, 50]], text="低置信", confidence=0.40),
        ],
        full_text="高置信\n低置信",
        avg_confidence=0.66,
        elapsed_ms=12.5,
    )
    filtered = res.filter_by_confidence(0.8)
    assert len(filtered.boxes) == 1
    assert filtered.full_text == "高置信"
    assert filtered.avg_confidence == pytest.approx(0.92)

    assert compute_cer_metrics("2026-03", "2026-03")["char_accuracy"] == 1.0
    m = compute_cer_metrics("2026-08", "2026-03")
    assert m["edit_distance"] == 1.0
    assert 0.8 < m["char_accuracy"] < 0.9


def test_exporter_formats():
    r1 = OCRResult(
        engine="RapidOCR",
        source_name="doc.pdf",
        source_type="pdf",
        page_num=1,
        boxes=[OCRBox([[0, 0], [10, 0], [10, 10], [0, 10]], "第一页内容", 0.98)],
        full_text="第一页内容",
        avg_confidence=0.98,
        elapsed_ms=35.2,
    )
    r2 = OCRResult(
        engine="RapidOCR",
        source_name="doc.pdf",
        source_type="pdf",
        page_num=2,
        boxes=[],
        full_text="",
        avg_confidence=0.0,
        elapsed_ms=10.0,
        error="模拟失败",
    )

    txt = export_txt([r1, r2])
    assert "doc.pdf (第 1 页)" in txt
    assert "第一页内容" in txt

    parsed = json.loads(export_json([r1, r2]))
    assert parsed["total_items"] == 2
    assert parsed["items"][0]["boxes"][0]["text"] == "第一页内容"

    md = export_markdown([r1, r2])
    assert "# OCR 识别报告" in md
    assert "第一页内容" in md
    assert "模拟失败" in md


def test_history_store_crud_and_search(tmp_path):
    db_file = str(tmp_path / "ocr_history_test.db")
    store = HistoryStore(db_path=db_file)
    img, _ = _make_text_image(["Hello 2026"], size=(640, 200))

    res1 = OCRResult(
        engine="RapidOCR",
        source_name="invoice_01.png",
        source_type="image",
        boxes=[OCRBox([[1, 2], [20, 2], [20, 18], [1, 18]], "发票号码 2026001", 0.96)],
        full_text="发票号码 2026001",
        avg_confidence=0.96,
        elapsed_ms=42.0,
    )
    res2 = OCRResult(
        engine="V2 CRNN",
        source_name="report.pdf",
        source_type="pdf",
        page_num=2,
        boxes=[],
        full_text="987654",
        avg_confidence=0.88,
        elapsed_ms=15.0,
    )

    id1 = store.save_record(res1, image_pil=img)
    id2 = store.save_record(res2, image_pil=None)
    assert id2 > id1

    found = store.list_records(keyword="发票")
    assert len(found) == 1
    assert found[0]["id"] == id1

    by_engine = store.list_records(engine="V2 CRNN", source_type="pdf")
    assert len(by_engine) == 1
    assert by_engine[0]["page_num"] == 2

    detail = store.get_record(id1)
    assert detail is not None
    assert len(detail["boxes"]) == 1
    thumb = decode_thumbnail_b64(detail["thumbnail_b64"])
    assert thumb is not None and max(thumb.size) <= 480

    restored = store.to_ocr_result(detail)
    assert restored.full_text == "发票号码 2026001"

    stats = store.get_stats()
    assert stats["total"] == 2
    assert store.delete_record(id1) is True
    assert store.get_record(id1) is None
    assert store.clear_all() == 1
    assert store.get_stats()["total"] == 0


def test_pdf_processor_render_and_range():
    pdf_bytes = _make_sample_pdf(["Page One 111", "Page Two 222", "Page Three 333"])
    assert get_pdf_page_count(pdf_bytes) == 3

    rendered = render_pdf_pages(pdf_bytes, dpi=150, start_page=2, end_page=3)
    assert [p[0] for p in rendered] == [2, 3]
    assert all(isinstance(p[1], Image.Image) and p[1].mode == "RGB" for p in rendered)

    with pytest.raises(ValueError):
        get_pdf_page_count(b"")


def test_image_processing_roi_preprocess_and_draw():
    img, _ = _make_text_image(["TEST 12345"], size=(400, 160))
    cropped, crop_box = crop_roi_by_ratio(img, 10, 10, 90, 90)
    assert cropped.size == (320, 128)
    assert crop_box == (40, 16, 360, 144)

    preview = draw_roi_preview(img, crop_box)
    assert preview.size == img.size

    enhanced, meta = apply_system_preprocess(
        img, skew_correction=True, denoise=True, enhance_contrast=True, binarize=True
    )
    assert enhanced.size == img.size
    assert "中值降噪" in meta["steps"]
    assert "CLAHE 对比度增强" in meta["steps"]
    assert "Otsu 二值化" in meta["steps"]

    boxes = [
        OCRBox([[10, 10], [120, 10], [120, 50], [10, 50]], "A", 0.95),
        OCRBox([[10, 60], [120, 60], [120, 100], [10, 100]], "B", 0.72),
        OCRBox([[10, 110], [120, 110], [120, 150], [10, 150]], "C", 0.45),
    ]
    drawn = draw_ocr_boxes(img, boxes)
    assert drawn.size == img.size


def test_rapidocr_end_to_end_chinese_and_english():
    img, has_cjk_ttf = _make_text_image(
        ["智能OCR识别系统 2026", "RapidOCR Test 12345"],
        size=(680, 180),
        font_size=40,
        prefer_cjk=True,
    )
    res = run_ocr(img, engine_id="rapidocr", source_name="zh_en.png")
    assert res.error is None
    assert len(res.boxes) >= 2
    assert res.avg_confidence > 0.7
    assert "OCR" in res.full_text
    assert "2026" in res.full_text
    assert "12345" in res.full_text
    if has_cjk_ttf:
        assert "识别" in res.full_text or "智能" in res.full_text


def test_pdf_to_rapidocr_pipeline():
    pdf_bytes = _make_sample_pdf(["Invoice OCR 2026", "Total Amount 9988"])
    pages = render_pdf_pages(pdf_bytes, dpi=180, start_page=1, end_page=2)
    results = [
        run_ocr(img, engine_id="rapidocr", source_name="sample.pdf", source_type="pdf", page_num=pnum)
        for pnum, img in pages
    ]
    assert all(r.error is None for r in results)
    assert "2026" in results[0].full_text
    assert "9988" in results[1].full_text


def test_local_v1_to_v5_engines_benchmark():
    img, _ = _make_text_image(["12345"], size=(300, 90), font_size=44, prefer_cjk=False)
    avail = {e["id"] for e in get_available_engines() if e["available"]}
    local_ids = [
        eid for eid in ["rapidocr", "v1_cnn", "v2_crnn", "v3_seq2seq", "v4_joint", "v4_stn", "v5_vit"]
        if eid in avail
    ]
    assert "rapidocr" in local_ids

    results = run_benchmark(img, local_ids, source_name="digits.png")
    assert len(results) == len(local_ids)
    for r in results:
        assert r.error is None, f"引擎 {r.engine} 推理异常: {r.error}"
        assert r.elapsed_ms > 0
