"""第 2 轮迭代自动化测试：图像质量诊断、文档去阴影、暗底反色与 FastAPI REST API 全链路测试。"""

import io
import os
import fitz
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from api.server import create_app
from core.engines import run_ocr
from utils.image_processing import (
    apply_system_preprocess,
    assess_image_quality,
    auto_invert_if_dark,
    load_system_font,
    remove_document_shadow,
)


def _get_font(size: int = 36):
    font, _ = load_system_font(size, prefer_cjk=True)
    return font


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_image_quality_diagnosis_sharp_blurry_dark_and_shadow():
    font = _get_font(38)

    # 1. 干净清晰的白底图
    clean = Image.new("RGB", (520, 140), color=(255, 255, 255))
    ImageDraw.Draw(clean).text((24, 42), "OCR QUALITY 2026", fill=(15, 15, 15), font=font)
    q_clean = assess_image_quality(clean)
    assert q_clean["is_dark_bg"] is False
    assert q_clean["has_shadow"] is False
    assert q_clean["blur_score"] > 60.0

    # 2. 暗色主题白字黑底图
    dark = Image.new("RGB", (520, 140), color=(20, 22, 28))
    ImageDraw.Draw(dark).text((24, 42), "DARK MODE 2026", fill=(235, 235, 235), font=font)
    q_dark = assess_image_quality(dark)
    assert q_dark["is_dark_bg"] is True
    assert q_dark["recommended_flags"]["auto_invert"] is True

    inv_np, did_inv = auto_invert_if_dark(np.array(dark))
    assert did_inv is True
    assert float(np.mean(inv_np)) > 160.0

    # 3. 模糊图像
    blurry = clean.filter(ImageFilter.GaussianBlur(radius=4))
    q_blur = assess_image_quality(blurry)
    assert q_blur["blur_score"] < q_clean["blur_score"]

    # 4. 光照梯度阴影文档 + 去阴影恢复
    arr = np.array(clean).astype(np.float32)
    gradient = np.linspace(0.35, 1.0, arr.shape[1], dtype=np.float32)[None, :, None]
    shadowed = Image.fromarray(np.clip(arr * gradient, 0, 255).astype(np.uint8))
    q_shadow = assess_image_quality(shadowed)
    assert q_shadow["has_shadow"] is True

    fixed_np = remove_document_shadow(np.array(shadowed))
    assert fixed_np.shape == np.array(shadowed).shape
    res = run_ocr(Image.fromarray(fixed_np), engine_id="rapidocr")
    assert res.error is None and "2026" in res.full_text

    # 5. 超大图保护自动缩放
    huge = Image.new("RGB", (4000, 1000), color=(255, 255, 255))
    resized, meta = apply_system_preprocess(huge, max_side=2000)
    assert meta["resized"] is True
    assert max(resized.size) == 2000


def test_fastapi_ocr_endpoints_end_to_end(tmp_path):
    db_path = str(tmp_path / "api_history.db")
    client = TestClient(create_app(history_db_path=db_path))

    # 1. 健康检查与引擎列表
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_eng = client.get("/api/v1/engines")
    assert r_eng.status_code == 200
    assert any(e["id"] == "rapidocr" and e["available"] for e in r_eng.json()["engines"])

    # 2. 图片识别 + 暗底自动反色 + 结构化抽取 + 自动落库
    dark = Image.new("RGB", (620, 160), color=(22, 24, 30))
    ImageDraw.Draw(dark).text((24, 48), "单据编号: OCR-2026-88  金额: ¥580.00", fill=(240, 240, 240), font=_get_font(28))
    r_ocr = client.post(
        "/api/v1/ocr/image",
        files={"file": ("dark_receipt.png", _pil_to_png_bytes(dark), "image/png")},
        data={
            "engine_id": "rapidocr",
            "auto_invert": "true",
            "layout_reconstruct": "true",
            "extract_template": "invoice",
            "save_history": "true",
        },
    )
    assert r_ocr.status_code == 200
    body = r_ocr.json()
    assert body["quality"]["is_dark_bg"] is True
    assert body["preprocess"]["inverted"] is True
    assert "2026" in body["result"]["full_text"]
    assert body["history_id"] is not None
    hid = body["history_id"]

    # 3. 历史记录查询、详情与删除
    r_list = client.get("/api/v1/history", params={"keyword": "2026"})
    assert r_list.status_code == 200
    assert len(r_list.json()["records"]) == 1

    r_det = client.get(f"/api/v1/history/{hid}")
    assert r_det.status_code == 200
    assert r_det.json()["source_name"] == "dark_receipt.png"

    # 4. PDF 逐页识别接口
    doc = fitz.open()
    p1 = doc.new_page(width=500, height=300)
    p1.insert_text((50, 120), "API PDF Page 1 - 2026", fontsize=26)
    pdf_bytes = doc.tobytes()
    doc.close()

    r_pdf = client.post(
        "/api/v1/ocr/pdf",
        files={"file": ("api_doc.pdf", pdf_bytes, "application/pdf")},
        data={"engine_id": "rapidocr", "dpi": "160", "start_page": "1", "end_page": "1"},
    )
    assert r_pdf.status_code == 200
    assert "2026" in r_pdf.json()["combined_text"]

    # 5. 多引擎对比接口
    r_bm = client.post(
        "/api/v1/benchmark",
        files={"file": ("bm.png", _pil_to_png_bytes(dark), "image/png")},
        data={"engine_ids": "rapidocr,v2_crnn", "ground_truth": "OCR-2026-88"},
    )
    assert r_bm.status_code == 200
    assert len(r_bm.json()["items"]) == 2
    assert "metrics" in r_bm.json()["items"][0]

    # 6. 异常边界检查：非法图片 / 未知引擎 / 不存在历史 ID
    r_bad_img = client.post("/api/v1/ocr/image", files={"file": ("bad.png", b"not-an-image", "image/png")})
    assert r_bad_img.status_code == 400

    r_bad_eng = client.post(
        "/api/v1/ocr/image",
        files={"file": ("ok.png", _pil_to_png_bytes(dark), "image/png")},
        data={"engine_id": "unknown_engine"},
    )
    assert r_bad_eng.status_code == 400

    assert client.delete(f"/api/v1/history/{hid}").status_code == 200
    assert client.get(f"/api/v1/history/{hid}").status_code == 404
