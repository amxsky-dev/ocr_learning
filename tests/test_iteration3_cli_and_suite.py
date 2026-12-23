"""第 3 轮迭代自动化测试：6 大场景批量基准评测套件、历史人工校对与统计分析、离线批量 CLI 工具。"""

import json
import os
import fitz
from PIL import Image, ImageDraw, ImageFont

import cli
from core.benchmark_suite import generate_challenge_suite, run_challenge_suite
from core.history_store import HistoryStore
from core.schemas import OCRBox, OCRResult
from utils.image_processing import load_system_font


def _get_font(size: int = 34):
    font, _ = load_system_font(size, prefer_cjk=True)
    return font


def test_challenge_suite_six_scenarios_and_metrics():
    samples = generate_challenge_suite(seed=42)
    assert len(samples) == 6
    assert all(isinstance(s["image"], Image.Image) and s["ground_truth"] for s in samples)

    report = run_challenge_suite(["rapidocr", "v2_crnn"], apply_auto_enhance=True, seed=42)
    assert len(report["records"]) == 12
    assert len(report["summary"]) == 2
    assert len(report["accuracy_matrix"]) == 6
    assert len(report["accuracy_matrix"][0]) == 2

    rapid_summary = next(x for x in report["summary"] if x["engine_id"] == "rapidocr")
    # 启用自动预处理后，RapidOCR 在 6 大退化场景下应取得高平均字符准确率
    assert rapid_summary["avg_char_accuracy"] >= 80.0
    assert rapid_summary["p95_ms"] >= rapid_summary["p50_ms"] > 0


def test_history_update_text_and_analytics(tmp_path):
    store = HistoryStore(db_path=str(tmp_path / "analytics.db"))
    r1 = OCRResult(
        engine="RapidOCR",
        source_name="a.png",
        source_type="image",
        boxes=[OCRBox([[0, 0], [10, 0], [10, 10], [0, 10]], "旧文本", 0.91)],
        full_text="旧文本",
        avg_confidence=0.91,
        elapsed_ms=30.5,
    )
    r2 = OCRResult(
        engine="V2 CRNN",
        source_name="b.pdf",
        source_type="pdf",
        page_num=1,
        boxes=[],
        full_text="12345",
        avg_confidence=0.85,
        elapsed_ms=12.2,
    )
    id1 = store.save_record(r1)
    store.save_record(r2)

    assert store.update_record_text(id1, "已人工校对的精准文本") is True
    assert store.update_record_text(99999, "不存在") is False
    assert store.get_record(id1)["full_text"] == "已人工校对的精准文本"

    analytics = store.get_analytics()
    assert len(analytics["by_engine"]) == 2
    assert len(analytics["by_source"]) == 2
    assert len(analytics["recent"]) == 2


def test_cli_batch_mixed_folder_and_all_formats(tmp_path):
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()

    # 创建 1 张图片 + 1 份 PDF
    img = Image.new("RGB", (560, 140), color=(255, 255, 255))
    ImageDraw.Draw(img).text((24, 42), "单据编号: CLI-2026-01  金额: ¥320.50", fill=(15, 15, 15), font=_get_font(28))
    img_path = in_dir / "receipt.png"
    img.save(img_path)

    doc = fitz.open()
    page = doc.new_page(width=500, height=300)
    page.insert_text((50, 120), "CLI PDF Test 2026", fontsize=26)
    pdf_path = in_dir / "doc.pdf"
    doc.save(str(pdf_path))
    doc.close()

    # 1. --list-engines 正常退出
    assert cli.main(["--list-engines"]) == 0

    # 2. 文件夹批量识别 -> structured_json 输出 + 写入独立测试 SQLite 库
    out_json = tmp_path / "out" / "batch_structured.json"
    db_path = tmp_path / "cli_history.db"
    code = cli.main([
        "--input", str(in_dir),
        "--engine", "rapidocr",
        "--format", "structured_json",
        "--extract", "invoice",
        "--auto-enhance",
        "--save-history",
        "--db-path", str(db_path),
        "--output", str(out_json),
    ])
    assert code == 0
    assert out_json.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["total_items"] == 2
    assert HistoryStore(db_path=str(db_path)).get_stats()["total"] == 2

    # 3. 验证 CSV 与 Markdown 导出链路
    out_csv = tmp_path / "out" / "batch.csv"
    assert cli.main(["-i", str(img_path), "-f", "csv", "-o", str(out_csv)]) == 0
    assert out_csv.read_text(encoding="utf-8").startswith("\ufeff")

    # 4. 不存在路径返回非零退出码
    assert cli.main(["-i", str(tmp_path / "missing_dir")]) == 1
