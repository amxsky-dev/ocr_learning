"""第 1 轮迭代自动化测试：智能版面同行重排、多场景结构化抽取、身份证校验与 CSV 导出。"""

import csv
import io
import json

from core.exporter import export_csv, export_structured_json
from core.postprocessor import (
    apply_layout_reconstruction,
    extract_key_values,
    extract_structured_fields,
    extract_table_rows,
    reconstruct_layout_lines,
    validate_cn_id_number,
)
from core.schemas import OCRBox, OCRResult


def test_layout_reconstruction_groups_same_row_and_orders_columns():
    # 故意打乱输入顺序：第二行在前、同行右列在左列之前
    boxes = [
        OCRBox([[20, 90], [120, 90], [120, 120], [20, 120]], "金额: 12850.00", 0.96),
        OCRBox([[240, 20], [380, 20], [380, 50], [240, 50]], "日期: 2026-12-23", 0.97),
        OCRBox([[20, 22], [180, 22], [180, 52], [20, 52]], "单据编号: OCR-2026", 0.98),
        OCRBox([[240, 88], [380, 88], [380, 118], [240, 118]], "审核: 通过", 0.95),
    ]
    lines, grouped, reordered = reconstruct_layout_lines(boxes)
    assert len(lines) == 2
    assert lines[0] == "单据编号: OCR-2026  日期: 2026-12-23"
    assert lines[1] == "金额: 12850.00  审核: 通过"
    assert len(grouped) == 2 and len(reordered) == 4

    raw_res = OCRResult(engine="RapidOCR", source_name="receipt.png", boxes=boxes, full_text="raw", avg_confidence=0.96)
    fixed = apply_layout_reconstruction(raw_res)
    assert fixed.full_text.startswith("单据编号: OCR-2026")

    table = extract_table_rows(boxes)
    assert table == [
        ["单据编号: OCR-2026", "日期: 2026-12-23"],
        ["金额: 12850.00", "审核: 通过"],
    ]


def test_cn_id_checksum_validation():
    # 11010519491231002X 是标准国标校验示例
    assert validate_cn_id_number("11010519491231002X") is True
    assert validate_cn_id_number("11010519491231002x") is True
    assert validate_cn_id_number("110105194912310029") is False
    assert validate_cn_id_number("12345") is False


def test_structured_extraction_across_all_templates():
    invoice_text = (
        "电子普通发票\n"
        "发票代码: 011002300111 | 发票号码: 88990012\n"
        "开票日期: 2026年12月23日\n"
        "购买方: 星辰科技有限公司\n"
        "纳税人识别号: 91110108MA0012345X\n"
        "合计: ¥12,850.00  税额: ¥771.00"
    )
    inv = extract_structured_fields(invoice_text, template="invoice")
    inv_map = {f["field"]: f["value"] for f in inv["fields"]}
    assert inv_map["发票代码"] == "011002300111"
    assert inv_map["单据/发票号码"] == "88990012"
    assert inv_map["税额"] == "771.00"
    assert "12,850.00" in [f["value"] for f in inv["fields"] if f["field"] == "金额"]
    assert len(inv["key_values"]) >= 4

    id_text = "姓名 张三\n性别 男 民族 汉\n出生 1949年12月31日\n住址 北京市朝阳区测试路1号\n公民身份号码 11010519491231002X"
    id_res = extract_structured_fields(id_text, template="id_card")
    id_fields = {f["field"]: f for f in id_res["fields"]}
    assert id_fields["姓名"]["value"] == "张三"
    assert id_fields["公民身份号码"]["valid"] is True

    logi_text = "车牌: 粤BD12345  快递单号: SF1234567890123  手机: 13800138000\n收件地址: 上海市浦东新区张江路88号"
    logi_res = extract_structured_fields(logi_text, template="logistics")
    logi_map = {f["field"]: f["value"] for f in logi_res["fields"]}
    assert logi_map["车牌号"] == "粤BD12345"
    assert logi_map["快递单号"] == "SF1234567890123"
    assert logi_map["联系电话"] == "13800138000"

    # 确保 URL 与时间不会被 extract_key_values 误切
    kvs = extract_key_values("时间 12:30\n官网 https://example.com\n编号: OCR-2026-01")
    assert kvs == [{"key": "编号", "value": "OCR-2026-01"}]


def test_csv_and_structured_json_export():
    res = OCRResult(
        engine="RapidOCR",
        source_name="invoice.png",
        boxes=[OCRBox([[10, 20], [110, 20], [110, 45], [10, 45]], "金额: ¥99.50", 0.99)],
        full_text="金额: ¥99.50",
        avg_confidence=0.99,
        elapsed_ms=22.4,
    )
    csv_text = export_csv([res])
    assert csv_text.startswith("\ufeff")
    rows = list(csv.reader(io.StringIO(csv_text.lstrip("\ufeff"))))
    assert len(rows) == 2
    assert rows[1][5] == "金额: ¥99.50"

    ext = extract_structured_fields(res.full_text, res.boxes, template="auto")
    s_json = json.loads(export_structured_json([res], [ext]))
    assert s_json["total_items"] == 1
    assert s_json["items"][0]["structured"]["fields"][0]["value"] == "99.50"
