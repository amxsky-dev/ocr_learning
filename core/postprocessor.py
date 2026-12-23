"""OCR 后处理引擎：智能版面同行重排、二维表格行还原与多场景结构化字段抽取。"""

import re
from dataclasses import dataclass
from typing import Any

from core.schemas import OCRBox, OCRResult

EXTRACTION_TEMPLATES: dict[str, str] = {
    "auto": "通用智能抽取 (键值对 + 实体)",
    "invoice": "发票 / 财务单据",
    "id_card": "身份证 / 证件卡片",
    "logistics": "车牌 / 物流运单",
}

_CN_PROVINCES = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"
_ID_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_ID_CHECKSUM = "10X98765432"


@dataclass
class _BoxGeom:
    item: OCRBox
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def cy(self) -> float:
        return (self.y_min + self.y_max) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y_max - self.y_min)


def _to_geom(box_item: OCRBox) -> _BoxGeom:
    if not box_item.box:
        return _BoxGeom(box_item, 0.0, 0.0, 0.0, 1.0)
    xs = [pt[0] for pt in box_item.box]
    ys = [pt[1] for pt in box_item.box]
    return _BoxGeom(box_item, min(xs), max(xs), min(ys), max(ys))


def reconstruct_layout_lines(
    boxes: list[OCRBox],
    y_tolerance_ratio: float = 0.55,
    preserve_tabs: bool = False,
) -> tuple[list[str], list[list[OCRBox]], list[OCRBox]]:
    """
    依据文本框纵坐标与行高聚类同行内容，同行内严格按 X 轴从左到右排序。
    返回: (重建后的文本行列表, 按行分组的 OCRBox 列表, 阅读顺序展平后的 OCRBox 列表)
    """
    if not boxes:
        return [], [], []

    geoms = sorted((_to_geom(b) for b in boxes), key=lambda g: (g.y_min, g.x_min))
    rows: list[list[_BoxGeom]] = []

    for g in geoms:
        placed = False
        for row in rows:
            row_cy = sum(r.cy for r in row) / len(row)
            row_h = sum(r.height for r in row) / len(row)
            overlap = min(g.y_max, max(r.y_max for r in row)) - max(g.y_min, min(r.y_min for r in row))
            min_h = min(g.height, row_h)
            if abs(g.cy - row_cy) <= max(row_h, g.height) * y_tolerance_ratio or (overlap > 0 and overlap / min_h >= 0.45):
                row.append(g)
                placed = True
                break
        if not placed:
            rows.append([g])

    rows.sort(key=lambda r: sum(x.cy for x in r) / len(r))

    lines: list[str] = []
    grouped_boxes: list[list[OCRBox]] = []
    reordered: list[OCRBox] = []

    for row in rows:
        row.sort(key=lambda g: g.x_min)
        grouped = [g.item for g in row]
        grouped_boxes.append(grouped)
        reordered.extend(grouped)

        if len(row) == 1:
            lines.append(row[0].item.text.strip())
            continue

        parts = [row[0].item.text.strip()]
        for prev, curr in zip(row, row[1:]):
            gap = curr.x_min - prev.x_max
            avg_h = (prev.height + curr.height) / 2.0
            sep = "\t" if (preserve_tabs and gap > avg_h * 1.4) else "  "
            parts.append(sep + curr.item.text.strip())
        lines.append("".join(parts))

    return lines, grouped_boxes, reordered


def apply_layout_reconstruction(result: OCRResult, preserve_tabs: bool = False) -> OCRResult:
    """对 OCRResult 应用智能版面同行重排，返回阅读顺序优化后的新对象。"""
    if not result.boxes:
        return result
    lines, _, reordered = reconstruct_layout_lines(result.boxes, preserve_tabs=preserve_tabs)
    return OCRResult(
        engine=result.engine,
        source_name=result.source_name,
        source_type=result.source_type,
        page_num=result.page_num,
        boxes=reordered,
        full_text="\n".join(lines),
        avg_confidence=result.avg_confidence,
        elapsed_ms=result.elapsed_ms,
        image_width=result.image_width,
        image_height=result.image_height,
        error=result.error,
    )


def extract_table_rows(boxes: list[OCRBox]) -> list[list[str]]:
    """基于行聚类提取疑似多列表格行，并对齐列宽。"""
    _, grouped_rows, _ = reconstruct_layout_lines(boxes)
    multi_col = [[b.text.strip() for b in row] for row in grouped_rows if len(row) >= 2]
    if not multi_col:
        return []
    max_cols = max(len(r) for r in multi_col)
    return [r + [""] * (max_cols - len(r)) for r in multi_col]


def validate_cn_id_number(id_num: str) -> bool:
    """按国标 GB 11643-1999 算法校验 18 位中国公民身份号码校验位。"""
    clean = id_num.strip().upper()
    if not re.fullmatch(r"\d{17}[\dX]", clean):
        return False
    total = sum(int(clean[i]) * _ID_WEIGHTS[i] for i in range(17))
    return _ID_CHECKSUM[total % 11] == clean[17]


def extract_key_values(text: str) -> list[dict[str, str]]:
    """从多行文本中抽取 Key: Value / Key：Value 结构化键值对。"""
    kv_list: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    # 先保护 URL 与时间格式，避免误切
    for raw_line in text.splitlines():
        segments = re.split(r"\s*\|\s*|\t|\s{2,}", raw_line.strip())
        for seg in segments:
            seg = seg.strip()
            if not seg or re.search(r"https?://", seg, re.IGNORECASE):
                continue
            m = re.match(r"^([^\s:：]{1,18}(?:\s+[^\s:：]{1,12})?)\s*[:：]\s*(.+)$", seg)
            if not m:
                continue
            key, val = m.group(1).strip(), m.group(2).strip()
            # 跳过内嵌时间片段（如 "12:30" 或 "时间 12:30:05"）
            if re.search(r"\d$", key) and re.match(r"^\d{2}(?::\d{2})?$", val):
                continue
            pair = (key, val)
            if val and pair not in seen:
                seen.add(pair)
                kv_list.append({"key": key, "value": val})
    return kv_list


def _add_unique(target: list[dict[str, Any]], seen: set[tuple[str, str]], field: str, value: str, category: str, valid: Any = None):
    val = value.strip()
    if not val:
        return
    sig = (field, val)
    if sig not in seen:
        seen.add(sig)
        target.append({"field": field, "value": val, "category": category, "valid": valid})


def extract_structured_fields(
    text: str,
    boxes: list[OCRBox] | None = None,
    template: str = "auto",
) -> dict[str, Any]:
    """
    按指定业务场景模板从 OCR 文本中抽取结构化字段、键值对与表格行。
    支持模板: auto / invoice / id_card / logistics
    """
    tpl = template if template in EXTRACTION_TEMPLATES else "auto"
    fields: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    kv_list = extract_key_values(text)

    # 通用实体正则
    dates = re.findall(r"(?:19|20)\d{2}[-/年.]\d{1,2}(?:[-/月.]\d{1,2}日?)?", text)
    amounts = re.findall(r"(?:[¥￥$]|RMB|金额\s*[:：]?\s*|合计\s*[:：]?\s*|总计\s*[:：]?\s*)(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)", text, re.IGNORECASE)
    mobiles = re.findall(r"(?<!\d)(1[3-9]\d{9})(?!\d)", text)
    emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    urls = re.findall(r"https?://[^\s\u4e00-\u9fff]+", text)
    id_nums = re.findall(r"(?<!\d)(\d{17}[\dXx])(?!\d)", text)
    plates = re.findall(rf"[{_CN_PROVINCES}][A-Z][·•\s-]?[A-HJ-NP-Z0-9]{{5,6}}", text)

    if tpl == "auto":
        for d in dates:
            _add_unique(fields, seen, "日期", d, "时间")
        for a in amounts:
            _add_unique(fields, seen, "金额", a, "数值")
        for p in mobiles:
            _add_unique(fields, seen, "手机号", p, "联系方式")
        for em in emails:
            _add_unique(fields, seen, "电子邮箱", em, "联系方式")
        for u in urls:
            _add_unique(fields, seen, "网址", u, "链接")
        for cid in id_nums:
            _add_unique(fields, seen, "身份证号", cid.upper(), "证件", valid=validate_cn_id_number(cid))
        for pl in plates:
            _add_unique(fields, seen, "车牌号", pl.replace(" ", ""), "交通")
        for code in re.findall(r"\b[A-Z]{2,6}-\d{4,}(?:-\d+)?\b", text):
            _add_unique(fields, seen, "业务编号", code, "单据编号")

    elif tpl == "invoice":
        for m in re.findall(r"(?:发票代码|代码)\s*[:：]?\s*(\d{10,12})", text):
            _add_unique(fields, seen, "发票代码", m, "发票标识")
        for m in re.findall(r"(?:发票号码|单据编号|编号|No\.?)\s*[:：]?\s*([A-Za-z0-9\-]{6,24})", text, re.IGNORECASE):
            _add_unique(fields, seen, "单据/发票号码", m, "发票标识")
        for d in dates:
            _add_unique(fields, seen, "开票/单据日期", d, "时间")
        for a in amounts:
            _add_unique(fields, seen, "金额", a, "财务金额")
        for m in re.findall(r"(?:税额)\s*[:：]?\s*[¥￥]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)", text):
            _add_unique(fields, seen, "税额", m, "财务金额")
        for m in re.findall(r"(?:购买方|购方|抬头|付款方|名称)\s*[:：]\s*([^\n|]{2,40})", text):
            _add_unique(fields, seen, "抬头/购买方", m, "主体信息")
        for m in re.findall(r"(?:纳税人识别号|税号)\s*[:：]?\s*([0-9A-Z]{15,20})", text):
            _add_unique(fields, seen, "纳税人识别号", m, "税务标识")

    elif tpl == "id_card":
        for m in re.findall(r"姓名\s*[:：]?\s*([\u4e00-\u9fff·]{2,8})", text):
            _add_unique(fields, seen, "姓名", m, "身份信息")
        for m in re.findall(r"性别\s*[:：]?\s*([男女])", text):
            _add_unique(fields, seen, "性别", m, "身份信息")
        for m in re.findall(r"民族\s*[:：]?\s*([\u4e00-\u9fff]{1,6})", text):
            _add_unique(fields, seen, "民族", m, "身份信息")
        for m in re.findall(r"出生\s*[:：]?\s*((?:19|20)\d{2}[-/年.]\d{1,2}[-/月.]\d{1,2}日?)", text):
            _add_unique(fields, seen, "出生日期", m, "身份信息")
        for m in re.findall(r"(?:住址|地址)\s*[:：]?\s*([^\n]{5,60})", text):
            _add_unique(fields, seen, "住址", m, "身份信息")
        for cid in id_nums:
            _add_unique(fields, seen, "公民身份号码", cid.upper(), "证件号", valid=validate_cn_id_number(cid))

    elif tpl == "logistics":
        for pl in plates:
            _add_unique(fields, seen, "车牌号", pl.replace(" ", ""), "车辆")
        for m in re.findall(r"(?:运单号|快递单号|单号)\s*[:：]?\s*([A-Za-z0-9\-]{8,24})", text):
            _add_unique(fields, seen, "物流运单号", m, "单号")
        for m in re.findall(r"\b(?:SF|YT|YD|ZT|JD|EMS)\d{10,16}\b", text, re.IGNORECASE):
            _add_unique(fields, seen, "快递单号", m.upper(), "单号")
        for p in mobiles:
            _add_unique(fields, seen, "联系电话", p, "联系方式")
        for m in re.findall(r"(?:收件地址|寄件地址|地址)\s*[:：]\s*([^\n]{4,60})", text):
            _add_unique(fields, seen, "地址", m, "地址信息")

    table_rows = extract_table_rows(boxes) if boxes else []
    return {
        "template": tpl,
        "template_label": EXTRACTION_TEMPLATES[tpl],
        "fields": fields,
        "key_values": kv_list,
        "table_rows": table_rows,
    }
