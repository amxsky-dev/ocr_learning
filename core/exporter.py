"""OCR 识别结果多格式导出器（TXT / JSON / Markdown / CSV / 结构化 JSON）。"""

import csv
import io
import json
from datetime import datetime
from typing import Any
from core.schemas import OCRResult


def export_txt(results: list[OCRResult]) -> str:
    """导出为纯文本格式；多图或多页时自动附带来源分隔标题。"""
    if not results:
        return ""
    if len(results) == 1:
        return results[0].full_text

    sections = []
    for item in results:
        label = _format_source_label(item)
        sections.append(f"===== {label} =====\n{item.full_text}")
    return "\n\n".join(sections)


def export_json(results: list[OCRResult]) -> str:
    """导出为结构化 UTF-8 JSON（含检测框坐标、置信度与耗时）。"""
    payload = {
        "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_items": len(results),
        "items": [item.to_dict() for item in results],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def export_markdown(results: list[OCRResult]) -> str:
    """导出为带统计摘要与逐项正文的 Markdown 识别报告。"""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# OCR 识别报告",
        "",
        f"- **导出时间**：{now_str}",
        f"- **文档/图片总数**：{len(results)}",
        "",
        "## 识别汇总",
        "",
        "| 来源 | 引擎 | 文本行数 | 平均置信度 | 耗时 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]

    for item in results:
        label = _format_source_label(item)
        lines.append(
            f"| {label} | {item.engine} | {len(item.boxes)} | "
            f"{item.avg_confidence * 100:.1f}% | {item.elapsed_ms:.1f} |"
        )

    lines.append("")
    lines.append("## 识别正文")
    lines.append("")

    for item in results:
        label = _format_source_label(item)
        lines.append(f"### {label}")
        lines.append("")
        if item.error:
            lines.append(f"> 识别异常：{item.error}")
        elif item.full_text.strip():
            lines.append("```text")
            lines.append(item.full_text)
            lines.append("```")
        else:
            lines.append("> 未检测到有效文本。")
        lines.append("")

    return "\n".join(lines)


def _format_source_label(item: OCRResult) -> str:
    """拼接来源名称与页码标签。"""
    if item.source_type == "pdf":
        return f"{item.source_name} (第 {item.page_num} 页)"
    return item.source_name


def export_csv(results: list[OCRResult]) -> str:
    """导出为带 UTF-8 BOM 的 CSV 表格（Excel 直接双击打开中文无乱码）。"""
    buffer = io.StringIO()
    buffer.write("\ufeff")
    writer = csv.writer(buffer)
    writer.writerow(["来源文件", "类型", "页码", "引擎", "文本序号", "识别文本", "置信度", "左上X", "左上Y", "右下X", "右下Y"])

    for item in results:
        if not item.boxes:
            writer.writerow([
                item.source_name, item.source_type, item.page_num, item.engine,
                0, item.full_text, round(item.avg_confidence, 4), "", "", "", "",
            ])
            continue
        for idx, box in enumerate(item.boxes, start=1):
            xs = [pt[0] for pt in box.box] if box.box else [0]
            ys = [pt[1] for pt in box.box] if box.box else [0]
            writer.writerow([
                item.source_name,
                item.source_type,
                item.page_num,
                item.engine,
                idx,
                box.text,
                round(float(box.confidence), 4),
                int(min(xs)),
                int(min(ys)),
                int(max(xs)),
                int(max(ys)),
            ])

    return buffer.getvalue()


def export_structured_json(results: list[OCRResult], extracted_list: list[dict[str, Any]]) -> str:
    """将识别结果与结构化抽取字段合并导出为 UTF-8 JSON。"""
    merged = []
    for res, ext in zip(results, extracted_list):
        merged.append({
            "source_name": res.source_name,
            "source_type": res.source_type,
            "page_num": res.page_num,
            "engine": res.engine,
            "avg_confidence": round(float(res.avg_confidence), 4),
            "elapsed_ms": round(float(res.elapsed_ms), 2),
            "structured": ext,
        })
    payload = {
        "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_items": len(merged),
        "items": merged,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
