"""智能 OCR 识别系统离线批量命令行工具 (CLI)。"""

import argparse
import os
import sys
from pathlib import Path
from PIL import Image

from core.engines import get_available_engines, run_ocr
from core.exporter import (
    export_csv,
    export_json,
    export_markdown,
    export_structured_json,
    export_txt,
)
from core.history_store import DEFAULT_DB_PATH, HistoryStore
from core.pdf_processor import render_pdf_pages
from core.postprocessor import (
    EXTRACTION_TEMPLATES,
    apply_layout_reconstruction,
    extract_structured_fields,
)
from core.schemas import OCRResult
from utils.image_processing import apply_system_preprocess, assess_image_quality

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def collect_input_files(input_path: str, recursive: bool = False) -> list[Path]:
    """收集目标文件或目录下全部支持的图片与 PDF 文件。"""
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"输入路径不存在：{input_path}")
    if p.is_file():
        return [p]

    iterator = p.rglob("*") if recursive else p.glob("*")
    files = [f for f in sorted(iterator) if f.is_file() and (f.suffix.lower() in IMAGE_EXTS or f.suffix.lower() == ".pdf")]
    return files


def run_cli_batch(
    input_path: str,
    engine_id: str = "rapidocr",
    output_format: str = "txt",
    min_confidence: float = 0.0,
    layout: bool = True,
    auto_enhance: bool = False,
    extract_template: str = "auto",
    dpi: int = 180,
    start_page: int = 1,
    end_page: int | None = None,
    recursive: bool = False,
    save_history: bool = False,
    db_path: str = DEFAULT_DB_PATH,
) -> tuple[str, list[OCRResult]]:
    """执行离线批量 OCR 并返回格式化导出文本与原始结果列表。"""
    files = collect_input_files(input_path, recursive=recursive)
    if not files:
        raise ValueError(f"未在路径下找到可识别的图片或 PDF 文件：{input_path}")

    store = HistoryStore(db_path=db_path) if save_history else None
    results: list[OCRResult] = []
    extracted_list: list[dict] = []

    for fpath in files:
        ext = fpath.suffix.lower()
        if ext == ".pdf":
            pdf_bytes = fpath.read_bytes()
            pages = render_pdf_pages(pdf_bytes, dpi=dpi, start_page=start_page, end_page=end_page)
            work_items = [("pdf", pnum, pimg) for pnum, pimg in pages]
        elif ext in IMAGE_EXTS:
            work_items = [("image", 1, Image.open(fpath).convert("RGB"))]
        else:
            continue

        for src_type, pnum, img in work_items:
            proc_img = img
            if auto_enhance:
                flags = assess_image_quality(img)["recommended_flags"]
                proc_img, _ = apply_system_preprocess(
                    img,
                    auto_invert=flags["auto_invert"],
                    remove_shadows=flags["remove_shadows"],
                    enhance_contrast=flags["enhance_contrast"],
                    sharpen=flags["sharpen"],
                )

            res = run_ocr(proc_img, engine_id=engine_id, source_name=fpath.name, source_type=src_type, page_num=pnum)
            if res.error is None:
                if min_confidence > 0:
                    res = res.filter_by_confidence(min_confidence)
                if layout:
                    res = apply_layout_reconstruction(res)
                if store is not None:
                    store.save_record(res, image_pil=proc_img)

            results.append(res)
            extracted_list.append(extract_structured_fields(res.full_text, res.boxes, template=extract_template))

    fmt = output_format.lower()
    if fmt == "txt":
        rendered = export_txt(results)
    elif fmt == "json":
        rendered = export_json(results)
    elif fmt == "md":
        rendered = export_markdown(results)
    elif fmt == "csv":
        rendered = export_csv(results)
    elif fmt == "structured_json":
        rendered = export_structured_json(results, extracted_list)
    else:
        raise ValueError(f"不支持的导出格式：{output_format}")

    return rendered, results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="智能 OCR 识别系统离线批量命令行工具")
    parser.add_argument("--list-engines", action="store_true", help="列出当前全部可用 OCR 引擎并退出")
    parser.add_argument("-i", "--input", help="输入图片、PDF 文件或包含文档的文件夹路径")
    parser.add_argument("-e", "--engine", default="rapidocr", help="识别引擎 ID（默认 rapidocr）")
    parser.add_argument(
        "-f", "--format",
        default="txt",
        choices=["txt", "json", "md", "csv", "structured_json"],
        help="输出格式（默认 txt）",
    )
    parser.add_argument("-o", "--output", help="输出文件路径（省略则打印到标准输出）")
    parser.add_argument("--min-confidence", type=float, default=0.0, help="置信度过滤阈值 (0~1)")
    parser.add_argument("--no-layout", action="store_true", help="关闭智能版面同行重排")
    parser.add_argument("--auto-enhance", action="store_true", help="开启基于质量诊断的自动预处理")
    parser.add_argument(
        "--extract",
        default="auto",
        choices=list(EXTRACTION_TEMPLATES.keys()),
        help="结构化抽取模板（仅 structured_json 格式使用）",
    )
    parser.add_argument("--dpi", type=int, default=180, help="PDF 渲染 DPI（默认 180）")
    parser.add_argument("--start-page", type=int, default=1, help="PDF 起始页码（1-based）")
    parser.add_argument("--end-page", type=int, default=None, help="PDF 结束页码")
    parser.add_argument("-r", "--recursive", action="store_true", help="递归扫描子目录")
    parser.add_argument("--save-history", action="store_true", help="将识别结果同步写入 SQLite 历史库")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH, help="自定义 SQLite 历史数据库路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_engines:
        for eng in get_available_engines():
            flag = "READY" if eng["available"] else "MISS "
            print(f"[{flag}] {eng['id']:<14} | {eng['label']} ({eng['status_note']})")
        return 0

    if not args.input:
        parser.error("必须提供 --input 路径（或使用 --list-engines 查看引擎）")

    try:
        rendered, results = run_cli_batch(
            input_path=args.input,
            engine_id=args.engine,
            output_format=args.format,
            min_confidence=args.min_confidence,
            layout=not args.no_layout,
            auto_enhance=args.auto_enhance,
            extract_template=args.extract,
            dpi=args.dpi,
            start_page=args.start_page,
            end_page=args.end_page,
            recursive=args.recursive,
            save_history=args.save_history,
            db_path=args.db_path,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.output:
        out_path = Path(args.output)
        if out_path.parent and str(out_path.parent) not in ("", "."):
            os.makedirs(out_path.parent, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"[OK] 已处理 {len(results)} 项并保存至 {out_path}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
