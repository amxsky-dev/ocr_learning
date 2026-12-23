"""基于 PyMuPDF (fitz) 的 PDF 文档解析与逐页图像渲染模块。"""

from typing import Optional
import fitz
from PIL import Image


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """读取 PDF 总页数。"""
    if not pdf_bytes:
        raise ValueError("PDF 文件内容为空")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return len(doc)


def render_pdf_pages(
    pdf_bytes: bytes,
    dpi: int = 180,
    start_page: int = 1,
    end_page: Optional[int] = None,
) -> list[tuple[int, Image.Image]]:
    """
    将指定页码范围的 PDF 渲染为 RGB PIL Image 列表。
    页码采用 1-based 闭区间 [start_page, end_page]。
    """
    if not pdf_bytes:
        raise ValueError("PDF 文件内容为空")

    safe_dpi = max(72, min(int(dpi), 300))
    pages: list[tuple[int, Image.Image]] = []

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        total = len(doc)
        if total == 0:
            return pages

        s_idx = max(1, min(int(start_page), total))
        e_idx = total if end_page is None else max(s_idx, min(int(end_page), total))

        for page_num in range(s_idx, e_idx + 1):
            page = doc[page_num - 1]
            pix = page.get_pixmap(dpi=safe_dpi, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            pages.append((page_num, img))

    return pages
