"""OCR 识别系统统一数据结构与评测指标计算。"""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class OCRBox:
    """单个文本检测框及识别结果。"""

    box: list[list[float]]  # 四点多边形坐标 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    text: str
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "box": [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in self.box],
            "text": self.text,
            "confidence": round(float(self.confidence), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OCRBox":
        return cls(
            box=[[float(pt[0]), float(pt[1])] for pt in data.get("box", [])],
            text=str(data.get("text", "")),
            confidence=float(data.get("confidence", 0.0)),
        )


@dataclass
class OCRResult:
    """单张图片或单个 PDF 页面的统一 OCR 识别结果。"""

    engine: str
    source_name: str
    source_type: str = "image"  # "image" 或 "pdf"
    page_num: int = 1
    boxes: list[OCRBox] = field(default_factory=list)
    full_text: str = ""
    avg_confidence: float = 0.0
    elapsed_ms: float = 0.0
    image_width: int = 0
    image_height: int = 0
    error: Optional[str] = None

    def filter_by_confidence(self, min_conf: float) -> "OCRResult":
        """按置信度阈值过滤文本框，不重复执行推理。"""
        filtered = [b for b in self.boxes if b.confidence >= min_conf]
        avg_conf = sum(b.confidence for b in filtered) / len(filtered) if filtered else 0.0
        return OCRResult(
            engine=self.engine,
            source_name=self.source_name,
            source_type=self.source_type,
            page_num=self.page_num,
            boxes=filtered,
            full_text="\n".join(b.text for b in filtered),
            avg_confidence=avg_conf,
            elapsed_ms=self.elapsed_ms,
            image_width=self.image_width,
            image_height=self.image_height,
            error=self.error,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "source_name": self.source_name,
            "source_type": self.source_type,
            "page_num": self.page_num,
            "full_text": self.full_text,
            "avg_confidence": round(float(self.avg_confidence), 4),
            "elapsed_ms": round(float(self.elapsed_ms), 2),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "box_count": len(self.boxes),
            "boxes": [b.to_dict() for b in self.boxes],
            "error": self.error,
        }


def _levenshtein_distance(seq_a: str, seq_b: str) -> int:
    """计算两个字符串的 Levenshtein 编辑距离。"""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev_row = list(range(len(seq_b) + 1))
    for i, ch_a in enumerate(seq_a, start=1):
        curr_row = [i]
        for j, ch_b in enumerate(seq_b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr_row.append(min(curr_row[-1] + 1, prev_row[j] + 1, prev_row[j - 1] + cost))
        prev_row = curr_row
    return prev_row[-1]


def compute_cer_metrics(pred_text: str, ground_truth: str, ignore_whitespace: bool = True) -> dict[str, float]:
    """计算预测文本相对于参考文本的字符错误率 (CER) 与字符准确率。"""
    pred = "".join(pred_text.split()) if ignore_whitespace else pred_text
    ref = "".join(ground_truth.split()) if ignore_whitespace else ground_truth

    if not ref:
        acc = 1.0 if not pred else 0.0
        return {"edit_distance": float(len(pred)), "cer": 0.0 if not pred else 1.0, "char_accuracy": acc}

    dist = _levenshtein_distance(pred, ref)
    cer = dist / len(ref)
    char_accuracy = max(0.0, 1.0 - cer)
    return {
        "edit_distance": float(dist),
        "cer": round(cer, 4),
        "char_accuracy": round(char_accuracy, 4),
    }
