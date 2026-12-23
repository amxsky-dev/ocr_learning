"""基于 SQLite 的本地 OCR 识别历史持久化与检索模块。"""

import base64
import io
import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Optional
from PIL import Image

from core.schemas import OCRBox, OCRResult

DEFAULT_DB_PATH = os.path.join("data", "ocr_history.db")


def make_thumbnail_b64(image_pil: Image.Image, max_side: int = 480, quality: int = 75) -> str:
    """将图片等比压缩为轻量化 JPEG Base64 缩略图，防止数据库体积膨胀。"""
    thumb = image_pil.convert("RGB").copy()
    thumb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    thumb.save(buffer, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode_thumbnail_b64(b64_str: Optional[str]) -> Optional[Image.Image]:
    """从 Base64 字符串还原缩略图 PIL Image。"""
    if not b64_str:
        return None
    raw = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(raw)).convert("RGB")


class HistoryStore:
    """本地 SQLite 识别历史存储管理器。"""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        parent_dir = os.path.dirname(db_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ocr_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    page_num INTEGER NOT NULL DEFAULT 1,
                    engine TEXT NOT NULL,
                    full_text TEXT NOT NULL,
                    avg_confidence REAL NOT NULL DEFAULT 0.0,
                    elapsed_ms REAL NOT NULL DEFAULT 0.0,
                    box_count INTEGER NOT NULL DEFAULT 0,
                    boxes_json TEXT NOT NULL DEFAULT '[]',
                    thumbnail_b64 TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_history_created_at ON ocr_history (created_at DESC)"
            )

    def save_record(self, result: OCRResult, image_pil: Optional[Image.Image] = None) -> int:
        """保存单条 OCR 识别记录，返回自增主键 ID。"""
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        boxes_json = json.dumps([b.to_dict() for b in result.boxes], ensure_ascii=False)
        thumb_b64 = make_thumbnail_b64(image_pil) if image_pil is not None else ""

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO ocr_history (
                    created_at, source_name, source_type, page_num, engine,
                    full_text, avg_confidence, elapsed_ms, box_count, boxes_json, thumbnail_b64
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    result.source_name,
                    result.source_type,
                    result.page_num,
                    result.engine,
                    result.full_text,
                    float(result.avg_confidence),
                    float(result.elapsed_ms),
                    len(result.boxes),
                    boxes_json,
                    thumb_b64,
                ),
            )
            return int(cur.lastrowid)

    def list_records(
        self,
        keyword: str = "",
        engine: str = "",
        source_type: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """按关键词、引擎、来源类型筛选历史记录（按时间倒序）。"""
        clauses = ["1=1"]
        params: list[Any] = []

        if keyword.strip():
            like = f"%{keyword.strip()}%"
            clauses.append("(full_text LIKE ? OR source_name LIKE ?)")
            params.extend([like, like])
        if engine.strip():
            clauses.append("engine = ?")
            params.append(engine.strip())
        if source_type.strip():
            clauses.append("source_type = ?")
            params.append(source_type.strip())

        sql = f"""
            SELECT id, created_at, source_name, source_type, page_num, engine,
                   full_text, avg_confidence, elapsed_ms, box_count
            FROM ocr_history
            WHERE {' AND '.join(clauses)}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_record(self, record_id: int) -> Optional[dict[str, Any]]:
        """获取单条完整记录（含检测框 JSON 与缩略图）。"""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM ocr_history WHERE id = ?", (int(record_id),)).fetchone()
            if row is None:
                return None
            record = dict(row)
            raw_boxes = json.loads(record.get("boxes_json") or "[]")
            record["boxes"] = [OCRBox.from_dict(b) for b in raw_boxes]
            return record

    def to_ocr_result(self, record: dict[str, Any]) -> OCRResult:
        """将历史字典记录还原为 OCRResult，便于二次导出。"""
        boxes = record.get("boxes")
        if boxes is None:
            raw_boxes = json.loads(record.get("boxes_json") or "[]")
            boxes = [OCRBox.from_dict(b) for b in raw_boxes]
        return OCRResult(
            engine=record["engine"],
            source_name=record["source_name"],
            source_type=record["source_type"],
            page_num=int(record["page_num"]),
            boxes=boxes,
            full_text=record["full_text"],
            avg_confidence=float(record["avg_confidence"]),
            elapsed_ms=float(record["elapsed_ms"]),
        )

    def update_record_text(self, record_id: int, new_text: str) -> bool:
        """保存用户人工校对后的文本至指定历史记录。"""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE ocr_history SET full_text = ? WHERE id = ?",
                (new_text, int(record_id)),
            )
            return cur.rowcount > 0

    def delete_record(self, record_id: int) -> bool:
        """删除单条历史记录。"""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM ocr_history WHERE id = ?", (int(record_id),))
            return cur.rowcount > 0

    def clear_all(self) -> int:
        """清空全部历史记录，返回删除条数。"""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM ocr_history")
            return cur.rowcount

    def list_engines(self) -> list[str]:
        """获取历史库中出现过的所有引擎名。"""
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT engine FROM ocr_history ORDER BY engine").fetchall()
            return [r["engine"] for r in rows]

    def get_stats(self) -> dict[str, Any]:
        """获取历史统计概览指标。"""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       COALESCE(AVG(avg_confidence), 0.0) AS avg_conf,
                       COALESCE(AVG(elapsed_ms), 0.0) AS avg_ms,
                       COALESCE(SUM(box_count), 0) AS total_boxes
                FROM ocr_history
                """
            ).fetchone()
            return {
                "total": int(row["total"]),
                "avg_confidence": float(row["avg_conf"]),
                "avg_elapsed_ms": float(row["avg_ms"]),
                "total_boxes": int(row["total_boxes"]),
            }

    def get_analytics(self, recent_limit: int = 100) -> dict[str, Any]:
        """聚合历史库中的引擎使用分布、来源分布与近期延迟趋势数据。"""
        with self._connect() as conn:
            by_engine = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT engine,
                           COUNT(*) AS count,
                           ROUND(AVG(elapsed_ms), 2) AS avg_ms,
                           ROUND(AVG(avg_confidence) * 100.0, 1) AS avg_conf_pct
                    FROM ocr_history
                    GROUP BY engine
                    ORDER BY count DESC
                    """
                ).fetchall()
            ]
            by_source = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT source_type, COUNT(*) AS count
                    FROM ocr_history
                    GROUP BY source_type
                    ORDER BY count DESC
                    """
                ).fetchall()
            ]
            recent = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT id, created_at, engine, elapsed_ms, avg_confidence, box_count
                    FROM ocr_history
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (int(recent_limit),),
                ).fetchall()
            ]
            return {
                "by_engine": by_engine,
                "by_source": by_source,
                "recent": list(reversed(recent)),
            }
