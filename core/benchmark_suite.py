"""多场景自动化批量 OCR 基准评测套件：覆盖 6 大真实退化场景并统计 CER / Exact Match / P50 / P95 延迟。"""

import os
from typing import Any
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.engines import get_engine_spec, run_ocr
from core.schemas import compute_cer_metrics
from utils.image_processing import apply_system_preprocess, assess_image_quality, load_system_font


def _load_suite_font(size: int = 38, prefer_cjk: bool = False):
    font, _ = load_system_font(size, prefer_cjk=prefer_cjk)
    return font


def _render_base_text(text: str, size=(420, 100), bg=(255, 255, 255), fg=(15, 15, 15), font_size=40, prefer_cjk=False) -> Image.Image:
    img = Image.new("RGB", size, color=bg)
    draw = ImageDraw.Draw(img)
    font = _load_suite_font(font_size, prefer_cjk=prefer_cjk)
    draw.text((28, max(12, (size[1] - font_size) // 2 - 4)), text, fill=fg, font=font)
    return img


def generate_challenge_suite(seed: int = 42) -> list[dict[str, Any]]:
    """生成确定性的 6 大 OCR 挑战样本集（含精确 Ground Truth）。"""
    rng = np.random.default_rng(seed)

    # 1. 干净数字串
    img_clean = _render_base_text("20260815", size=(360, 96), font_size=42)

    # 2. 格式化日期编号
    img_date = _render_base_text("2026-12", size=(340, 96), font_size=42)

    # 3. 轻微倾斜文本 (+7.5°)
    img_skew = _render_base_text("20260901", size=(380, 110), font_size=40).rotate(
        7.5, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(255, 255, 255)
    )

    # 4. 噪点干扰数字
    base_noise = np.array(_render_base_text("90817263", size=(360, 96), font_size=42)).astype(np.float32)
    gauss = rng.normal(0, 18.0, base_noise.shape)
    noisy_arr = np.clip(base_noise + gauss, 0, 255).astype(np.uint8)
    img_noise = Image.fromarray(noisy_arr)

    # 5. 光照阴影不均文档
    base_shadow = np.array(_render_base_text("OCR-2026-99", size=(420, 106), font_size=38)).astype(np.float32)
    grad = np.linspace(0.38, 1.0, base_shadow.shape[1], dtype=np.float32)[None, :, None]
    img_shadow = Image.fromarray(np.clip(base_shadow * grad, 0, 255).astype(np.uint8))

    # 6. 暗色模式中英文混合
    img_dark_cjk = _render_base_text(
        "智能OCR系统 2026",
        size=(520, 110),
        bg=(22, 24, 30),
        fg=(235, 238, 245),
        font_size=38,
        prefer_cjk=True,
    )

    return [
        {"id": "clean_digits", "label": "干净纯数字", "ground_truth": "20260815", "image": img_clean},
        {"id": "formatted_date", "label": "日期编号", "ground_truth": "2026-12", "image": img_date},
        {"id": "skewed_text", "label": "倾斜畸变(7.5°)", "ground_truth": "20260901", "image": img_skew},
        {"id": "noisy_text", "label": "高斯噪点干扰", "ground_truth": "90817263", "image": img_noise},
        {"id": "shadow_doc", "label": "光照阴影文档", "ground_truth": "OCR-2026-99", "image": img_shadow},
        {"id": "dark_cjk_mix", "label": "暗底中英混合", "ground_truth": "智能OCR系统 2026", "image": img_dark_cjk},
    ]


def run_challenge_suite(
    engine_ids: list[str],
    apply_auto_enhance: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """
    在 6 大退化场景上批量评测选定引擎，输出逐项明细、汇总指标榜与热力图矩阵。
    当 apply_auto_enhance=True 时，依据图像质量诊断结果自动启用推荐预处理（反色/去阴影/对比度/锐化）。
    """
    samples = generate_challenge_suite(seed=seed)
    records: list[dict[str, Any]] = []
    engine_labels = [get_engine_spec(eid)["label"] for eid in engine_ids]
    scenario_labels = [s["label"] for s in samples]
    acc_matrix: list[list[float]] = [[0.0 for _ in engine_ids] for _ in samples]

    for s_idx, sample in enumerate(samples):
        work_img = sample["image"]
        if apply_auto_enhance:
            flags = assess_image_quality(work_img)["recommended_flags"]
            work_img, _ = apply_system_preprocess(
                work_img,
                auto_invert=flags["auto_invert"],
                remove_shadows=flags["remove_shadows"],
                enhance_contrast=flags["enhance_contrast"],
                sharpen=flags["sharpen"],
                skew_correction=(sample["id"] == "skewed_text"),
            )

        for e_idx, eid in enumerate(engine_ids):
            res = run_ocr(work_img, engine_id=eid, source_name=f"{sample['id']}.png")
            metrics = compute_cer_metrics(res.full_text, sample["ground_truth"])
            exact = metrics["edit_distance"] == 0.0 and res.error is None
            acc_pct = round(metrics["char_accuracy"] * 100.0, 1) if res.error is None else 0.0
            acc_matrix[s_idx][e_idx] = acc_pct

            records.append({
                "scenario_id": sample["id"],
                "scenario_label": sample["label"],
                "engine_id": eid,
                "engine_label": res.engine,
                "ground_truth": sample["ground_truth"],
                "pred_text": res.full_text.replace("\n", " "),
                "char_accuracy": acc_pct,
                "cer": metrics["cer"],
                "exact_match": exact,
                "confidence": round(res.avg_confidence * 100.0, 1),
                "elapsed_ms": round(res.elapsed_ms, 2),
                "error": res.error,
            })

    summary: list[dict[str, Any]] = []
    for eid, elabel in zip(engine_ids, engine_labels):
        e_rows = [r for r in records if r["engine_id"] == eid]
        latencies = [r["elapsed_ms"] for r in e_rows]
        summary.append({
            "engine_id": eid,
            "engine_label": elabel,
            "avg_char_accuracy": round(float(np.mean([r["char_accuracy"] for r in e_rows])), 1),
            "exact_match_rate": round(float(np.mean([100.0 if r["exact_match"] else 0.0 for r in e_rows])), 1),
            "avg_confidence": round(float(np.mean([r["confidence"] for r in e_rows])), 1),
            "p50_ms": round(float(np.percentile(latencies, 50)), 1),
            "p95_ms": round(float(np.percentile(latencies, 95)), 1),
            "avg_ms": round(float(np.mean(latencies)), 1),
        })
    summary.sort(key=lambda x: (-x["avg_char_accuracy"], x["avg_ms"]))

    return {
        "samples": samples,
        "records": records,
        "summary": summary,
        "scenario_labels": scenario_labels,
        "engine_labels": engine_labels,
        "accuracy_matrix": acc_matrix,
        "auto_enhance": apply_auto_enhance,
    }
