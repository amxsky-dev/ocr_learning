"""多模型横向评测页面：支持单图对比与 6 类退化场景自动化批量基准套件。"""

import os
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import seaborn as sns
import streamlit as st

from core.benchmark_suite import generate_challenge_suite, run_challenge_suite
from core.engines import get_available_engines, run_benchmark
from core.exporter import export_json, export_markdown
from core.schemas import compute_cer_metrics
from utils.image_processing import apply_system_preprocess, draw_ocr_boxes, load_system_font
from utils.ui_theme import apply_chart_style, render_page_header, render_section_head, render_status_banner


def _make_preset_benchmark_image(preset: str) -> tuple[Image.Image, str]:
    """生成内置对比测试样本及其参考真值 (Ground Truth)。"""
    font, _ = load_system_font(42, prefer_cjk=True)

    if preset == "纯数字序列 (V1–V5 与 RapidOCR)":
        gt = "20260815"
        img = Image.new("RGB", (360, 96), color=(255, 255, 255))
        ImageDraw.Draw(img).text((28, 22), gt, fill=(15, 15, 15), font=font)
        return img, gt

    if preset == "日期编号格式 (V3–V5 与 RapidOCR)":
        gt = "2026-03"
        img = Image.new("RGB", (340, 96), color=(255, 255, 255))
        ImageDraw.Draw(img).text((32, 22), gt, fill=(15, 15, 15), font=font)
        return img, gt

    gt = "OCR 评测样本 2026"
    img = Image.new("RGB", (540, 110), color=(255, 255, 255))
    ImageDraw.Draw(img).text((28, 28), gt, fill=(15, 15, 15), font=font)
    return img, gt


def _render_single_image_benchmark(selected_ids: list[str], use_skew: bool, use_enhance: bool) -> None:
    col_in, col_gt = st.columns([1.2, 1])
    target_img = None
    source_name = "benchmark.png"
    default_gt = ""

    with col_in:
        src_mode = st.radio("样本来源", ["上传自定义图片", "使用内置基准样本"], horizontal=True, key="bm_src_mode")
        if src_mode == "上传自定义图片":
            up = st.file_uploader("上传待评测图片", type=["png", "jpg", "jpeg", "bmp", "webp"], key="bm_uploader")
            if up is not None:
                target_img = Image.open(up).convert("RGB")
                source_name = up.name
        else:
            preset = st.selectbox(
                "基准场景",
                [
                    "纯数字序列 (V1–V5 与 RapidOCR)",
                    "日期编号格式 (V3–V5 与 RapidOCR)",
                    "中英文混合文本 (通用引擎)",
                ],
                key="bm_preset",
            )
            target_img, default_gt = _make_preset_benchmark_image(preset)
            source_name = f"preset_{preset[:4]}.png"

    with col_gt:
        gt_text = st.text_input(
            "参考真值 Ground Truth（可选，用于计算 1 - CER 字符准确率）",
            value=default_gt,
            placeholder="例如：2026-03",
            key="bm_gt_input",
        )
        if target_img is not None:
            st.image(target_img, caption=f"样本预览 ({target_img.size[0]}×{target_img.size[1]})", width="stretch")

    if target_img is None:
        render_status_banner("info", "上传自定义图片或切换至「使用内置基准样本」开始评测。")
        return

    b_col, info_col = st.columns([1.4, 4.6], vertical_alignment="center")
    if b_col.button("运行单图对比", type="primary", width="stretch", key="bm_run"):
        proc_img, _ = apply_system_preprocess(target_img, skew_correction=use_skew, enhance_contrast=use_enhance)
        with st.spinner(f"正在运行 {len(selected_ids)} 个引擎..."):
            results = run_benchmark(proc_img, selected_ids, source_name=source_name)
        st.session_state["bm_last"] = {"results": results, "image": proc_img, "gt": gt_text.strip()}
    info_col.caption(f"已选 {len(selected_ids)} 个引擎，依次顺序推理以保证延迟统计客观。")

    payload = st.session_state.get("bm_last")
    if not payload:
        return

    results = payload["results"]
    proc_img = payload["image"]
    gt_ref = payload["gt"]

    render_section_head("综合对比指标", "按所选引擎依次推理，避免并发争用影响耗时统计。")
    table_rows = []
    for r in results:
        row = {
            "引擎": r.engine,
            "识别文本": r.full_text.replace("\n", " / ") if not r.error else f"[异常] {r.error}",
            "检测框数": len(r.boxes),
            "平均置信度 (%)": round(r.avg_confidence * 100.0, 1),
            "推理耗时 (ms)": round(r.elapsed_ms, 2),
        }
        if gt_ref:
            cer_info = compute_cer_metrics(r.full_text, gt_ref)
            row["编辑距离"] = int(cer_info["edit_distance"])
            row["字符准确率 (%)"] = round(cer_info["char_accuracy"] * 100.0, 1)
        table_rows.append(row)

    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8))
    short_names = [r.engine.split("(")[0].strip() for r in results]
    ax1.barh(short_names, [r.elapsed_ms for r in results], color="#0F5C5C", height=0.55)
    ax1.set_title("推理耗时 (ms)", fontsize=10, pad=10, color="#161616")
    ax1.set_xlabel("毫秒")
    ax1.grid(axis="x", linestyle="--", alpha=0.6)
    ax1.invert_yaxis()

    if gt_ref:
        scores = [compute_cer_metrics(r.full_text, gt_ref)["char_accuracy"] * 100.0 for r in results]
        ax2.barh(short_names, scores, color="#2E6F6F", height=0.55)
        ax2.set_title("字符准确率 1 - CER (%)", fontsize=10, pad=10, color="#161616")
        ax2.set_xlabel("百分比")
    else:
        scores = [r.avg_confidence * 100.0 for r in results]
        ax2.barh(short_names, scores, color="#8A5A44", height=0.55)
        ax2.set_title("平均置信度 (%)", fontsize=10, pad=10, color="#161616")
        ax2.set_xlabel("百分比")
    ax2.set_xlim(0, 105)
    ax2.grid(axis="x", linestyle="--", alpha=0.6)
    ax2.invert_yaxis()

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    render_section_head("各引擎检测与文本输出")
    cols = st.columns(min(2, len(results)))
    for idx, r in enumerate(results):
        with cols[idx % len(cols)]:
            with st.container(border=True):
                st.markdown(f"**{r.engine}**  ·  `{r.elapsed_ms:.1f} ms`  ·  置信度 `{r.avg_confidence * 100:.1f}%`")
                if r.error:
                    st.error(r.error)
                else:
                    vis = draw_ocr_boxes(proc_img, r.boxes, show_index=True, show_conf=True)
                    st.image(vis, width="stretch")
                    st.code(r.full_text or "(无输出)", language="text")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    c_e1, c_e2, _ = st.columns([1.15, 1.35, 3.5])
    c_e1.download_button(
        "导出 JSON",
        data=export_json(results).encode("utf-8"),
        file_name=f"ocr_benchmark_{ts}.json",
        mime="application/json",
        width="stretch",
    )
    c_e2.download_button(
        "导出 Markdown",
        data=export_markdown(results).encode("utf-8"),
        file_name=f"ocr_benchmark_{ts}.md",
        mime="text/markdown",
        width="stretch",
    )


def _render_challenge_suite_benchmark(selected_ids: list[str]) -> None:
    st.caption("测试集涵盖 6 类固定退化样本：干净纯数字、日期编号、7.5° 倾斜畸变、高斯噪点、光照阴影与暗底中英混合。")

    auto_enhance = st.checkbox(
        "启用质量诊断自动预处理（按诊断结果自动触发反色、去阴影、纠偏与锐化）",
        value=True,
        key="bm_suite_auto",
    )

    with st.expander("预览 6 类基准测试样本", expanded=False):
        samples = generate_challenge_suite(seed=42)
        cols = st.columns(3)
        for idx, s in enumerate(samples):
            cols[idx % 3].image(s["image"], caption=f"{s['label']} | 真值: {s['ground_truth']}", width="stretch")

    c_btn, c_note = st.columns([1.6, 4.4], vertical_alignment="center")
    if c_btn.button("运行批量基准评测", type="primary", width="stretch", key="bm_suite_run"):
        with st.spinner(f"正在 6 类场景上评测 {len(selected_ids)} 个引擎..."):
            suite_res = run_challenge_suite(selected_ids, apply_auto_enhance=auto_enhance, seed=42)
        st.session_state["bm_suite_last"] = suite_res
    c_note.caption(f"将对 {len(selected_ids)} 个引擎执行共 {len(selected_ids) * 6} 次评测。")

    suite_res = st.session_state.get("bm_suite_last")
    if not suite_res:
        return

    render_section_head("引擎综合指标汇总", "按平均字符准确率与平均延迟排序。")
    sum_df = pd.DataFrame([
        {
            "引擎": s["engine_label"],
            "平均字符准确率 (%)": s["avg_char_accuracy"],
            "完全匹配率 (%)": s["exact_match_rate"],
            "平均置信度 (%)": s["avg_confidence"],
            "P50 延迟 (ms)": s["p50_ms"],
            "P95 延迟 (ms)": s["p95_ms"],
        }
        for s in suite_res["summary"]
    ])
    st.dataframe(sum_df, width="stretch", hide_index=True)

    render_section_head("场景与引擎字符准确率矩阵 (%)")
    mat = np.array(suite_res["accuracy_matrix"], dtype=float)
    short_engines = [lbl.split("(")[0].strip() for lbl in suite_res["engine_labels"]]
    fig, ax = plt.subplots(figsize=(max(6, len(short_engines) * 1.9), 4.4))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="BuGn",
        vmin=0,
        vmax=100,
        linewidths=0.6,
        linecolor="#EFECE6",
        xticklabels=short_engines,
        yticklabels=suite_res["scenario_labels"],
        ax=ax,
    )
    suffix = "自动预处理" if suite_res["auto_enhance"] else "原始输入"
    ax.set_title(f"字符准确率 1 - CER (%) · {suffix}", fontsize=10, pad=10, color="#161616")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("逐场景预测明细", expanded=False):
        detail_df = pd.DataFrame([
            {
                "场景": r["scenario_label"],
                "引擎": r["engine_label"].split("(")[0].strip(),
                "参考真值": r["ground_truth"],
                "预测文本": r["pred_text"],
                "准确率 (%)": r["char_accuracy"],
                "完全匹配": "是" if r["exact_match"] else "否",
                "耗时 (ms)": r["elapsed_ms"],
            }
            for r in suite_res["records"]
        ])
        st.dataframe(detail_df, width="stretch", hide_index=True)


def render_benchmark_ui() -> None:
    """渲染多引擎横向评测页面。"""
    apply_chart_style()

    engines = get_available_engines()
    ready_engines = [e for e in engines if e["available"]]
    missing_engines = [e for e in engines if not e["available"]]

    render_page_header(
        eyebrow="BENCHMARK",
        title="多模型横向评测",
        description="同图或批量退化场景下对比 RapidOCR 与本地 V1–V5 模型在准确率、置信度与延迟上的表现。",
        meta_items=[("就绪引擎", f"{len(ready_engines)} / {len(engines)}")],
    )

    st.sidebar.markdown('<div class="ocr-nav-label">评测配置</div>', unsafe_allow_html=True)
    default_ids = [e["id"] for e in ready_engines if e["id"] in {"rapidocr", "v1_cnn", "v2_crnn", "v4_joint", "v5_vit"}]
    label_by_id = {e["id"]: e["label"] for e in ready_engines}

    selected_ids = st.sidebar.multiselect(
        "参与评测的引擎",
        options=[e["id"] for e in ready_engines],
        default=default_ids[:4] or [ready_engines[0]["id"]],
        format_func=lambda eid: label_by_id[eid],
        key="bm_engines",
    )

    if missing_engines:
        with st.sidebar.expander("未就绪引擎说明", expanded=False):
            for m in missing_engines:
                st.caption(f"- {m['label']}：{m['status_note']}")

    use_enhance = st.sidebar.checkbox("单图启用 CLAHE 增强", value=False, key="bm_clahe")
    use_skew = st.sidebar.checkbox("单图启用自动纠偏", value=False, key="bm_skew")

    if not selected_ids:
        st.warning("请在左侧至少选择一个识别引擎。")
        return

    t_single, t_suite = st.tabs(["单图即时对比", "六类退化场景批量套件"])
    with t_single:
        _render_single_image_benchmark(selected_ids, use_skew=use_skew, use_enhance=use_enhance)
    with t_suite:
        _render_challenge_suite_benchmark(selected_ids)
