"""OCR 识别工作台：批量图片/PDF 识别、质量诊断、预处理、ROI 裁剪、版面重排、结构化抽取与多格式导出。"""

import os
from datetime import datetime
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import streamlit as st
import torch

from core.engines import get_available_engines, run_ocr
from core.exporter import (
    export_csv,
    export_json,
    export_markdown,
    export_structured_json,
    export_txt,
)
from core.history_store import HistoryStore
from core.pdf_processor import get_pdf_page_count, render_pdf_pages
from core.postprocessor import (
    EXTRACTION_TEMPLATES,
    apply_layout_reconstruction,
    extract_structured_fields,
)
from utils.image_processing import (
    apply_system_preprocess,
    assess_image_quality,
    crop_roi_by_ratio,
    draw_ocr_boxes,
    draw_roi_preview,
    load_system_font,
)
from utils.ui_theme import render_page_header, render_section_head, render_status_banner


def _generate_demo_image() -> Image.Image:
    """生成内置中英文数字混合样张，便于直接测试识别流水线。"""
    img = Image.new("RGB", (760, 260), color=(252, 253, 255))
    draw = ImageDraw.Draw(img)
    font_lg, _ = load_system_font(36, prefer_cjk=True)
    font_sm, _ = load_system_font(26, prefer_cjk=True)

    draw.rectangle([16, 16, 744, 244], outline=(200, 215, 235), width=2)
    draw.text((36, 36), "OCR 文字识别系统 · 测试样张", fill=(20, 35, 65), font=font_lg)
    draw.text((36, 102), "单据编号: OCR-2026-1223  |  金额: 12,850.00", fill=(35, 35, 35), font=font_sm)
    draw.text((36, 152), "Engine: RapidOCR (PP-OCRv4) + PyTorch V1-V5 Lab", fill=(45, 75, 120), font=font_sm)
    draw.text((36, 198), "支持多图批量处理、PDF 逐页解析与五格式结果导出", fill=(55, 55, 55), font=font_sm)
    return img


def _build_export_filename(ext: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"ocr_result_{ts}.{ext}"


def _on_load_demo() -> None:
    st.session_state["wb_demo_active"] = True
    st.session_state.pop("wb_pdf_pages", None)


def _on_clear_workbench() -> None:
    st.session_state.pop("wb_results", None)
    st.session_state.pop("wb_pdf_pages", None)
    st.session_state["wb_demo_active"] = False


def render_workbench_ui() -> None:
    """渲染 OCR 识别工作台主页面。"""
    store = HistoryStore()
    stats = store.get_stats()
    device_label = "CUDA GPU" if torch.cuda.is_available() else "CPU"

    render_page_header(
        eyebrow="WORKBENCH",
        title="OCR 识别工作台",
        description="支持多图批量上传、PDF 逐页渲染、图像增强、自定义 ROI 裁剪、版面同行重排与结构化字段抽取。",
        meta_items=[
            ("推理设备", device_label),
            ("历史记录", f"{stats['total']} 条"),
        ],
    )

    # --- 侧边栏：识别引擎与预处理配置 ---
    st.sidebar.markdown('<div class="ocr-nav-label">识别参数</div>', unsafe_allow_html=True)
    engines = get_available_engines()
    ready_engines = [e for e in engines if e["available"]]
    if not ready_engines:
        st.error("当前无可用 OCR 引擎，请先安装 rapidocr-onnxruntime 或准备本地权重。")
        return

    engine_map = {e["label"]: e for e in ready_engines}
    selected_label = st.sidebar.selectbox("识别引擎", list(engine_map.keys()), index=0, key="wb_engine")
    selected_engine = engine_map[selected_label]
    st.sidebar.caption(selected_engine["description"])

    conf_threshold = st.sidebar.slider("置信度过滤阈值", 0.0, 0.95, 0.50, 0.05, key="wb_conf")
    use_layout = st.sidebar.checkbox("版面同行重排", value=True, key="wb_layout")
    extract_tpl = st.sidebar.selectbox(
        "结构化抽取模板",
        options=list(EXTRACTION_TEMPLATES.keys()),
        format_func=lambda k: EXTRACTION_TEMPLATES[k],
        index=0,
        key="wb_extract_tpl",
    )

    show_index = st.sidebar.checkbox("标注检测框序号", value=True, key="wb_show_idx")
    show_conf = st.sidebar.checkbox("标注框置信度", value=True, key="wb_show_conf")
    auto_save = st.sidebar.checkbox("自动归档至历史库", value=True, key="wb_autosave")
    use_roi = st.sidebar.checkbox("启用 ROI 区域裁剪", value=False, key="wb_use_roi")

    with st.sidebar.expander("图像预处理选项", expanded=False):
        use_auto_invert = st.checkbox("暗底自动反色", value=False, key="wb_invert")
        use_shadow = st.checkbox("文档去阴影", value=False, key="wb_shadow")
        use_skew = st.checkbox("自动倾斜校正 (Hough)", value=False, key="wb_skew")
        use_denoise = st.checkbox("中值滤波降噪", value=False, key="wb_denoise")
        use_clahe = st.checkbox("CLAHE 对比度增强", value=False, key="wb_clahe")
        use_sharpen = st.checkbox("非锐化掩模锐化", value=False, key="wb_sharpen")
        use_binarize = st.checkbox("Otsu 自动二值化", value=False, key="wb_binarize")

    with st.sidebar.expander("REST API 启动命令", expanded=False):
        st.code("uvicorn api.server:app --host 127.0.0.1 --port 8000", language="bash")
        st.caption("接口文档：http://127.0.0.1:8000/docs")

    # --- 输入区：图片批量上传 / PDF 文档上传 ---
    tab_img, tab_pdf = st.tabs(["图片识别（支持批量）", "PDF 文档逐页识别"])
    pending_tasks: list[dict] = []

    with tab_img:
        uploaded_imgs = st.file_uploader(
            "选择或拖入图片文件（支持 PNG / JPG / JPEG / BMP / WEBP 多选）",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
            accept_multiple_files=True,
            key="wb_img_uploader",
        )
        if uploaded_imgs:
            st.session_state["wb_demo_active"] = False
            for f in uploaded_imgs:
                pending_tasks.append({
                    "source_name": f.name,
                    "source_type": "image",
                    "page_num": 1,
                    "image": Image.open(f).convert("RGB"),
                })
        elif st.session_state.get("wb_demo_active"):
            pending_tasks.append({
                "source_name": "demo_ocr_sample.png",
                "source_type": "image",
                "page_num": 1,
                "image": _generate_demo_image(),
            })

    with tab_pdf:
        uploaded_pdf = st.file_uploader("选择或拖入 PDF 文档", type=["pdf"], key="wb_pdf_uploader")
        if uploaded_pdf is not None:
            pdf_bytes = uploaded_pdf.getvalue()
            try:
                total_pages = get_pdf_page_count(pdf_bytes)
                render_status_banner("info", f"已读取 PDF：{uploaded_pdf.name}，共 {total_pages} 页。")
                c_dpi, c_start, c_end, c_act = st.columns([1.6, 1, 1, 1.2], vertical_alignment="bottom")
                pdf_dpi = c_dpi.slider("渲染 DPI", 100, 260, 180, 20, key="wb_pdf_dpi")
                start_page = int(c_start.number_input("起始页码", min_value=1, max_value=total_pages, value=1, key="wb_pdf_s"))
                end_page = int(c_end.number_input("结束页码", min_value=start_page, max_value=total_pages, value=min(total_pages, start_page + 4), key="wb_pdf_e"))
                if c_act.button("渲染所选页面", width="stretch", key="wb_prepare_pdf"):
                    st.session_state["wb_demo_active"] = False
                    with st.spinner(f"正在渲染第 {start_page}–{end_page} 页..."):
                        rendered = render_pdf_pages(pdf_bytes, dpi=pdf_dpi, start_page=start_page, end_page=end_page)
                    st.session_state["wb_pdf_pages"] = [
                        {
                            "source_name": uploaded_pdf.name,
                            "source_type": "pdf",
                            "page_num": pnum,
                            "image": pimg,
                        }
                        for pnum, pimg in rendered
                    ]
                    render_status_banner("ok", f"已完成 {len(rendered)} 页渲染，可点击下方「开始识别」。")
            except Exception as exc:
                st.error(f"PDF 解析失败：{exc}")

        if st.session_state.get("wb_pdf_pages") and not pending_tasks:
            pending_tasks = st.session_state["wb_pdf_pages"]

    # --- 统一对齐操作栏（避免按钮悬空或整屏拉伸） ---
    act_run, act_demo, act_clear, act_meta = st.columns([1.25, 1.15, 0.95, 3.65], vertical_alignment="center")
    run_clicked = act_run.button(
        f"开始识别 ({len(pending_tasks)})" if pending_tasks else "开始识别",
        type="primary",
        disabled=not pending_tasks,
        width="stretch",
        key="wb_run_btn",
    )
    act_demo.button("加载内置样张", width="stretch", key="wb_load_demo", on_click=_on_load_demo)
    act_clear.button("清空当前结果", width="stretch", key="wb_clear_btn", on_click=_on_clear_workbench)

    short_eng = selected_engine["label"].split("(")[0].strip()
    act_meta.caption(f"当前待处理：{len(pending_tasks)} 项  |  引擎：{short_eng}")

    # --- 图像质量自动诊断提示 ---
    if pending_tasks:
        qual = assess_image_quality(pending_tasks[0]["image"])
        summary_txt = (
            f"首图质量评估：{qual['grade']}  |  "
            f"分辨率 {qual['width']}×{qual['height']}  |  "
            f"清晰度 {qual['blur_score']}  |  平均亮度 {qual['mean_brightness']}"
        )
        if qual["recommendations"]:
            render_status_banner("warn", summary_txt + "。建议：" + "；".join(qual["recommendations"]))
        else:
            render_status_banner("ok", summary_txt)

    # --- ROI 裁剪区域配置与实时红框预览 ---
    roi_bounds = (0, 100, 0, 100)
    if pending_tasks and use_roi:
        render_section_head("ROI 裁剪选区", "通过水平与垂直百分比界定识别范围，框外区域自动裁除。")
        sample_img = pending_tasks[0]["image"]
        c_ctrl, c_prev = st.columns([1, 1.4])
        with c_ctrl:
            x_range = st.slider("水平范围 X (%)", 0, 100, (0, 100), key="wb_roi_x")
            y_range = st.slider("垂直范围 Y (%)", 0, 100, (0, 100), key="wb_roi_y")
            roi_bounds = (x_range[0], x_range[1], y_range[0], y_range[1])
            _, crop_box = crop_roi_by_ratio(sample_img, x_range[0], y_range[0], x_range[1], y_range[1])
            st.caption(f"首图像素坐标：x = {crop_box[0]}..{crop_box[2]}, y = {crop_box[1]}..{crop_box[3]}")
        with c_prev:
            preview_img = draw_roi_preview(sample_img, crop_box)
            st.image(preview_img, caption="选区预览", width="stretch")

    # --- 执行批量识别 ---
    if run_clicked and pending_tasks:
        progress = st.progress(0.0)
        status_box = st.empty()
        batch_output = []

        for idx, task in enumerate(pending_tasks):
            label = f"{task['source_name']}" + (f" 第 {task['page_num']} 页" if task["source_type"] == "pdf" else "")
            status_box.info(f"正在处理 ({idx + 1}/{len(pending_tasks)})：{label}")

            raw_img = task["image"]
            work_img = raw_img
            if use_roi:
                work_img, _ = crop_roi_by_ratio(
                    work_img, roi_bounds[0], roi_bounds[2], roi_bounds[1], roi_bounds[3]
                )

            proc_img, proc_meta = apply_system_preprocess(
                work_img,
                skew_correction=use_skew,
                denoise=use_denoise,
                enhance_contrast=use_clahe,
                binarize=use_binarize,
                remove_shadows=use_shadow,
                auto_invert=use_auto_invert,
                sharpen=use_sharpen,
            )

            res = run_ocr(
                proc_img,
                engine_id=selected_engine["id"],
                source_name=task["source_name"],
                source_type=task["source_type"],
                page_num=task["page_num"],
            )

            saved_id = None
            if auto_save and res.error is None:
                saved_id = store.save_record(res, image_pil=proc_img)

            batch_output.append({
                "result": res,
                "raw_image": work_img,
                "proc_image": proc_img,
                "proc_meta": proc_meta,
                "history_id": saved_id,
            })
            progress.progress((idx + 1) / len(pending_tasks))

        status_box.empty()
        st.session_state["wb_results"] = batch_output

    # --- 结果可视化与导出面板 ---
    batch_results = st.session_state.get("wb_results")
    if not batch_results:
        render_status_banner("info", "上传图片或 PDF 文档，或点击「加载内置样张」后开始识别。")
        return

    filtered_results = []
    for item in batch_results:
        item_res = item["result"].filter_by_confidence(conf_threshold)
        if use_layout and item_res.error is None:
            item_res = apply_layout_reconstruction(item_res)
        filtered_results.append(item_res)
    extracted_all = [
        extract_structured_fields(r.full_text, r.boxes, template=extract_tpl)
        for r in filtered_results
    ]
    total_boxes = sum(len(r.boxes) for r in filtered_results)
    total_ms = sum(r.elapsed_ms for r in filtered_results)
    valid_confs = [r.avg_confidence for r in filtered_results if r.boxes]
    mean_conf = sum(valid_confs) / len(valid_confs) if valid_confs else 0.0

    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("处理项数", f"{len(filtered_results)}")
    k2.metric("有效文本块", f"{total_boxes}")
    k3.metric("平均置信度", f"{mean_conf * 100:.1f}%")
    k4.metric("总推理耗时", f"{total_ms:.1f} ms")

    selected_idx = 0
    if len(batch_results) > 1:
        item_labels = [
            f"[{i + 1}] {r.source_name}" + (f" (第 {r.page_num} 页)" if r.source_type == "pdf" else "")
            for i, r in enumerate(filtered_results)
        ]
        selected_idx = st.selectbox("切换查看项", range(len(item_labels)), format_func=lambda i: item_labels[i])

    current_pack = batch_results[selected_idx]
    current_res = filtered_results[selected_idx]

    if current_res.error:
        st.error(f"当前项识别异常：{current_res.error}")
    else:
        col_vis, col_txt = st.columns([1.15, 1])
        with col_vis:
            render_section_head("检测框可视化", f"{current_res.engine} · 共 {len(current_res.boxes)} 处文本区域")
            vis_img = draw_ocr_boxes(
                current_pack["proc_image"],
                current_res.boxes,
                show_index=show_index,
                show_conf=show_conf,
            )
            st.image(vis_img, width="stretch")

            if current_pack["proc_meta"]["steps"]:
                with st.expander("预处理前后对比", expanded=False):
                    c_a, c_b = st.columns(2)
                    c_a.image(current_pack["raw_image"], caption="预处理前", width="stretch")
                    c_b.image(
                        current_pack["proc_image"],
                        caption="预处理后：" + " / ".join(current_pack["proc_meta"]["steps"]),
                        width="stretch",
                    )

        with col_txt:
            render_section_head("识别文本与结构化输出", "可在线校对、复制或切换模板抽取结构化字段。")
            current_extracted = extracted_all[selected_idx]
            t_text, t_struct, t_detail = st.tabs([
                "识别正文",
                f"结构化抽取 ({len(current_extracted['fields']) + len(current_extracted['key_values'])})",
                f"逐行详情 ({len(current_res.boxes)})",
            ])

            with t_text:
                edited_text = st.text_area(
                    "识别文本（可直接编辑）",
                    value=current_res.full_text,
                    height=240,
                    key=f"wb_edit_{selected_idx}_{conf_threshold:.2f}_{int(use_layout)}",
                )
                with st.expander("纯文本代码块（便于复制）", expanded=False):
                    st.code(edited_text or "(无文本)", language="text")

            with t_struct:
                st.caption(f"抽取模板：{current_extracted['template_label']}")
                if current_extracted["fields"]:
                    f_rows = [
                        {
                            "字段名": f["field"],
                            "抽取结果": f["value"],
                            "类别": f["category"],
                            "校验": ("合法" if f["valid"] is True else "异常" if f["valid"] is False else "-"),
                        }
                        for f in current_extracted["fields"]
                    ]
                    st.dataframe(pd.DataFrame(f_rows), width="stretch", hide_index=True)
                if current_extracted["key_values"]:
                    st.caption("键值对 (Key-Value)")
                    kv_df = pd.DataFrame([{"键": k["key"], "值": k["value"]} for k in current_extracted["key_values"]])
                    st.dataframe(kv_df, width="stretch", hide_index=True)
                if current_extracted["table_rows"]:
                    st.caption("多列表格行还原")
                    tbl_df = pd.DataFrame(current_extracted["table_rows"])
                    tbl_df.columns = [f"列 {i + 1}" for i in range(tbl_df.shape[1])]
                    st.dataframe(tbl_df, width="stretch", hide_index=True)
                if not (current_extracted["fields"] or current_extracted["key_values"] or current_extracted["table_rows"]):
                    st.info("当前文本未命中规则字段，可在左侧切换抽取模板。")

            with t_detail:
                if current_res.boxes:
                    rows = [
                        {
                            "序号": idx + 1,
                            "识别文本": b.text,
                            "置信度": f"{b.confidence * 100:.1f}%",
                            "左上坐标": f"({int(b.box[0][0])}, {int(b.box[0][1])})" if b.box else "-",
                        }
                        for idx, b in enumerate(current_res.boxes)
                    ]
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                else:
                    st.warning("当前置信度阈值下无保留文本块，可调低左侧阈值。")

    # --- 批量 / 全量导出区（统一单行等高按钮组） ---
    render_section_head("导出结果", "选择导出范围后点击对应格式下载。")
    export_scope = st.radio(
        "导出范围",
        ["导出全部批次结果", "仅导出当前查看项"],
        horizontal=True,
        key="wb_export_scope",
    )
    export_items = filtered_results if export_scope == "导出全部批次结果" else [current_res]
    export_extracted = extracted_all if export_scope == "导出全部批次结果" else [extracted_all[selected_idx]]

    c_d1, c_d2, c_d3, c_d4, c_d5 = st.columns(5)
    c_d1.download_button(
        "TXT 文本",
        data=export_txt(export_items).encode("utf-8"),
        file_name=_build_export_filename("txt"),
        mime="text/plain",
        width="stretch",
    )
    c_d2.download_button(
        "JSON 数据",
        data=export_json(export_items).encode("utf-8"),
        file_name=_build_export_filename("json"),
        mime="application/json",
        width="stretch",
    )
    c_d3.download_button(
        "Markdown",
        data=export_markdown(export_items).encode("utf-8"),
        file_name=_build_export_filename("md"),
        mime="text/markdown",
        width="stretch",
    )
    c_d4.download_button(
        "CSV 表格",
        data=export_csv(export_items).encode("utf-8"),
        file_name=_build_export_filename("csv"),
        mime="text/csv",
        width="stretch",
    )
    c_d5.download_button(
        "结构化 JSON",
        data=export_structured_json(export_items, export_extracted).encode("utf-8"),
        file_name=_build_export_filename("structured.json"),
        mime="application/json",
        width="stretch",
    )
