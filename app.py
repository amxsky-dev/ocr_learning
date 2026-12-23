"""OCR 识别系统与算法演进实验室统一入口。"""

import streamlit as st

from utils.ui_theme import inject_theme, render_sidebar_brand

st.set_page_config(
    page_title="OCR 识别系统",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
render_sidebar_brand("OCR 识别系统", "文档解析 · 模型评测 · 算法实验")

st.sidebar.markdown('<div class="ocr-nav-label">工作区</div>', unsafe_allow_html=True)
mode = st.sidebar.radio(
    "工作区",
    ["OCR 识别系统", "算法演进实验室 (V1–V5)"],
    index=0,
    key="nav_mode",
    label_visibility="collapsed",
)

if mode == "OCR 识别系统":
    st.sidebar.markdown('<div class="ocr-nav-label">功能模块</div>', unsafe_allow_html=True)
    system_pages = [
        "识别工作台",
        "多模型横向评测",
        "历史记录管理",
    ]
    selection = st.sidebar.radio(
        "功能模块",
        system_pages,
        index=0,
        key="nav_sys",
        label_visibility="collapsed",
    )
    st.sidebar.divider()

    if selection == "识别工作台":
        from pages.ocr_workbench import render_workbench_ui

        render_workbench_ui()
    elif selection == "多模型横向评测":
        from pages.model_benchmark import render_benchmark_ui

        render_benchmark_ui()
    elif selection == "历史记录管理":
        from pages.history_manager import render_history_ui

        render_history_ui()
else:
    st.sidebar.markdown('<div class="ocr-nav-label">算法代际</div>', unsafe_allow_html=True)
    lab_pages = [
        "V1 传统切分 + CNN",
        "V2 CRNN + CTC",
        "V3 Seq2Seq + Attention",
        "V4 Transformer + STN 联合",
        "V5 ViT-OCR / TrOCR",
    ]
    selection = st.sidebar.radio(
        "算法代际",
        lab_pages,
        index=0,
        key="nav_lab",
        label_visibility="collapsed",
    )
    st.sidebar.divider()

    if selection == "V1 传统切分 + CNN":
        from pages.v1_traditional import render_v1_ui

        render_v1_ui()
    elif selection == "V2 CRNN + CTC":
        from pages.v2_crnn_ctc import render_v2_ui

        render_v2_ui()
    elif selection == "V3 Seq2Seq + Attention":
        from pages.v3_seq2seq_attn import render_v3_ui

        render_v3_ui()
    elif selection == "V4 Transformer + STN 联合":
        from pages.v4_transformer_joint import render_v4_ui

        render_v4_ui()
    elif selection == "V5 ViT-OCR / TrOCR":
        from pages.v5_vit_ocr import render_v5_ui

        render_v5_ui()
