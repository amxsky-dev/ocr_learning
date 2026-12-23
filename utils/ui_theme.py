"""Web 界面统一视觉主题与排版组件（纸墨印刷工程风格，零表情图标与零冗余装饰图标）。"""

import html
from typing import Optional
import matplotlib.pyplot as plt
import streamlit as st

THEME_CSS = """
<style>
:root {
    --ocr-bg: #F7F6F2;
    --ocr-surface: #FFFFFF;
    --ocr-sidebar: #EFECE6;
    --ocr-border: #DDD8CE;
    --ocr-border-strong: #C5BEB0;
    --ocr-ink: #161616;
    --ocr-muted: #57534E;
    --ocr-subtle: #78716C;
    --ocr-accent: #0F5C5C;
    --ocr-accent-hover: #0B4646;
    --ocr-accent-soft: #E8F2F2;
    --ocr-ok-bg: #ECFDF5;
    --ocr-ok-ink: #14532D;
    --ocr-ok-bd: #BBF7D0;
    --ocr-warn-bg: #FEFCE8;
    --ocr-warn-ink: #854D0E;
    --ocr-warn-bd: #FDE68A;
    --ocr-err-bg: #FEF2F2;
    --ocr-err-ink: #991B1B;
    --ocr-err-bd: #FECACA;
    --ocr-font-sans: "Inter", "HarmonyOS Sans SC", "PingFang SC", "Microsoft YaHei", -apple-system, sans-serif;
    --ocr-font-mono: "JetBrains Mono", "Cascadia Mono", "Consolas", monospace;
}

/* 全局画布与文字基线（显式避开 Material 图标字体节点防止乱码） */
html, body, .stApp {
    font-family: var(--ocr-font-sans);
    color: var(--ocr-ink);
    background-color: var(--ocr-bg);
}

[data-testid="stIconMaterial"] {
    font-family: "Material Symbols Rounded", "Material Symbols Outlined" !important;
}

/* 隐藏 Streamlit 冗余装饰元素与原生图标噪音 */
[data-testid="stDecoration"],
[data-testid="stToolbarActions"],
[data-testid="stStatusWidget"],
[data-testid="stHeaderActionElements"],
[data-testid="stAlertDynamicIcon"],
[data-testid="stFileUploaderDropzoneInstructions"] svg,
[data-testid="stFileUploaderDropzoneInstructions"] > div:first-child:has(svg),
[data-testid="stTooltipIcon"],
.stMarkdown h1 a,
.stMarkdown h2 a,
.stMarkdown h3 a,
.stMarkdown h4 a {
    display: none !important;
}

header[data-testid="stHeader"] {
    background-color: rgba(247, 246, 242, 0.88);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--ocr-border);
    height: 2.75rem;
}

.block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1320px;
}

/* 侧边栏：干净石膏灰画板 + 紧凑层级 */
section[data-testid="stSidebar"] {
    background-color: var(--ocr-sidebar);
    border-right: 1px solid var(--ocr-border);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}

.ocr-brand {
    padding: 0 0 0.9rem 0;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid var(--ocr-border);
}

.ocr-brand-kicker {
    font-family: var(--ocr-font-mono);
    font-size: 0.66rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--ocr-accent);
    font-weight: 600;
    margin-bottom: 0.2rem;
}

.ocr-brand-title {
    font-size: 1.12rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ocr-ink);
    line-height: 1.25;
}

.ocr-brand-sub {
    font-size: 0.76rem;
    color: var(--ocr-muted);
    margin-top: 0.2rem;
}

.ocr-nav-label {
    font-family: var(--ocr-font-mono);
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ocr-subtle);
    margin: 0.7rem 0 0.3rem 0;
    font-weight: 600;
}

/* 仅对侧边栏主导航单选组应用平整左侧高亮条样式 */
.st-key-nav_mode div[role="radiogroup"],
.st-key-nav_sys div[role="radiogroup"],
.st-key-nav_lab div[role="radiogroup"] {
    gap: 0.2rem;
}

.st-key-nav_mode div[role="radiogroup"] > label,
.st-key-nav_sys div[role="radiogroup"] > label,
.st-key-nav_lab div[role="radiogroup"] > label {
    background: transparent;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 4px;
    padding: 0.44rem 0.65rem;
    margin: 0 !important;
    width: 100%;
    transition: background-color 140ms ease, border-color 140ms ease;
}

.st-key-nav_mode div[role="radiogroup"] > label:hover,
.st-key-nav_sys div[role="radiogroup"] > label:hover,
.st-key-nav_lab div[role="radiogroup"] > label:hover {
    background-color: rgba(255, 255, 255, 0.6);
}

.st-key-nav_mode div[role="radiogroup"] > label:has(input:checked),
.st-key-nav_sys div[role="radiogroup"] > label:has(input:checked),
.st-key-nav_lab div[role="radiogroup"] > label:has(input:checked) {
    background-color: var(--ocr-surface);
    border-color: var(--ocr-border);
    border-left: 3px solid var(--ocr-accent);
    box-shadow: 0 1px 2px rgba(22, 22, 22, 0.04);
}

.st-key-nav_mode div[role="radiogroup"] > label > div:first-child,
.st-key-nav_sys div[role="radiogroup"] > label > div:first-child,
.st-key-nav_lab div[role="radiogroup"] > label > div:first-child {
    display: none;
}

.st-key-nav_mode div[role="radiogroup"] > label p,
.st-key-nav_sys div[role="radiogroup"] > label p,
.st-key-nav_lab div[role="radiogroup"] > label p {
    font-size: 0.86rem;
    font-weight: 500;
    color: var(--ocr-ink);
    margin: 0;
}

.st-key-nav_mode div[role="radiogroup"] > label:has(input:checked) p,
.st-key-nav_sys div[role="radiogroup"] > label:has(input:checked) p,
.st-key-nav_lab div[role="radiogroup"] > label:has(input:checked) p {
    font-weight: 600;
    color: var(--ocr-accent);
}

/* 页面主抬头 */
.ocr-page-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    padding-bottom: 0.95rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid var(--ocr-border);
}

.ocr-page-eyebrow {
    font-family: var(--ocr-font-mono);
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ocr-accent);
    font-weight: 600;
    margin-bottom: 0.22rem;
}

.ocr-page-title {
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--ocr-ink);
    margin: 0;
    line-height: 1.2;
}

.ocr-page-desc {
    font-size: 0.88rem;
    color: var(--ocr-muted);
    margin: 0.35rem 0 0 0;
}

.ocr-meta-group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}

.ocr-meta-pill {
    font-family: var(--ocr-font-mono);
    font-size: 0.74rem;
    color: var(--ocr-muted);
    background-color: var(--ocr-surface);
    border: 1px solid var(--ocr-border);
    border-radius: 4px;
    padding: 0.26rem 0.6rem;
    white-space: nowrap;
}

.ocr-meta-pill strong {
    color: var(--ocr-ink);
    font-weight: 600;
}

/* 二级分节标题 */
.ocr-section-head {
    margin: 1.25rem 0 0.65rem 0;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid var(--ocr-border);
}

.ocr-section-title {
    font-size: 0.98rem;
    font-weight: 650;
    color: var(--ocr-ink);
    letter-spacing: -0.01em;
    margin: 0;
}

.ocr-section-sub {
    font-size: 0.8rem;
    color: var(--ocr-subtle);
    margin: 0.18rem 0 0 0;
}

/* 极简状态条（纯左色带，无任何圆点或图标） */
.ocr-banner {
    padding: 0.68rem 0.9rem;
    border-radius: 5px;
    border: 1px solid var(--ocr-border);
    border-left-width: 3px;
    background-color: var(--ocr-surface);
    margin: 0.6rem 0 0.9rem 0;
    font-size: 0.85rem;
    line-height: 1.5;
}

.ocr-banner-ok {
    background-color: var(--ocr-ok-bg);
    border-color: var(--ocr-ok-bd);
    border-left-color: var(--ocr-ok-ink);
    color: var(--ocr-ok-ink);
}

.ocr-banner-warn {
    background-color: var(--ocr-warn-bg);
    border-color: var(--ocr-warn-bd);
    border-left-color: var(--ocr-warn-ink);
    color: var(--ocr-warn-ink);
}

.ocr-banner-info {
    background-color: var(--ocr-surface);
    border-color: var(--ocr-border);
    border-left-color: var(--ocr-accent);
    color: var(--ocr-ink);
}

/* 统一原生 st.alert 样式，去除沉重感 */
div[data-testid="stAlert"] {
    border-radius: 5px;
    border-width: 1px;
    border-left-width: 3px;
    padding: 0.65rem 0.9rem;
    font-size: 0.85rem;
}

/* 指标卡片 */
div[data-testid="stMetric"] {
    background-color: var(--ocr-surface);
    border: 1px solid var(--ocr-border);
    border-radius: 6px;
    padding: 0.8rem 1rem;
    box-shadow: 0 1px 2px rgba(22, 22, 22, 0.03);
}

div[data-testid="stMetricLabel"] p {
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ocr-subtle) !important;
}

div[data-testid="stMetricValue"] {
    font-family: var(--ocr-font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.4rem !important;
    font-weight: 700 !important;
    color: var(--ocr-ink) !important;
}

/* 按钮体系：精准适配 Streamlit 1.55 stBaseButton-*，严格单行等高不折行 */
div[data-testid="stButton"] button,
div[data-testid="stDownloadButton"] button {
    min-height: 40px !important;
    height: 40px !important;
    padding: 0 0.95rem !important;
    border-radius: 5px !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    line-height: 1 !important;
    white-space: nowrap !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease !important;
}

div[data-testid="stButton"] button p,
div[data-testid="stDownloadButton"] button p {
    white-space: nowrap !important;
    margin: 0 !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
}

div[data-testid="stButton"] button[data-testid="stBaseButton-primary"],
div[data-testid="stButton"] button[kind="primary"] {
    background-color: var(--ocr-accent) !important;
    border: 1px solid var(--ocr-accent) !important;
    color: #FFFFFF !important;
}

div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover,
div[data-testid="stButton"] button[kind="primary"]:hover {
    background-color: var(--ocr-accent-hover) !important;
    border-color: var(--ocr-accent-hover) !important;
}

div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p,
div[data-testid="stButton"] button[kind="primary"] p {
    color: #FFFFFF !important;
}

div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"],
div[data-testid="stButton"] button[kind="secondary"],
div[data-testid="stDownloadButton"] button {
    background-color: var(--ocr-surface) !important;
    border: 1px solid var(--ocr-border-strong) !important;
    color: var(--ocr-ink) !important;
}

div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover,
div[data-testid="stButton"] button[kind="secondary"]:hover,
div[data-testid="stDownloadButton"] button:hover {
    border-color: var(--ocr-accent) !important;
    color: var(--ocr-accent) !important;
    background-color: var(--ocr-accent-soft) !important;
}

div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover p,
div[data-testid="stDownloadButton"] button:hover p {
    color: var(--ocr-accent) !important;
}

div[data-testid="stButton"] button:disabled {
    opacity: 0.45 !important;
    cursor: not-allowed !important;
}

/* 选项卡下划线 */
div[data-testid="stTabs"] button[role="tab"] {
    font-size: 0.86rem;
    font-weight: 500;
    color: var(--ocr-muted);
    padding: 0.5rem 0.85rem;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--ocr-accent);
    font-weight: 650;
}

/* 文件上传区：紧凑单行卡片，隐藏云朵大图标 */
div[data-testid="stFileUploaderDropzone"] {
    background-color: var(--ocr-surface);
    border: 1px dashed var(--ocr-border-strong);
    border-radius: 6px;
    padding: 0.85rem 1.1rem;
}

div[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--ocr-accent);
}

div[data-testid="stFileUploaderDropzone"] button {
    min-height: 34px !important;
    height: 34px !important;
    padding: 0 0.85rem !important;
    border-radius: 4px !important;
    background-color: var(--ocr-bg) !important;
    border: 1px solid var(--ocr-border-strong) !important;
    color: var(--ocr-ink) !important;
    font-size: 0.82rem !important;
    white-space: nowrap !important;
}

/* 折叠面板、容器与表格 */
div[data-testid="stExpander"] {
    background-color: var(--ocr-surface);
    border: 1px solid var(--ocr-border);
    border-radius: 6px;
}

div[data-testid="stExpander"] summary {
    padding: 0.55rem 0.85rem;
}

div[data-testid="stExpander"] summary p {
    font-size: 0.86rem;
    font-weight: 500;
    color: var(--ocr-ink);
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--ocr-surface);
    border-color: var(--ocr-border) !important;
    border-radius: 6px !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--ocr-border);
    border-radius: 6px;
    overflow: hidden;
}

hr {
    border-color: var(--ocr-border) !important;
    margin: 1.1rem 0 !important;
}
</style>
"""


def inject_theme() -> None:
    """注入统一极简工程界面 CSS。"""
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def render_sidebar_brand(title: str = "OCR 识别系统", subtitle: str = "文档解析 · 模型评测 · 算法实验") -> None:
    """在侧边栏顶部渲染克制的品牌区。"""
    st.sidebar.markdown(
        f"""
        <div class="ocr-brand">
            <div class="ocr-brand-kicker">OPTICAL CHARACTER RECOGNITION</div>
            <div class="ocr-brand-title">{html.escape(title)}</div>
            <div class="ocr-brand-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    eyebrow: str,
    title: str,
    description: str,
    meta_items: Optional[list[tuple[str, str]]] = None,
) -> None:
    """渲染统一的页面主抬头与右侧元数据标签。"""
    meta_html = ""
    if meta_items:
        pills = "".join(
            f'<span class="ocr-meta-pill">{html.escape(k)} <strong>{html.escape(v)}</strong></span>'
            for k, v in meta_items
        )
        meta_html = f'<div class="ocr-meta-group">{pills}</div>'

    st.markdown(
        f"""
        <div class="ocr-page-header">
            <div>
                <div class="ocr-page-eyebrow">{html.escape(eyebrow)}</div>
                <h1 class="ocr-page-title">{html.escape(title)}</h1>
                <p class="ocr-page-desc">{html.escape(description)}</p>
            </div>
            {meta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_head(title: str, subtitle: str = "") -> None:
    """渲染页面内统一的二级分节标题。"""
    sub_html = f'<p class="ocr-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="ocr-section-head">
            <h3 class="ocr-section-title">{html.escape(title)}</h3>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_banner(level: str, text: str) -> None:
    """渲染无图标状态提示条。level 可选: ok / warn / info。"""
    cls = {"ok": "ocr-banner-ok", "warn": "ocr-banner-warn"}.get(level, "ocr-banner-info")
    st.markdown(
        f'<div class="ocr-banner {cls}">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def apply_chart_style() -> None:
    """统一 Matplotlib 图表配色与中文字体，与页面纸墨风格一致。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Zen Hei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.edgecolor"] = "#DDD8CE"
    plt.rcParams["axes.labelcolor"] = "#57534E"
    plt.rcParams["xtick.color"] = "#57534E"
    plt.rcParams["ytick.color"] = "#161616"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["grid.color"] = "#EFECE6"
