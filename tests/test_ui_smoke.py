"""基于 Streamlit AppTest 的全系统页面无头冒烟测试与零图标/零弃用参数校验。"""

import pathlib
import re
from streamlit.testing.v1 import AppTest

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT_DIR / "app.py")
EMOJI_PATTERN = re.compile(r"[\U0001F000-\U0001FFFF\u2600-\u27BF\u2300-\u23FF\u2B00-\u2BFF\uFE0F\u2205]")


def test_no_emoji_icons_or_deprecated_args_in_web_ui_and_readme():
    """确保 Web 入口、所有页面模块、主题与 README.md 不含表情图标、icon= 参数及已弃用参数。"""
    targets = [ROOT_DIR / "app.py", ROOT_DIR / "README.md", ROOT_DIR / "utils/ui_theme.py"] + sorted(
        (ROOT_DIR / "pages").glob("*.py")
    )
    emoji_hits = {}
    deprecated_hits = []

    for path in targets:
        text = path.read_text(encoding="utf-8")
        hits = sorted(set(EMOJI_PATTERN.findall(text)))
        if hits:
            emoji_hits[str(path)] = hits
        if path.suffix == ".py" and path.name != "ui_theme.py":
            if "use_container_width" in text:
                deprecated_hits.append(f"{path}: use_container_width")
            if re.search(r"\bicon\s*=|\bpage_icon\s*=", text):
                deprecated_hits.append(f"{path}: icon/page_icon")

    assert not emoji_hits, f"检测到未清理的图标符号: {emoji_hits}"
    assert not deprecated_hits, f"检测到弃用参数或原生 icon 参数: {deprecated_hits}"


def test_workbench_demo_ocr_end_to_end():
    """验证默认进入工作台、加载样张、识别输出及清空状态流程。"""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception, f"默认页面启动异常: {at.exception}"

    at.button(key="wb_load_demo").click().run()
    assert not at.exception

    at.checkbox(key="wb_autosave").set_value(False).run()
    at.button(key="wb_run_btn").click().run()
    assert not at.exception, f"工作台识别流程异常: {at.exception}"

    assert len(at.text_area) >= 1
    assert "OCR" in at.text_area[0].value or "2026" in at.text_area[0].value

    at.button(key="wb_clear_btn").click().run()
    assert not at.exception


def test_benchmark_and_history_pages_render():
    """验证多模型评测页与历史管理页切换渲染无异常。"""
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()

    at.sidebar.radio(key="nav_sys").set_value("多模型横向评测").run()
    assert not at.exception, f"评测页渲染异常: {at.exception}"
    at.radio(key="bm_src_mode").set_value("使用内置基准样本").run()
    at.button(key="bm_run").click().run()
    assert not at.exception, f"单图对比运行异常: {at.exception}"

    at.sidebar.radio(key="nav_sys").set_value("历史记录管理").run()
    assert not at.exception, f"历史页渲染异常: {at.exception}"


def test_algorithm_lab_v1_to_v5_pages_render():
    """验证算法演进实验室 V1–V5 各页面切换加载无异常。"""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()

    at.sidebar.radio(key="nav_mode").set_value("算法演进实验室 (V1–V5)").run()
    assert not at.exception

    lab_pages = [
        "V1 传统切分 + CNN",
        "V2 CRNN + CTC",
        "V3 Seq2Seq + Attention",
        "V4 Transformer + STN 联合",
        "V5 ViT-OCR / TrOCR",
    ]
    for label in lab_pages:
        at.sidebar.radio(key="nav_lab").set_value(label).run()
        assert not at.exception, f"实验室页面 {label} 渲染异常: {at.exception}"
