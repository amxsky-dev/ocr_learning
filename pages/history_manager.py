"""本地 SQLite 识别历史记录管理页面：检索、缩略图回看、人工校对保存、批量导出与统计分析。"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core.exporter import export_csv, export_json, export_markdown, export_txt
from core.history_store import HistoryStore, decode_thumbnail_b64
from utils.ui_theme import apply_chart_style, render_page_header, render_section_head, render_status_banner


def _on_save_record(record_id: int, text_key: str) -> None:
    new_text = st.session_state.get(text_key, "")
    if HistoryStore().update_record_text(record_id, new_text):
        st.session_state["his_notice"] = f"记录 #{record_id} 已更新。"


def _on_delete_record(record_id: int) -> None:
    HistoryStore().delete_record(record_id)
    st.session_state["his_notice"] = f"已删除记录 #{record_id}。"


def _on_clear_all_history() -> None:
    removed = HistoryStore().clear_all()
    st.session_state["his_notice"] = f"已清空 {removed} 条记录。"
    st.session_state["his_confirm_clear"] = False


def render_history_ui() -> None:
    """渲染 SQLite 识别历史记录管理与性能分析页面。"""
    apply_chart_style()
    store = HistoryStore()
    stats = store.get_stats()

    render_page_header(
        eyebrow="HISTORY",
        title="历史记录管理",
        description="检索本地归档的识别结果、人工校对并回写文本、按筛选条件二次导出及查看性能统计。",
        meta_items=[("存储路径", store.db_path)],
    )

    notice = st.session_state.pop("his_notice", None)
    if notice:
        render_status_banner("ok", notice)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("历史总记录", f"{stats['total']} 条")
    k2.metric("累计文本块", f"{stats['total_boxes']} 块")
    k3.metric("平均置信度", f"{stats['avg_confidence'] * 100:.1f}%")
    k4.metric("平均推理耗时", f"{stats['avg_elapsed_ms']:.1f} ms")

    t_manage, t_analytics = st.tabs(["历史检索与人工校对", "性能与用量统计"])

    with t_manage:
        c_kw, c_eng, c_src, c_lim = st.columns([2.2, 1.5, 1.0, 0.8], vertical_alignment="bottom")
        keyword = c_kw.text_input("关键词检索（文件名或识别正文）", placeholder="输入关键词...", key="his_kw")
        engine_options = ["全部引擎"] + store.list_engines()
        selected_engine = c_eng.selectbox("按引擎筛选", engine_options, key="his_eng")
        source_filter = c_src.selectbox("来源类型", ["全部", "image", "pdf"], key="his_src")
        limit_n = int(c_lim.selectbox("展示条数", [20, 50, 100, 200], index=1, key="his_lim"))

        records = store.list_records(
            keyword=keyword,
            engine="" if selected_engine == "全部引擎" else selected_engine,
            source_type="" if source_filter == "全部" else source_filter,
            limit=limit_n,
        )

        if not records:
            render_status_banner("info", "暂无符合条件的历史记录。在「识别工作台」执行识别后将自动归档。")
        else:
            rows = [
                {
                    "ID": r["id"],
                    "时间": r["created_at"],
                    "来源": f"{r['source_name']} (P{r['page_num']})" if r["source_type"] == "pdf" else r["source_name"],
                    "类型": r["source_type"].upper(),
                    "引擎": r["engine"],
                    "文本块": r["box_count"],
                    "置信度": f"{r['avg_confidence'] * 100:.1f}%",
                    "耗时 (ms)": round(r["elapsed_ms"], 1),
                    "文本摘要": (r["full_text"].replace("\n", " ")[:48] + "...")
                    if len(r["full_text"]) > 48
                    else r["full_text"].replace("\n", " "),
                }
                for r in records
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            batch_ocr = [store.to_ocr_result(store.get_record(r["id"])) for r in records[:50]]
            with st.expander(f"批量导出当前筛选结果（前 {len(batch_ocr)} 条）", expanded=False):
                b1, b2, b3, b4, _ = st.columns([1, 1, 1, 1, 2])
                b1.download_button("TXT 文本", export_txt(batch_ocr).encode("utf-8"), "history_batch.txt", "text/plain", width="stretch")
                b2.download_button("JSON 数据", export_json(batch_ocr).encode("utf-8"), "history_batch.json", "application/json", width="stretch")
                b3.download_button("Markdown", export_markdown(batch_ocr).encode("utf-8"), "history_batch.md", "text/markdown", width="stretch")
                b4.download_button("CSV 表格", export_csv(batch_ocr).encode("utf-8"), "history_batch.csv", "text/csv", width="stretch")

            render_section_head("详情回看与人工校对", "修改文本后点击保存，将直接更新 SQLite 记录。")
            id_options = [r["id"] for r in records]
            label_map = {
                r["id"]: f"#{r['id']} · {r['created_at']} · {r['source_name']} ({r['engine']})"
                for r in records
            }
            chosen_id = st.selectbox("选择记录", id_options, format_func=lambda i: label_map[i], key="his_pick")
            detail = store.get_record(chosen_id)

            if detail:
                ocr_res = store.to_ocr_result(detail)
                col_img, col_info = st.columns([1, 1.35])
                with col_img:
                    thumb = decode_thumbnail_b64(detail.get("thumbnail_b64"))
                    if thumb is not None:
                        st.image(thumb, caption="归档缩略图", width="stretch")
                    else:
                        render_status_banner("info", "该记录未保存图像缩略图。")

                with col_info:
                    st.caption(
                        f"来源：{detail['source_name']} ({detail['source_type'].upper()}, 第 {detail['page_num']} 页)  |  "
                        f"引擎：{detail['engine']}  |  耗时：{detail['elapsed_ms']:.1f} ms  |  "
                        f"置信度：{detail['avg_confidence'] * 100:.1f}%"
                    )
                    text_key = f"his_txt_{chosen_id}"
                    st.text_area("识别正文", value=detail["full_text"], height=180, key=text_key)

                    c_save, c_del, _ = st.columns([1.2, 1.1, 1.7])
                    c_save.button(
                        "保存校对文本",
                        type="primary",
                        width="stretch",
                        key=f"his_save_{chosen_id}",
                        on_click=_on_save_record,
                        args=(chosen_id, text_key),
                    )
                    c_del.button(
                        "删除记录",
                        type="secondary",
                        width="stretch",
                        key=f"his_del_{chosen_id}",
                        on_click=_on_delete_record,
                        args=(chosen_id,),
                    )

                    d1, d2, d3, d4 = st.columns(4)
                    d1.download_button("TXT", export_txt([ocr_res]).encode("utf-8"), f"history_{chosen_id}.txt", "text/plain", width="stretch")
                    d2.download_button("JSON", export_json([ocr_res]).encode("utf-8"), f"history_{chosen_id}.json", "application/json", width="stretch")
                    d3.download_button("Markdown", export_markdown([ocr_res]).encode("utf-8"), f"history_{chosen_id}.md", "text/markdown", width="stretch")
                    d4.download_button("CSV", export_csv([ocr_res]).encode("utf-8"), f"history_{chosen_id}.csv", "text/csv", width="stretch")

    with t_analytics:
        analytics = store.get_analytics()
        if not analytics["by_engine"]:
            render_status_banner("info", "暂无历史数据，完成识别后将自动生成引擎分布与耗时趋势图。")
        else:
            render_section_head("各引擎调用频次与性能汇总")
            eng_df = pd.DataFrame([
                {
                    "识别引擎": item["engine"],
                    "调用次数": item["count"],
                    "平均耗时 (ms)": item["avg_ms"],
                    "平均置信度 (%)": item["avg_conf_pct"],
                }
                for item in analytics["by_engine"]
            ])
            st.dataframe(eng_df, width="stretch", hide_index=True)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8))
            short_names = [x["engine"].split("(")[0].strip() for x in analytics["by_engine"]]
            ax1.barh(short_names, [x["count"] for x in analytics["by_engine"]], color="#0F5C5C", height=0.55)
            ax1.set_title("各引擎调用次数", fontsize=10, pad=10, color="#161616")
            ax1.set_xlabel("次数")
            ax1.grid(axis="x", linestyle="--", alpha=0.6)
            ax1.invert_yaxis()

            recent = analytics["recent"]
            ax2.plot(range(1, len(recent) + 1), [r["elapsed_ms"] for r in recent], "o-", color="#8A5A44", markersize=4, linewidth=1.6)
            ax2.set_title(f"近期 {len(recent)} 次识别耗时趋势 (ms)", fontsize=10, pad=10, color="#161616")
            ax2.set_xlabel("任务序号")
            ax2.set_ylabel("毫秒")
            ax2.grid(True, linestyle="--", alpha=0.6)

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # --- 侧边栏数据维护 ---
    st.sidebar.markdown('<div class="ocr-nav-label">数据维护</div>', unsafe_allow_html=True)
    confirm_clear = st.sidebar.checkbox("确认清空全部历史记录", value=False, key="his_confirm_clear")
    st.sidebar.button(
        "清空全部历史",
        disabled=not confirm_clear,
        width="stretch",
        key="his_clear_btn",
        on_click=_on_clear_all_history,
    )
