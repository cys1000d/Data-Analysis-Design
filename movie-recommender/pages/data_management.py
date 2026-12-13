"""数据管理（成员 A）：数据更新的状态和日志、数据质量报告、条件查询与导出。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.data import access
from src.data.pipeline import PipelineError, run_pipeline
from src.ui import common

common.enter_through_app()
st.set_page_config(page_title="数据管理", page_icon="🗂️", layout="wide")
common.guard_database()
st.title("数据管理")
st.caption("更新数据，查看数据质量报告，按条件查询电影并导出 Excel。")

TABLE_NAMES = {  # 质量报告里各张表的中文名称
    "rating": "rating（评分表）",
    "movie": "movie（电影表）",
    "movie_genre": "movie_genre（电影-类型明细表）",
    "douban_movie": "douban_movie（豆瓣电影表）",
}
LOG_STEPS = {"爬取豆瓣", "下载 MovieLens", "清洗 MovieLens", "清洗豆瓣", "匹配电影表", "更新完成"}

# ---------- 数据更新 ----------
overview = common.load_overview()
status_column, update_column = st.columns([3, 2])

with status_column:
    st.subheader("数据更新状态")
    if overview["last_update"]:
        text = (
            f"最近一次更新：{overview['last_update']}　结果：**{overview['last_status']}**\n\n{overview['last_message']}"
        )
        if overview["last_status"] == "成功":
            st.success(text)
        else:
            st.error(text)
        logs = access.get_data_log(30)
        logs = logs[logs["step"].isin(LOG_STEPS)].head(8)
        common.show_notes(logs[["created_at", "step", "status", "message"]], title="最近几次更新的日志")
        common.download_excel(logs, "数据更新日志.xlsx", key="data_log_export")

with update_column:
    st.subheader("更新数据")
    force_douban = st.checkbox("强制重新爬取豆瓣 Top250（需要联网）", value=False, help="不勾选时，存档已存在就不联网。")
    force_movielens = st.checkbox("强制重新下载 MovieLens（需要联网）", value=False)
    if st.button("更新数据", type="primary", width="stretch"):
        status = st.status("正在更新数据……", expanded=True)
        try:
            summary = run_pipeline(
                force_douban=force_douban,
                force_movielens=force_movielens,
                progress=lambda message: status.update(label=message),
            )
            for row in summary["logs"].itertuples(index=False):
                status.write(f"[{row.status}] {row.step}：{row.message}")
            status.update(label="更新完成", state="complete", expanded=False)
            common.clear_cache()
            if summary["douban_status"] == "使用存档":
                st.warning("有页面未能联网抓取，已改用本地存档数据。")
            if not summary["ok"]:
                st.error(summary["message"])
            else:
                st.success(f"更新完成，用时 {summary['seconds']:.1f} 秒。")
            st.rerun()  # 重新读取数据，让本页其他部分显示更新后的内容
        except PipelineError as e:
            status.update(label="更新失败", state="error")
            st.error(str(e))
    st.caption("不勾选强制更新时，存档已经存在就不联网；断网状态下也能用存档重建数据库。")

# ---------- 数据质量报告 ----------
st.subheader("数据质量报告")
report, notes = common.load_quality_report()
report = report.assign(table_name=report["table_name"].map(lambda name: TABLE_NAMES.get(name, name)))
common.show_table(report, "quality", None, drop=["note"], title="各张表的清洗情况")  # 各表的说明文字较长，放在下面的列表里
note_column, extra_column = st.columns(2)
with note_column:
    common.show_notes(report[["table_name", "note"]], title="各表的说明")
with extra_column:
    common.show_notes(notes, title="补充说明")
flags = access.get_outlier_flags()
if st.button("导出质量报告 Excel", key="export_quality"):
    sheets = {"各表的清洗情况": common.display_table(report), "补充说明": common.display_table(notes)}
    if len(flags):
        sheets["异常值"] = common.display_table(flags)
    path = access.export_excel_sheets(sheets, "数据质量报告.xlsx")
    st.download_button("下载 数据质量报告.xlsx", data=path.read_bytes(), file_name=path.name, mime=common.XLSX_MIME, key="download_quality")
with st.expander(f"查看被标记的异常值（共 {len(flags)} 条）"):
    if not len(flags):
        st.write("没有被标记的异常值。")
    else:
        movie_titles = common.load_movies().set_index("movie_id")["title"]
        douban_titles = common.load_douban_movies().set_index("douban_id")["title"]
        flags = flags.assign(
            source=flags["source"].map({"movie": "MovieLens 电影", "douban_movie": "豆瓣电影"}),
            field=flags["field"].map({"rating_count": "评分人数", "votes": "评价人数"}),
        )
        titles = [
            movie_titles.get(int(record), "") if source == "MovieLens 电影" else douban_titles.get(str(int(record)), "")
            for source, record in zip(flags["source"], flags["record_id"])
        ]
        flags.insert(1, "title", titles)
        common.show_table(flags, "outliers", "异常值标记.xlsx", drop=["record_id"], title="异常值（只标记，不删除）")
st.caption(
    "异常值用四分位距法标记：小于 Q1 − 1.5×四分位距，或大于 Q3 + 1.5×四分位距。"
    "评分人数和评价人数的分布右偏很长，所以被标记的多是评分人数很多的知名电影，它们是真实数据，只标记不删除。"
)

# ---------- 条件查询 ----------
st.subheader("条件查询")
source_label = st.radio("数据源", ["MovieLens 电影", "豆瓣电影"], horizontal=True, label_visibility="collapsed")
source = "movielens" if source_label == "MovieLens 电影" else "douban"
movies, douban = common.load_movies(), common.load_douban_movies()
years = (movies if source == "movielens" else douban)["year"].dropna().astype(int)
year_min, year_max = int(years.min()), int(years.max())
genre_choices = [("全部", "全部类型")] + common.genre_options(source)

column1, column2, column3 = st.columns(3)
keyword = column1.text_input("片名关键词", placeholder="留空表示不限")
year_from, year_to = column2.slider("年份区间", year_min, year_max, (year_min, year_max))
genre = column3.selectbox("类型", genre_choices, format_func=lambda option: option[1])
country, rating_range, director = "全部", None, ""
if source == "douban":
    column4, column5, column6 = st.columns(3)
    countries = sorted({name for text in douban["country"] for name in str(text).split("/") if name})
    country = column4.selectbox("国家", ["全部"] + countries)
    rating_range = column5.slider("评分区间", float(douban["rating"].min()), float(douban["rating"].max()),
                                  (float(douban["rating"].min()), float(douban["rating"].max())), 0.1)
    director = column6.text_input("导演", placeholder="留空表示不限")

if st.button("查询", type="primary"):
    result = access.search_movies(
        source,
        keyword=keyword or None,
        year_from=year_from,
        year_to=year_to,
        genre=None if genre[0] == "全部" else genre[0],
        country=None if country == "全部" else country,
        rating_min=rating_range[0] if rating_range else None,
        rating_max=rating_range[1] if rating_range else None,
        director=director or None,
    )
    st.session_state["query_result"] = (source, result)

if "query_result" not in st.session_state:
    st.info('设置好条件后点击"查询"。MovieLens 电影可以按片名关键词、年份区间、类型筛选；豆瓣电影还可以按国家、评分区间、导演筛选。')
else:
    result_source, result = st.session_state["query_result"]
    source_name = "MovieLens 电影" if result_source == "movielens" else "豆瓣电影"
    if not len(result):
        st.warning("没有符合条件的电影。请放宽条件后再试。")
    else:
        common.show_table(
            result,
            "query",
            f"{source_name}查询结果.xlsx",
            drop=["clean_title", "cover_url"],
            title=f"{source_name}的查询结果",
        )
