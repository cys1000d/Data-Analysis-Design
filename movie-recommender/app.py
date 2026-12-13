"""界面入口，即首页（成员 B）。

运行：streamlit run app.py，然后在浏览器中打开 http://localhost:8501 。
其余 4 个页面在 pages/ 目录下。文件名用英文，页面的中文标题在下面的 main() 里设置。
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.analysis import statistics  # noqa: E402
from src.ui import common  # noqa: E402
from src.viz import plotly_charts  # noqa: E402

# 页面导览：其余 4 个页面的用途
PAGE_GUIDE = [
    ("数据管理", "更新数据，查看数据质量报告，按条件查询电影并导出 Excel。"),
    ("统计分析", "评分分布、类型分析、年代分析、豆瓣 Top250 排名、热度与评分的相关性、用户评分行为，共六个页签。"),
    ("智能推荐", "给指定用户推荐电影、查找相似电影；也可以自己给电影打分，当即得到推荐。"),
    ("模型评估", "比较四种方法的评分预测误差和三种方法的 Top-N 推荐效果，查看高分电影识别和用户聚类的结果。"),
]


def render_home():
    common.guard_database()
    overview = common.load_overview()

    st.title("电影数据分析与推荐系统")
    st.caption("基于协同过滤的电影数据分析与推荐　|　数据来源：豆瓣电影 Top250 榜单、MovieLens small 评分数据集")

    st.subheader("数据概况")
    cards = [
        ("用户数", overview["user_count"], "MovieLens 中至少有 20 条评分记录的用户"),
        ("电影数", overview["movie_count"], "MovieLens 电影信息表中的电影"),
        ("评分数", overview["rating_count"], "MovieLens 的评分记录，范围 0.5~5.0"),
        ("豆瓣电影数", overview["douban_count"], "豆瓣 Top250 榜单上的电影"),
    ]
    for column, (label, value, help_text) in zip(st.columns(4), cards):
        column.metric(label, f"{value:,}", help=help_text, border=True)

    st.subheader("数据更新")
    if overview["last_update"]:
        text = f"最近一次更新：{overview['last_update']}，结果：**{overview['last_status']}**。{overview['last_message']}"
        if overview["last_status"] == "成功":
            st.success(text)
        else:
            st.error(text)
        st.caption('需要重新采集数据时，请到左侧的"数据管理"页面点击"更新数据"。')
    else:
        st.info("还没有更新记录。请先运行 python scripts/build_database.py 完成初始化。")

    st.subheader("评分分布概览")
    ratings = common.load_ratings()
    distribution = statistics.rating_distribution(ratings)
    figure = plotly_charts.bar_chart(
        distribution, "rating", "count", "MovieLens 各评分值的数量", "评分", "评分条数",
        text_format="{:,}", x_tick_format=".1f",
    )
    st.plotly_chart(figure, width="stretch")
    summary = statistics.rating_summary(ratings)
    st.caption(
        f"全部 {len(ratings):,} 条评分的平均分是 {summary['mean']:.2f}，中位数是 {summary['median']:.1f}，"
        f"标准差是 {summary['std']:.2f}。4 分的评分最多，占 {distribution.loc[distribution['rating'] == 4.0, 'share'].iloc[0]:.1%}。"
    )

    st.subheader("页面导览")
    for name, text in PAGE_GUIDE:
        st.markdown(f"- **{name}**：{text}")


def main():
    st.set_page_config(page_title="电影数据分析与推荐系统", page_icon="🎬", layout="wide")
    pages = [
        st.Page(render_home, title="首页", icon="🏠", default=True),
        st.Page("pages/data_management.py", title="数据管理", icon="🗂️"),
        st.Page("pages/statistics.py", title="统计分析", icon="📊"),
        st.Page("pages/recommendation.py", title="智能推荐", icon="🎯"),
        st.Page("pages/evaluation.py", title="模型评估", icon="📈"),
    ]
    common.run_navigation(pages)


if __name__ == "__main__":
    # 页面脚本被直接运行时也会导入本模块并调用 main()（见 src/ui/common.py 的 enter_through_app），
    # 所以只在作为入口脚本运行时才在这里调用
    main()
