"""统计分析（成员 A）：六个页签，对应分析项目 A1~A6，见需求和开发文档 5.1 节。

分析函数在 src/analysis，画图函数在 src/viz。这里只负责筛选条件、调用它们并把结果显示出来。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats as scipy_stats

from src.analysis import statistics as stats
from src.data import access
from src.ui import common
from src.viz import plotly_charts as charts

common.enter_through_app()
st.set_page_config(page_title="统计分析", page_icon="📊", layout="wide")
common.guard_database()
st.title("统计分析")
st.caption("从评分、类型、年代、豆瓣榜单、热度与评分、用户行为六个方面分析电影数据。每个页签都有图表和数据表，数据表可以导出 Excel。")

ratings, movies = common.load_ratings(), common.load_movies()
genres, douban = common.load_movie_genres(), common.load_douban_movies()
genre_dict = common.load_genre_dict()

# ---------- 筛选条件：点击按钮后才生效 ----------
years = movies["year"].dropna().astype(int)
with st.sidebar:
    st.header("筛选条件")
    year_from, year_to = st.slider(
        "年份区间", int(years.min()), int(years.max()), (int(years.min()), int(years.max()))
    )
    genre_choices = [("全部", "全部类型")] + common.genre_options("movielens")
    genre_choice = st.selectbox("类型", genre_choices, format_func=lambda option: option[1])
    applied = common.apply_button(
        "statistics", {"year_from": year_from, "year_to": year_to, "genre": genre_choice[0]}
    )
    st.caption("年份区间对「类型分析」生效，类型对「年代分析」生效。")

in_years = movies[(movies["year"] >= applied["year_from"]) & (movies["year"] <= applied["year_to"])]
if applied["genre"] == "全部":
    of_genre = movies
else:
    of_genre = movies[movies["movie_id"].isin(genres.loc[genres["genre"] == applied["genre"], "movie_id"])]

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["评分分布", "类型分析", "年代分析", "豆瓣 Top250 分析", "热度与评分", "用户行为"]
)

# ---------- A1 评分分布 ----------
with tab1:
    distribution = stats.rating_distribution(ratings)
    summary = stats.rating_summary(ratings)
    cards = [("平均分", summary["mean"]), ("中位数", summary["median"]), ("标准差", summary["std"])]
    for column, (label, value) in zip(st.columns(3), cards):
        column.metric(label, f"{value:.2f}", border=True)
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(
            charts.bar_chart(
                distribution, "rating", "count", "各评分值的数量", "评分", "评分条数",
                text_format="{:,}", x_tick_format=".1f",
            ),
            width="stretch",
        )
    with right:
        st.plotly_chart(charts.pie_chart(distribution, "rating", "count", "各评分值的占比"), width="stretch")
    top = distribution.sort_values("count", ascending=False).iloc[0]
    st.caption(
        f"共 {len(ratings):,} 条评分，取值从 0.5 到 5.0，步长 0.5。"
        f"{top['rating']:.1f} 分最多，有 {int(top['count']):,} 条，占 {top['share']:.1%}；"
        f"4 分及以上的评分占 {distribution.loc[distribution['rating'] >= 4.0, 'count'].sum() / len(ratings):.1%}。"
    )
    common.show_table(distribution, "a1", "A1_评分分布统计.xlsx")

# ---------- A2 电影类型分析（年份区间生效）----------
with tab2:
    table = stats.genre_summary(in_years, genres, ratings)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            charts.bar_chart(
                table, "genre_zh", "movie_count", "各类型的电影数量", "类型", "电影数量",
                text_format="{:,}", hover_columns=[("mean_rating", "平均评分", ".2f"), ("rating_count", "评分数", ",")],
            ),
            width="stretch",
        )
    with right:
        st.plotly_chart(
            charts.bar_chart(
                table, "genre_zh", "mean_rating", "各类型的平均评分", "类型", "平均评分",
                text_format="{:.2f}", y_tick_format=".2f",
                hover_columns=[("movie_count", "电影数量", ","), ("rating_count", "评分数", ",")],
            ),
            width="stretch",
        )
    best = table.iloc[0]
    total = in_years["movie_id"].nunique()
    st.caption(
        f"电影最多的是{best['genre_zh']}，共 {int(best['movie_count']):,} 部，占这 {total:,} 部电影的 {best['movie_count'] / total:.1%}。"
        f"一部电影可以属于多个类型，所以各类型的电影数量之和大于电影总数。"
        f"平均评分是先算每部电影的平均分再取平均，每部电影只算一次。当前年份区间：{applied['year_from']}—{applied['year_to']} 年。"
    )
    common.show_table(table.drop(columns=["genre"]), "a2", "A2_电影类型分析统计.xlsx")

# ---------- A3 年代分析（类型筛选生效）----------
with tab3:
    by_year = stats.year_summary(of_genre, ratings, "year")
    by_decade = stats.year_summary(of_genre, ratings, "decade")
    enough = st.checkbox("只显示电影数量达到 20 部的年份（早期年份电影很少，平均分波动大）", value=True)
    st.plotly_chart(
        charts.bar_line_chart(
            by_year[by_year["movie_count"] >= 20] if enough else by_year, "period", "movie_count", "mean_rating",
            "每年上映的电影数量和平均评分", "年份", "电影数量", "平均评分",
        ),
        width="stretch",
    )
    left, right = st.columns([2, 3])
    with left:
        st.plotly_chart(
            charts.bar_chart(
                by_decade, "period", "mean_rating", "每个年代的平均评分", "年代", "平均评分",
                text_format="{:.2f}", y_tick_format=".2f", hover_columns=[("movie_count", "电影数量", ",")],
            ),
            width="stretch",
        )
    with right:
        st.markdown("**按年代汇总**")
        st.dataframe(common.display_table(by_decade), hide_index=True, width="stretch")
    busiest = by_year.loc[by_year["movie_count"].idxmax()]
    st.caption(
        f"上映电影最多的年份是 {int(busiest['period'])} 年，有 {int(busiest['movie_count'])} 部。"
        f"没有年份的电影不参与统计。" + ("" if applied["genre"] == "全部" else f" 当前只统计类型为 {applied['genre']} 的电影。")
    )
    if st.button("导出 Excel", key="a3_export"):
        path = access.export_excel_sheets(
            {"按年": common.display_table(by_year), "按年代": common.display_table(by_decade)}, "A3_年代分析统计.xlsx"
        )
        st.download_button("下载 A3_年代分析统计.xlsx", data=path.read_bytes(), file_name=path.name,
                           mime=common.XLSX_MIME, key="a3_download")

# ---------- A4 豆瓣 Top250 排名分析 ----------
with tab4:
    dimension = st.radio("统计维度", ["导演", "主演", "国家", "类型", "年代"], horizontal=True, label_visibility="collapsed")
    field = {"导演": "director", "主演": "cast", "国家": "country", "类型": "genre", "年代": "decade"}[dimension]
    table = stats.douban_summary(douban, field)
    if field == "decade":
        shown, title = table.sort_values("name"), "豆瓣 Top250 中各个年代的电影数量"
    else:
        shown = table.head(10)
        title = {"director": "上榜电影最多的十位导演", "cast": "上榜电影最多的十位主演",
                 "country": "上榜电影最多的十个国家", "genre": "电影数量最多的十种类型"}[field]
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(
            charts.bar_chart(shown, "name", "count", title, "数量（部）", dimension, horizontal=True,
                             hover_columns=[("mean_rating", "平均评分", ".2f")]),
            width="stretch",
        )
    with right:
        st.markdown("**各维度的统计（按数量排序）**")
        st.dataframe(common.display_table(table.head(15)), hide_index=True, width="stretch")
    top_name = table.iloc[0]
    st.caption(
        f"按{dimension}统计时，多部电影的字段先拆开再计数，一部电影在这个维度上有几个值就计数几次。"
        f"数量最多的是{top_name['name']}，有 {int(top_name['count'])} 部，平均评分 {top_name['mean_rating']:.2f}。"
        + ("主演只统计页面上名字完整的记录，被页面截断的名字已经丢弃，这是数据的一个局限。" if field == "cast" else "")
    )
    common.show_table(table, "a4", f"A4_豆瓣Top250按{dimension}统计.xlsx", title=f"按{dimension}统计")

    with st.expander("两个数据源的对比（选做）"):
        match = common.load_movie_match()
        counts = ratings.groupby("movie_id")["rating"].agg(rating_count="size", mean_rating="mean").reset_index()
        merged = match.merge(counts, on="movie_id").rename(columns={"douban_rating": "douban_mean"})
        left, right = st.columns([3, 2])
        with left:
            st.plotly_chart(
                charts.scatter_chart(merged, "mean_rating", "douban_mean", "匹配成功的电影：两个数据源的平均分对比",
                                     "MovieLens 平均分", "豆瓣评分", hover_name="douban_title"),
                width="stretch",
            )
        with right:
            pearson = float(np.corrcoef(merged["mean_rating"], merged["douban_mean"])[0, 1])
            spearman = float(scipy_stats.spearmanr(merged["mean_rating"], merged["douban_mean"]).statistic)
            st.write(
                f"两张电影表匹配成功的 {len(merged)} 部电影，两个数据源平均分的 Pearson 相关系数是 **{pearson:.3f}**，"
                f"Spearman 等级相关系数是 **{spearman:.3f}**。"
            )
            st.write(
                f"MovieLens 平均分的中位数是 {merged['mean_rating'].median():.2f}，豆瓣评分的中位数是 {merged['douban_mean'].median():.1f}。"
                f"两个网站的用户和评分尺度不同，绝对分数不能直接比较，看相对高低更合适。"
            )
        ml_genre = stats.genre_summary(movies, genres, ratings)
        douban_genre = stats.douban_summary(douban, "genre")
        common_names = sorted(set(ml_genre["genre_zh"]) & set(douban_genre["name"]))  # 只比较两个数据源都有的类型
        compare = (
            pd.DataFrame({"类型": common_names})
            .merge(ml_genre.rename(columns={"genre_zh": "类型", "mean_rating": "MovieLens"})[["类型", "MovieLens"]], on="类型")
            .merge(douban_genre.rename(columns={"name": "类型", "mean_rating": "豆瓣"})[["类型", "豆瓣"]], on="类型")
        )
        long = compare.melt(id_vars="类型", var_name="数据源", value_name="平均评分")
        st.plotly_chart(
            charts.bar_chart(long, "类型", "平均评分", f"两个数据源都有的 {len(common_names)} 种类型：平均评分对比",
                             "类型", "平均评分", color="数据源", value_format=".2f", y_tick_format=".2f"),
            width="stretch",
        )
        if st.button("导出 Excel", key="s3_export"):
            path = access.export_excel_sheets(
                {"匹配电影的评分": common.display_table(merged.drop(columns=["movie_id"])),
                 "类型平均分对比": common.display_table(compare)},
                "两个数据源的对比.xlsx",
            )
            st.download_button("下载 两个数据源的对比.xlsx", data=path.read_bytes(), file_name=path.name,
                               mime=common.XLSX_MIME, key="s3_download")

# ---------- A5 热度与评分的相关性 ----------
with tab5:
    source_label = st.radio("数据源", ["MovieLens（评分人数）", "豆瓣 Top250（评价人数）"], horizontal=True,
                            label_visibility="collapsed")
    source = "movielens" if source_label.startswith("MovieLens") else "douban"
    result = stats.votes_rating_correlation(source)
    x_title = "评分人数" if source == "movielens" else "评价人数"
    st.plotly_chart(
        charts.scatter_chart(result["scatter"], "votes", "rating", f"{x_title}与评分的关系（横轴为对数刻度）",
                             x_title, "评分", hover_name="title", log_x=True),
        width="stretch",
    )
    coeffs = result["coeffs"].iloc[0]
    cards = [("Pearson 相关系数（人数取对数）", coeffs["pearson"]), ("Pearson 相关系数（原始人数）", coeffs["pearson_raw"]),
             ("Spearman 等级相关系数", coeffs["spearman"])]
    for column, (label, value) in zip(st.columns(3), cards):
        column.metric(label, f"{value:.3f}", border=True)
    strength = "很弱" if abs(coeffs["pearson"]) < 0.2 else ("较弱" if abs(coeffs["pearson"]) < 0.4 else "较强")
    st.caption(
        f"每个点是一部电影，共 {int(coeffs['n']):,} 部。{x_title}与评分的 Pearson 相关系数是 {coeffs['pearson']:.3f}，"
        f"相关性{strength}；Spearman 等级相关系数是 {coeffs['spearman']:.3f}。"
        f"也就是说，评分（评价）人数多的电影并不一定评分更高。散点图的横轴取了对数，所以 Pearson 相关系数按对数计算，与图一致。"
    )
    common.show_table(result["coeffs"], "a5", f"A5_相关系数_{'MovieLens' if source == 'movielens' else '豆瓣'}.xlsx")

# ---------- A6 用户评分行为 ----------
with tab6:
    behavior = stats.user_behavior(ratings)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            charts.histogram(behavior["count"]["count"], "每人评分数的分布", "评分数", "用户数", bin_size=20, bin_start=20),
            width="stretch",
        )
    with right:
        st.plotly_chart(
            charts.histogram(behavior["mean"]["mean_rating"], "各用户平均分的分布", "用户平均分", "用户数",
                             bin_size=0.25, bin_start=0.5, tick_format=".2f"),
            width="stretch",
        )
    st.plotly_chart(
        charts.line_chart(behavior["monthly"], "month", "count", "按年月的评分数量", "年月", "评分数量", markers=False),
        width="stretch",
    )
    counts = behavior["count"]["count"]
    means = behavior["mean"]["mean_rating"]
    monthly = behavior["monthly"]
    busiest = monthly.loc[monthly["count"].idxmax()]
    st.caption(
        f"共 {len(counts)} 位用户，每人至少有 {int(counts.min())} 条评分，中位数是 {int(counts.median())} 条，最多的一位有 "
        f"{int(counts.max())} 条。各用户的平均分集中在 {means.quantile(0.25):.2f} 到 {means.quantile(0.75):.2f} 之间（四分位距），"
        f"打分偏严和偏宽的用户差别很大。评分数量最多的月份是 {busiest['month']}，有 {int(busiest['count']):,} 条。"
    )
    if st.button("导出 Excel", key="a6_export"):
        path = access.export_excel_sheets(
            {"每人评分数": common.display_table(behavior["count"]), "各用户平均分": common.display_table(behavior["mean"]),
             "按年月的评分数量": common.display_table(monthly)},
            "A6_用户评分行为统计.xlsx",
        )
        st.download_button("下载 A6_用户评分行为统计.xlsx", data=path.read_bytes(), file_name=path.name,
                           mime=common.XLSX_MIME, key="a6_download")
