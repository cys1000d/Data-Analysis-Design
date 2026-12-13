"""导出说明书用的图片（成员 B）。

用法（在项目目录 movie-recommender/ 下运行）：
    python scripts/export_figures.py

图片是 PNG 格式、300 dpi，图中的文字用中文，保存在 data/output/figures/。
统计图（A1~A6）直接从数据库计算；模型评估的图（B4~B6）读取 scripts/run_evaluation.py 保存的结果，
没有保存的结果时现算一次。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src import config  # noqa: E402
from src.analysis import statistics as stats  # noqa: E402
from src.data import access  # noqa: E402
from src.models import (  # noqa: E402
    ItemCFRecommender,
    MatrixFactorization,
    PopularityRecommender,
    run_classification,
    run_clustering,
    run_rating_prediction_evaluation,
    run_top_n_evaluation,
)
from src.models import store  # noqa: E402
from src.viz import matplotlib_charts as mpl  # noqa: E402

DIMENSIONS = [("director", "导演"), ("cast", "主演"), ("country", "国家"), ("genre", "类型"), ("decade", "年代")]
DIMENSION_TITLES = {
    "director": "上榜电影最多的十位导演", "cast": "上榜电影最多的十位主演",
    "country": "上榜电影最多的十个国家", "genre": "电影数量最多的十种类型", "decade": "豆瓣 Top250 中各个年代的电影数量",
}


def saved(name, params, compute):
    """读取 run_evaluation.py 保存的结果；没有保存过时现算一次。"""
    payload = store.load(name, params)
    return payload if payload is not None else compute()


def export_statistics():
    """A1~A6 的统计图。返回导出的文件路径列表。"""
    ratings, movies = access.get_ratings(), access.get_movies()
    genres, douban = access.get_movie_genres(), access.get_douban_movies()
    paths = []

    # A1 评分分布
    distribution = stats.rating_distribution(ratings)
    fig, (ax1, ax2) = mpl.new_figure(1, 2, figsize=(12, 5))
    mpl.bar(ax1, distribution, "rating", "count", "各评分值的数量", "评分", "评分条数", value_format="{:,}")
    mpl.pie(ax2, distribution, "rating", "count", "各评分值的占比")
    paths.append(mpl.save(fig, "A1_评分分布"))

    # A2 电影类型分析
    table = stats.genre_summary(movies, genres, ratings)
    fig, axes = mpl.new_figure(1, 2, figsize=(14, 6), squeeze=False)
    mpl.bar(axes[0][0], table, "genre_zh", "movie_count", "各类型的电影数量", "类型", "电影数量", value_format="{:,}")
    axes[0][0].tick_params(axis="x", rotation=45)
    mpl.bar(axes[0][1], table, "genre_zh", "mean_rating", "各类型的平均评分", "类型", "平均评分", value_format="{:.2f}")
    axes[0][1].tick_params(axis="x", rotation=45)
    axes[0][1].set_ylim(0, 4.5)
    paths.append(mpl.save(fig, "A2_电影类型分析"))

    # A3 年代分析
    by_year = stats.year_summary(movies, ratings, "year")
    by_decade = stats.year_summary(movies, ratings, "decade")
    fig, (ax1, ax2) = mpl.new_figure(1, 2, figsize=(14, 5.5))
    shown = by_year[by_year["movie_count"] >= 20]
    mpl.bar_line(ax1, shown, "period", "movie_count", "mean_rating",
                 "每年上映的电影数量和平均评分（只含电影数量达到 20 部的年份）", "年份", "电影数量", "平均评分")
    mpl.bar(ax2, by_decade, "period", "mean_rating", "每个年代的平均评分", "年代", "平均评分", value_format="{:.2f}")
    ax2.tick_params(axis="x", rotation=45)
    ax2.set_ylim(0, 4.5)
    paths.append(mpl.save(fig, "A3_年代分析"))

    # A4 豆瓣 Top250 排名分析
    for field, label in DIMENSIONS:
        table = stats.douban_summary(douban, field)
        shown = table.sort_values("name") if field == "decade" else table.head(10)
        fig, ax = mpl.new_figure(figsize=(8, 5.5))
        mpl.bar(ax, shown, "name", "count", DIMENSION_TITLES[field], f"{label}（多值字段已拆开）", "数量（部）",
                horizontal=True, value_format="{:.0f}")
        paths.append(mpl.save(fig, f"A4_豆瓣Top250_{label}"))

    # A5 热度与评分
    for source, label in (("movielens", "MovieLens"), ("douban", "豆瓣")):
        result = stats.votes_rating_correlation(source)
        x_title = "评分人数（对数刻度）" if source == "movielens" else "评价人数（对数刻度）"
        coeffs = result["coeffs"].iloc[0]
        title = f"{label}：人数与评分的关系（Pearson {coeffs['pearson']:.3f}，Spearman {coeffs['spearman']:.3f}）"
        fig, ax = mpl.new_figure(figsize=(8, 5.5))
        mpl.scatter(ax, result["scatter"], "votes", "rating", title, x_title, "评分", log_x=True)
        paths.append(mpl.save(fig, f"A5_热度与评分_{label}"))

    # A6 用户评分行为
    behavior = stats.user_behavior(ratings)
    fig, axes = mpl.new_figure(1, 3, figsize=(16, 4.8), squeeze=False)
    mpl.hist(axes[0][0], behavior["count"]["count"], "每人评分数的分布", "评分数", "用户数", bin_size=20)
    mpl.hist(axes[0][1], behavior["mean"]["mean_rating"], "各用户平均分的分布", "用户平均分", "用户数", bin_size=0.25)
    axes[0][1].set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    mpl.line(axes[0][2], behavior["monthly"], "month", "count", "按年月的评分数量", "年月", "评分数量", markers=False)
    axes[0][2].xaxis.set_major_locator(MaxNLocator(nbins=12))
    axes[0][2].tick_params(axis="x", rotation=45)
    paths.append(mpl.save(fig, "A6_用户评分行为"))
    return paths


def export_models():
    """B1~B6 的图：加权评分榜、相似电影、训练过程、分类、聚类、评估。返回导出的文件路径列表。"""
    ratings, movies = access.get_ratings(), access.get_movies()
    paths = []

    # B1 加权评分榜
    popularity = PopularityRecommender().fit(ratings, movies)
    ranked = popularity.top_n(20, config.WEIGHTED_RANK_M).sort_values("weighted_rating")
    fig, ax = mpl.new_figure(figsize=(8, 7))
    mpl.bar(ax, ranked, "title", "weighted_rating", f"加权评分榜的前 20 部（门槛 m = {config.WEIGHTED_RANK_M}）", "加权评分", "电影",
            horizontal=True, value_format="{:.2f}")
    paths.append(mpl.save(fig, "B1_加权评分榜前20"))

    # B2 相似电影
    toy = int(movies.loc[movies["title"] == "Toy Story (1995)", "movie_id"].iloc[0])
    for centered, label in ((False, "原始评分的余弦相似度"), (True, "去掉用户平均分后的余弦相似度")):
        item_cf = ItemCFRecommender().fit(ratings, movies=movies, centered=centered)
        similar = item_cf.similar(toy, 10)
        fig, ax = mpl.new_figure(figsize=(8, 5.5))
        mpl.bar(ax, similar, "title", "similarity", f"与《玩具总动员》最相似的 10 部电影（{label}）", "相似度", "电影",
                horizontal=True, value_format="{:.3f}")
        paths.append(mpl.save(fig, f"B2_相似电影_{'改进' if centered else '文档公式'}"))

    # B3 矩阵分解的训练过程
    factorization = MatrixFactorization().fit(ratings, movies=movies)
    history = pd.DataFrame(factorization.train_history, columns=["epoch", "rmse"])
    fig, ax = mpl.new_figure(figsize=(8, 5))
    mpl.line(ax, history, "epoch", "rmse", "矩阵分解的训练集 RMSE 随迭代轮数的变化", "迭代轮数", "训练集 RMSE")
    paths.append(mpl.save(fig, "B3_矩阵分解训练过程"))

    # B4 高分电影识别
    classification = saved(store.CLASSIFICATION, {"threshold": config.HIGH_RATING_THRESHOLD, "min_votes": config.CLASS_MIN_VOTES},
                           lambda: run_classification())
    fig, axes = mpl.new_figure(1, 3, figsize=(13, 3.8), squeeze=False)
    for ax, (name, matrix) in zip(axes[0], classification["confusion"].items()):
        mpl.confusion(ax, matrix, f"{name}的混淆矩阵")
    paths.append(mpl.save(fig, "B4_混淆矩阵"))
    auc = classification["metrics"].set_index("model")["roc_auc"].to_dict()
    fig, ax = mpl.new_figure(figsize=(7, 5.5))
    mpl.roc(ax, classification["roc"], auc)
    paths.append(mpl.save(fig, "B4_ROC曲线"))
    fig, ax = mpl.new_figure(figsize=(8, 6.5))
    mpl.bar(ax, classification["importance"], "feature", "importance", "随机森林的特征重要性", "重要性", "特征",
            horizontal=True, value_format="{:.3f}")
    paths.append(mpl.save(fig, "B4_特征重要性"))

    # B5 用户聚类
    clustering = saved(store.CLUSTERING, {"k_min": config.CLUSTER_K_MIN, "k_max": config.CLUSTER_K_MAX}, lambda: run_clustering())
    fig, (ax1, ax2) = mpl.new_figure(1, 2, figsize=(12, 4.8))
    mpl.line(ax1, clustering["metrics"], "k", "inertia", "簇内误差平方和随簇数 K 的变化", "簇数 K", "簇内误差平方和")
    ax1.set_xticks(clustering["metrics"]["k"])
    mpl.line(ax2, clustering["metrics"], "k", "silhouette", "轮廓系数随簇数 K 的变化", "簇数 K", "轮廓系数")
    ax2.set_xticks(clustering["metrics"]["k"])
    paths.append(mpl.save(fig, "B5_簇数选择"))
    fig, ax = mpl.new_figure(figsize=(8, 6))
    mpl.scatter_groups(ax, clustering["pca"], "pc1", "pc2", "cluster_name", "用户降到两维后的分布（颜色表示所在的簇）",
                       "第一主成分", "第二主成分")
    paths.append(mpl.save(fig, "B5_用户分布"))
    fig, ax = mpl.new_figure(figsize=(13, 4.5))
    mpl.heatmap(ax, clustering["genre_share"], "各簇的类型偏好（平均评分占比）", "类型", "簇", value_format=".3f", colorbar="平均占比")
    paths.append(mpl.save(fig, "B5_各簇类型偏好"))

    # B6 模型评估
    rating_params = {
        "min_ratings": config.MIN_RATINGS, "cf_k": config.CF_K, "centered": config.CF_CENTERED,
        "factors": config.MF_FACTORS, "epochs": config.MF_EPOCHS, "lr": config.MF_LR, "reg": config.MF_REG,
    }
    rating = pd.DataFrame(saved(store.RATING_PREDICTION, rating_params,
                                lambda: run_rating_prediction_evaluation().to_dict("records")))
    fig, ax = mpl.new_figure(figsize=(8, 5))
    mpl.bar(ax, rating.melt(id_vars="method", value_vars=["rmse", "mae"], var_name="指标", value_name="数值"),
            "method", "数值", "四种方法的 RMSE 和 MAE 对比", "方法", "误差", color="指标", value_format="{:.3f}")
    paths.append(mpl.save(fig, "B6_评分预测对比"))
    top_n = pd.DataFrame(saved(store.TOP_N, {"n": config.TOP_N, **rating_params},
                               lambda: run_top_n_evaluation().to_dict("records")))
    long = top_n.melt(id_vars="method", value_vars=["precision", "recall", "coverage"], var_name="指标", value_name="数值")
    long["指标"] = long["指标"].map({"precision": "精确率", "recall": "召回率", "coverage": "覆盖率"})
    fig, ax = mpl.new_figure(figsize=(8, 5))
    mpl.bar(ax, long, "method", "数值", f"三种方法的 Top-{config.TOP_N} 指标对比", "方法", "比例", color="指标", value_format="{:.3f}")
    paths.append(mpl.save(fig, "B6_TopN对比"))
    return paths


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not access.exists():
        print("还没有数据库 data/movie.db，或者库里没有数据。请先运行 python scripts/build_database.py。")
        sys.exit(1)
    font = mpl.setup_font()
    print(f"图中使用的字体：{font}")
    paths = export_statistics() + export_models()
    for path in paths:
        print(f"已导出 {path.relative_to(config.ROOT)}")
    print(f"\n共导出 {len(paths)} 张图片到 {config.FIGURES_DIR.relative_to(config.ROOT)}，格式 PNG，300 dpi。")


if __name__ == "__main__":
    main()
