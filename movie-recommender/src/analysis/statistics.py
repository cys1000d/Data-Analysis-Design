"""统计分析（成员 A）。六个分析项目 A1~A6 见需求和开发文档 5.1 节。

每个函数只负责计算，返回整理好的 DataFrame，列名能直接作为图表的横轴、纵轴和图例。
画图在 src/viz。
"""
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src import config
from src.data import access

NO_GENRE_LABEL = "未标注"
NAME_ZH = {code: name for code, name, _ in config.GENRE_DICT}  # 英文类型代码 → 中文名称


# ---------- 共用的中间结果 ----------
def movie_rating_stats(ratings):
    """每部电影的评分人数和平均分。"""
    return ratings.groupby("movie_id")["rating"].agg(rating_count="size", mean_rating="mean").reset_index()


# ---------- A1 评分分布 ----------
def rating_distribution(ratings):
    """各评分值的数量和占比：rating、count、share。"""
    counts = ratings["rating"].value_counts().sort_index()
    return pd.DataFrame(
        {"rating": counts.index.astype(float), "count": counts.to_numpy(), "share": counts.to_numpy() / counts.sum()}
    )


def rating_summary(ratings):
    """全部评分的平均分、中位数、标准差。"""
    values = ratings["rating"]
    return {"mean": float(values.mean()), "median": float(values.median()), "std": float(values.std())}


# ---------- A2 电影类型分析 ----------
def genre_summary(movies, genres, ratings):
    """各类型的电影数量、平均评分、评分数：genre、genre_zh、movie_count、mean_rating、rating_count。

    平均评分是先算每部电影的平均分，再取平均，每部电影只算一次。
    没有标注类型的电影单独列为一行，genre 记为 (no genres listed)，中文名"未标注"。
    """
    base = movies[["movie_id"]].merge(movie_rating_stats(ratings), how="left", on="movie_id")
    labeled = genres[genres["movie_id"].isin(movies["movie_id"])]
    joined = labeled.merge(base, how="left", on="movie_id")
    table = joined.groupby("genre", as_index=False).agg(
        movie_count=("movie_id", "size"), mean_rating=("mean_rating", "mean"), rating_count=("rating_count", "sum")
    )
    unlabeled = base[~base["movie_id"].isin(labeled["movie_id"])]
    if len(unlabeled):
        table.loc[len(table)] = {
            "genre": config.NO_GENRE,
            "movie_count": len(unlabeled),
            "mean_rating": unlabeled["mean_rating"].mean(),
            "rating_count": unlabeled["rating_count"].sum(),
        }
    table["genre_zh"] = [NAME_ZH.get(genre, NO_GENRE_LABEL) for genre in table["genre"]]
    table = table.sort_values(["movie_count", "genre"], ascending=[False, True], ignore_index=True)
    table["mean_rating"] = table["mean_rating"].astype(float)
    table["rating_count"] = table["rating_count"].fillna(0).astype(int)
    return table[["genre", "genre_zh", "movie_count", "mean_rating", "rating_count"]]


# ---------- A3 年代分析 ----------
def year_summary(movies, ratings, by="year"):
    """每年或每个年代的电影数量和平均评分：period、movie_count、mean_rating。

    by 取 "year" 时 period 是年份（整数），取 "decade" 时是"1990年代"这样的文字。
    没有年份的电影不参与统计。
    """
    if by not in ("year", "decade"):
        raise ValueError("by 只能是 'year' 或 'decade'")
    df = movies[["movie_id", "year"]].merge(movie_rating_stats(ratings), how="left", on="movie_id")
    df = df[df["year"].notna()].copy()
    years = df["year"].astype(int)
    if by == "year":
        df["period"] = years
    else:
        df["period"] = years // 10 * 10
    table = df.groupby("period", as_index=False).agg(movie_count=("movie_id", "size"), mean_rating=("mean_rating", "mean"))
    table["mean_rating"] = table["mean_rating"].astype(float)
    table = table.sort_values("period", ignore_index=True)
    if by == "decade":
        table["period"] = table["period"].astype(int).astype(str) + "年代"
    return table


# ---------- A4 豆瓣 Top250 排名分析 ----------
DOUBAN_FIELDS = {"director": "director", "cast": "casts", "country": "country", "genre": "genres_zh"}


def douban_summary(douban, by):
    """按导演、主演、国家、类型、年代统计的数量和平均评分：name、count、mean_rating。

    导演、主演、国家、类型是多值字段，先拆开再统计：一部电影在这个维度上有几个值就计数几次。
    平均评分是有这个值的所有电影的评分平均值。结果按数量从多到少排列，取前十就是文档要的表。
    """
    if by == "decade":
        names = (douban["year"].astype(int) // 10 * 10).astype(str) + "年代"
    elif by in DOUBAN_FIELDS:
        column = DOUBAN_FIELDS[by]
        separator = " " if by == "genre" else "/"
        names = douban[column].fillna("").astype(str).str.split(separator)
    else:
        raise ValueError("by 只能是 director、cast、country、genre、decade 之一")
    exploded = pd.DataFrame({"name": names, "rating": douban["rating"].astype(float)}).explode("name")
    exploded["name"] = exploded["name"].astype(str).str.strip()
    exploded = exploded[exploded["name"].ne("")]
    table = exploded.groupby("name", as_index=False).agg(count=("rating", "size"), mean_rating=("rating", "mean"))
    return table.sort_values(["count", "name"], ascending=[False, True], ignore_index=True)


# ---------- A5 热度与评分的相关性 ----------
def votes_rating_correlation(source):
    """评价人数（或评分人数）与评分的相关系数。

    source 取 "movielens" 或 "douban"。返回 {"scatter": 散点表, "coeffs": 相关系数表}。
    散点表的列是 title、votes、rating。相关系数表的列是 pearson、spearman、pearson_raw、n：
    pearson 是评价人数取常用对数之后算的（与散点图横轴一致），pearson_raw 是用原始人数算的。
    """
    if source == "movielens":
        ratings = access.get_ratings()
        movies = access.get_movies()
        merged = movie_rating_stats(ratings).merge(movies[["movie_id", "title"]], on="movie_id")
        scatter = pd.DataFrame({"title": merged["title"], "votes": merged["rating_count"], "rating": merged["mean_rating"]})
    elif source == "douban":
        douban = access.get_douban_movies()
        scatter = pd.DataFrame({"title": douban["title"], "votes": douban["votes"], "rating": douban["rating"]})
    else:
        raise ValueError("source 只能是 'movielens' 或 'douban'")
    votes = scatter["votes"].astype(float)
    rating = scatter["rating"].astype(float)
    coeffs = pd.DataFrame(
        [
            {
                "pearson": float(np.corrcoef(np.log10(votes), rating)[0, 1]),
                "spearman": float(scipy_stats.spearmanr(votes, rating).statistic),
                "pearson_raw": float(np.corrcoef(votes, rating)[0, 1]),
                "n": int(len(scatter)),
            }
        ]
    )
    return {"scatter": scatter, "coeffs": coeffs}


# ---------- A6 用户评分行为 ----------
def user_behavior(ratings):
    """用户评分行为，返回三张表：
    count   每人评分数：user_id、count
    mean    各用户平均分：user_id、mean_rating
    monthly 按年月的评分数量：month、count（没有评分的月份记 0）
    """
    count = ratings.groupby("user_id").size().rename("count").reset_index()
    mean = ratings.groupby("user_id")["rating"].mean().rename("mean_rating").reset_index()
    months = pd.to_datetime(ratings["timestamp"], unit="s").dt.strftime("%Y-%m")
    monthly = months.value_counts().sort_index().rename("count").rename_axis("month").reset_index()
    if len(monthly):
        full_range = pd.period_range(monthly["month"].iloc[0], monthly["month"].iloc[-1], freq="M").astype(str)
        monthly = pd.DataFrame({"month": full_range}).merge(monthly, on="month", how="left")
        monthly["count"] = monthly["count"].fillna(0).astype(int)
    return {"count": count, "mean": mean, "monthly": monthly}
