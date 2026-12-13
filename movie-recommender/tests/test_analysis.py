"""统计分析 A1~A6 的测试：输出表的列名和数值是否正确。"""
import numpy as np
import pytest

from src.analysis import statistics as stats


# ---------- A1 评分分布 ----------
def test_rating_distribution(ratings):
    table = stats.rating_distribution(ratings)
    assert list(table.columns) == ["rating", "count", "share"]
    assert table["count"].sum() == len(ratings)
    assert table["share"].sum() == pytest.approx(1.0)
    assert table["rating"].tolist() == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    summary = stats.rating_summary(ratings)
    assert summary["mean"] == pytest.approx(3.5016, abs=1e-3)
    assert summary["median"] == 3.5
    assert summary["std"] == pytest.approx(1.0425, abs=1e-3)


# ---------- A2 电影类型分析 ----------
def test_genre_summary(movies, genres, ratings):
    table = stats.genre_summary(movies, genres, ratings)
    assert list(table.columns) == ["genre", "genre_zh", "movie_count", "mean_rating", "rating_count"]
    assert table["genre"].nunique() == 20  # 19 种类型，加上"未标注"
    assert table.loc[table["genre"] == "Drama", "movie_count"].iloc[0] == 4361
    assert table.loc[table["genre"] == "(no genres listed)", "genre_zh"].iloc[0] == "未标注"
    assert table["mean_rating"].between(0.5, 5.0).all()
    assert table["rating_count"].sum() >= len(ratings)  # 一部电影的评分按它的类型数重复计入
    assert table["movie_count"].sum() > len(movies)


def test_genre_summary_respects_year_filter(movies, genres, ratings):
    """年份区间对统计结果生效。"""
    in_range = movies[(movies["year"] >= 1990) & (movies["year"] <= 1999)]
    table = stats.genre_summary(in_range, genres, ratings)
    labeled = int(in_range.merge(genres, on="movie_id")["genre"].notna().sum())
    unlabeled = int((~in_range["movie_id"].isin(genres["movie_id"])).sum())
    assert table["movie_count"].sum() == labeled + unlabeled  # 没有类型的电影单独列为一行
    assert table["movie_count"].max() < stats.genre_summary(movies, genres, ratings)["movie_count"].max()


# ---------- A3 年代分析 ----------
@pytest.mark.parametrize("by", ["year", "decade"])
def test_year_summary(movies, ratings, by):
    table = stats.year_summary(movies, ratings, by)
    assert list(table.columns) == ["period", "movie_count", "mean_rating"]
    assert table["movie_count"].sum() == 9_730  # 没有年份的 12 部电影不参与统计
    assert table["mean_rating"].between(0.5, 5.0).all()
    if by == "decade":
        assert table["period"].iloc[0] == "1900年代" and table["period"].iloc[-1] == "2010年代"
    else:
        assert table["period"].tolist() == sorted(table["period"].tolist())


def test_year_summary_respects_genre_filter(movies, ratings):
    only_comedy = movies[movies["genres"].str.split("|").apply(lambda codes: "Comedy" in codes)]
    table = stats.year_summary(only_comedy, ratings, "decade")
    assert table["movie_count"].sum() == int(only_comedy["year"].notna().sum())


def test_year_summary_rejects_unknown_period(movies, ratings):
    with pytest.raises(ValueError):
        stats.year_summary(movies, ratings, "month")


# ---------- A4 豆瓣 Top250 排名分析 ----------
@pytest.mark.parametrize("by", ["director", "cast", "country", "genre", "decade"])
def test_douban_summary(douban, by):
    table = stats.douban_summary(douban, by)
    assert list(table.columns) == ["name", "count", "mean_rating"]
    assert table["count"].is_monotonic_decreasing
    assert table["name"].is_unique
    assert table["mean_rating"].between(8.0, 10.0).all()
    if by in ("director", "country", "genre", "decade"):
        assert table["count"].sum() >= 250  # 多值字段拆开后，各值的数量之和不小于电影数


def test_douban_summary_director_and_country(douban):
    directors = stats.douban_summary(douban, "director")
    assert directors.iloc[0]["name"] == "宫崎骏 Hayao Miyazaki" and directors.iloc[0]["count"] == 8
    countries = stats.douban_summary(douban, "country")
    assert countries.iloc[0]["name"] == "美国" and countries.iloc[0]["count"] == 141
    decades = stats.douban_summary(douban, "decade")
    assert set(decades["name"]) == {f"{year // 10 * 10}年代" for year in douban["year"]}
    assert decades["count"].sum() == 250  # 年份是单值字段


def test_douban_summary_excludes_truncated_names(douban):
    """主演只统计名字完整的记录。"""
    casts = stats.douban_summary(douban, "cast")
    assert "张国荣 Leslie Cheung" in set(casts["name"])
    assert not casts["name"].str.endswith(("...", "…")).any()
    names = [name for text in douban["casts"].fillna("") for name in text.split("/") if name]
    assert casts["count"].sum() == len(names)  # 没有主演信息的电影不计入


def test_douban_summary_rejects_unknown_dimension(douban):
    with pytest.raises(ValueError):
        stats.douban_summary(douban, "writer")


# ---------- A5 热度与评分的相关性 ----------
@pytest.mark.parametrize("source, size", [("movielens", 9_724), ("douban", 250)])
def test_votes_rating_correlation(source, size):
    result = stats.votes_rating_correlation(source)
    assert list(result["scatter"].columns) == ["title", "votes", "rating"]
    assert len(result["scatter"]) == size
    coeffs = result["coeffs"]
    assert set(coeffs.columns) >= {"pearson", "spearman"}
    assert coeffs[["pearson", "spearman", "pearson_raw"]].abs().le(1.0).all().all()


def test_votes_rating_correlation_rejects_unknown_source():
    with pytest.raises(ValueError):
        stats.votes_rating_correlation("imdb")


# ---------- A6 用户评分行为 ----------
def test_user_behavior(ratings):
    behavior = stats.user_behavior(ratings)
    assert set(behavior) == {"count", "mean", "monthly"}
    assert behavior["count"]["count"].sum() == len(ratings)
    assert len(behavior["count"]) == len(behavior["mean"]) == 610
    assert behavior["count"]["count"].min() >= 20  # 每人至少 20 条评分
    assert behavior["mean"]["mean_rating"].between(0.5, 5.0).all()
    monthly = behavior["monthly"]
    assert list(monthly.columns) == ["month", "count"]
    assert monthly["count"].sum() == len(ratings)
    assert monthly["month"].is_monotonic_increasing
    assert monthly["month"].iloc[0] == "1996-03" and monthly["month"].iloc[-1] == "2018-09"
