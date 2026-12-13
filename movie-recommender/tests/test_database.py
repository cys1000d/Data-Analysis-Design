"""数据库内容、数据访问层和条件查询的测试，对应测试用例 T03~T08。"""
import pandas as pd
import pytest

from src import config
from src.data import access


# ---------- T03 导入 MovieLens ----------
def test_movielens_counts(ratings, movies, genres):
    assert len(ratings) == 100_836
    assert len(movies) == 9_742
    assert ratings["user_id"].nunique() == 610
    assert ratings["movie_id"].nunique() == 9_724  # 有评分的电影；18 部电影没有任何评分


def test_ratings_are_unique_and_in_range(ratings):
    assert not ratings.duplicated(["user_id", "movie_id"]).any()
    assert ratings["rating"].between(0.5, 5.0).all()
    assert set(ratings.columns) == {"user_id", "movie_id", "rating", "timestamp"}


def test_movie_counts_by_rating_threshold(ratings):
    """文档 3.3 节：评分人数不少于 10 的电影 2,269 部，不少于 50 的 450 部。"""
    counts = ratings.groupby("movie_id").size()
    assert int((counts >= 10).sum()) == 2_269
    assert int((counts >= 50).sum()) == 450


def test_genres(movies, genres):
    assert genres["genre"].nunique() == 19
    assert not (genres["genre"] == config.NO_GENRE).any()  # 没有类型的电影不写入明细表
    without_genre = ~movies["movie_id"].isin(genres["movie_id"])
    assert int(without_genre.sum()) == 34
    assert (movies.loc[without_genre, "genres"] == "").all()


# ---------- T04 片名年份拆分 ----------
def test_title_year_split(movies):
    black_mirror = movies[movies["clean_title"] == "Black Mirror"]
    death_note = movies[movies["title"] == "Death Note: Desu nôto (2006–2007)"]
    assert pd.isna(black_mirror["year"].iloc[0])
    assert death_note["year"].iloc[0] == 2006
    assert int(movies["year"].notna().sum()) == 9_730


# ---------- T05 类型映射 ----------
def test_douban_genre_mapping(douban):
    assert len(douban) == 250
    assert douban["rank"].tolist() == list(range(1, 251))
    shawshank = douban[douban["title"] == "肖申克的救赎"].iloc[0]
    assert shawshank["genres_zh"] == "犯罪 剧情" and shawshank["genres"] == "Crime|Drama"
    biography = douban[douban["genres_zh"].str.contains("传记")]
    assert len(biography) > 0 and biography["genres"].str.contains("Biography").all()
    known = {code for code, _, _ in config.GENRE_DICT}
    assert all(set(str(text).split("|")) <= known for text in douban["genres"])  # 全部是英文代码
    assert douban["country"].str.contains(" ").sum() == 0  # 多个国家用"/"连接
    assert douban["year"].between(1900, 2026).all()


# ---------- T06 截断名字的处理 ----------
def test_truncated_names_are_dropped(douban):
    farewell = douban[douban["title"] == "霸王别姬"].iloc[0]
    assert farewell["casts"] == "张国荣 Leslie Cheung"  # 被截断的"张丰毅 Fengyi Zha..."已经丢弃
    assert not douban["casts"].dropna().str.contains(r"\.\.\.$").any()
    assert not douban["director"].str.contains(r"\.\.\.$").any()


def test_douban_missing_values(douban):
    """文档 3.2 节：原名 27 条、简介 115 条没有值；主演见下面的说明。"""
    assert int(douban["original_title"].isna().sum()) == 27
    assert int(douban["quote"].isna().sum()) == 115
    # 页面上主演一栏有内容的 238 条；按规则丢弃被截断的名字后，剩下有完整主演的不足 238 条
    assert int(douban["casts"].notna().sum()) < 238


# ---------- T07 条件查询 ----------
def test_search_movies_t07(movies):
    result = access.search_movies("movielens", keyword="Toy", year_from=1990, year_to=2000, genre="Animation")
    assert result["title"].tolist() == ["Toy Story (1995)", "Toy Story 2 (1999)"]


@pytest.mark.parametrize(
    "conditions",
    [
        {},
        {"keyword": "Toy"},
        {"keyword": "story"},
        {"year_from": 1995, "year_to": 2005},
        {"genre": "Comedy", "year_from": 1995, "year_to": 2005},
        {"keyword": "love", "genre": "Romance", "year_from": 2000},
        {"keyword": "100%"},  # 关键词里的 % 不是通配符
    ],
)
def test_search_movies_equals_pandas(movies, conditions):
    """F3.1：查询结果与直接用 pandas 筛选的结果一致。"""
    result = access.search_movies("movielens", **conditions)
    expected = movies
    keyword = conditions.get("keyword")
    if keyword:
        expected = expected[expected["title"].str.contains(keyword, case=False, regex=False)]
    if "year_from" in conditions:
        expected = expected[expected["year"] >= conditions["year_from"]]
    if "year_to" in conditions:
        expected = expected[expected["year"] <= conditions["year_to"]]
    if "genre" in conditions:
        expected = expected[expected["genres"].str.split("|").apply(lambda codes: conditions["genre"] in codes)]
    expected = expected.sort_values("movie_id")
    assert result["movie_id"].tolist() == expected["movie_id"].tolist()
    assert result["genres"].tolist() == expected["genres"].tolist()
    assert list(result.columns) == ["movie_id", "title", "clean_title", "year", "genres"]


@pytest.mark.parametrize(
    "conditions",
    [
        {},
        {"keyword": "肖申克"},
        {"keyword": "toy"},
        {"genre": "Drama", "year_from": 1990},
        {"country": "日本"},
        {"rating_min": 9.5},
        {"director": "诺兰"},
        {"keyword": "1942", "rating_min": 8.8, "rating_max": 9.2},
    ],
)
def test_search_douban_equals_pandas(douban, conditions):
    result = access.search_movies("douban", **conditions)
    expected = douban
    keyword = conditions.get("keyword")
    if keyword:
        expected = expected[
            expected["title"].str.contains(keyword, case=False, regex=False)
            | expected["original_title"].fillna("").str.contains(keyword, case=False, regex=False)
        ]
    if "year_from" in conditions:
        expected = expected[expected["year"] >= conditions["year_from"]]
    if "year_to" in conditions:
        expected = expected[expected["year"] <= conditions["year_to"]]
    if "genre" in conditions:
        expected = expected[expected["genres"].str.split("|").apply(lambda codes: conditions["genre"] in codes)]
    if "country" in conditions:
        expected = expected[expected["country"].str.split("/").apply(lambda names: conditions["country"] in names)]
    if "rating_min" in conditions:
        expected = expected[expected["rating"] >= conditions["rating_min"]]
    if "rating_max" in conditions:
        expected = expected[expected["rating"] <= conditions["rating_max"]]
    if "director" in conditions:
        expected = expected[expected["director"].str.contains(conditions["director"], case=False, regex=False)]
    assert result["rank"].tolist() == expected["rank"].tolist()


def test_search_rejects_unknown_source():
    with pytest.raises(ValueError):
        access.search_movies("imdb")


# ---------- 数据访问层的其他函数 ----------
def test_movie_match_table(db_ready):
    match = access.get_movie_match()
    assert list(match.columns) == ["movie_id", "douban_id", "douban_title", "douban_rating", "score"]
    assert match["movie_id"].is_unique  # 一部电影只保留一条
    assert match["score"].between(0.6, 1.0).all()
    assert match["douban_title"].notna().all()
    assert len(match) > 0


def test_overview_and_log(db_ready):
    overview = access.get_overview()
    assert (overview["user_count"], overview["movie_count"], overview["rating_count"], overview["douban_count"]) == (610, 9_742, 100_836, 250)
    assert overview["has_data"] and overview["last_update"] and overview["last_status"] in ("成功", "失败", "使用存档")
    log = access.get_data_log(5)
    assert len(log) == 5 and list(log.columns) == ["step", "status", "message", "created_at"]
    assert log["status"].isin(["成功", "失败", "使用存档"]).all()
    assert log["created_at"].is_monotonic_decreasing  # 新的在前


def test_quality_report(db_ready):
    """F2.4：质量报告包含 3.6 节要求的各列。"""
    report = access.get_quality_report()
    assert list(report.columns) == [
        "table_name", "raw_rows", "clean_rows", "dup_removed", "missing_cells", "outliers", "note"
    ]
    assert report["table_name"].tolist() == ["rating", "movie", "movie_genre", "douban_movie"]
    by_name = report.set_index("table_name")
    assert by_name.loc["rating", "clean_rows"] == 100_836 and by_name.loc["rating", "dup_removed"] == 0
    assert by_name.loc["movie", "clean_rows"] == 9_742 and by_name.loc["movie", "missing_cells"] == 12
    assert by_name.loc["movie", "outliers"] > 0  # 异常值只标记不删除
    notes = access.get_quality_notes().set_index("item")["value"]
    for item in ("两张电影表匹配成功数", "匹配率（占豆瓣电影）", "被丢弃的截断名字个数", "对照表里缺少的类型"):
        assert item in notes.index


# ---------- T08 导出 Excel ----------
def test_export_excel(db_ready, ratings):
    path = access.export_excel(ratings.head(5), "测试导出：评分?")
    assert path.exists() and path.suffix == ".xlsx"
    assert ":" not in path.name and "?" not in path.name  # 文件名里的非法字符被替换
    loaded = pd.read_excel(path)
    assert loaded["rating"].tolist() == ratings.head(5)["rating"].tolist()
    path.unlink()


def test_export_excel_keeps_chinese_and_blank_cells(db_ready, movies):
    black_mirror = movies[movies["clean_title"] == "Black Mirror"]
    toy_story = movies[movies["title"] == "Toy Story (1995)"]
    path = access.export_excel(pd.concat([black_mirror, toy_story]), "中文导出测试.xlsx")
    loaded = pd.read_excel(path)
    assert loaded["title"].tolist() == ["Black Mirror", "Toy Story (1995)"]
    assert pd.isna(loaded["year"].iloc[0]) and loaded["year"].iloc[1] == 1995  # 没有年份的电影写成空单元格
    path.unlink()
