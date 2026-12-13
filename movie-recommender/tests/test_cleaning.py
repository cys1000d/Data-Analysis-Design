"""数据清洗规则的单元测试：片名与年份拆分、归一化片名、豆瓣字段解析、异常值标记、两表匹配。"""
import pandas as pd
import pytest

from src import config
from src.data import cleaning


# ---------- 片名与年份 ----------
def test_split_title_year():
    assert cleaning.split_title_year("Toy Story (1995)") == ("Toy Story", 1995)
    assert cleaning.split_title_year("Toy, The (1982)") == ("Toy, The", 1982)


def test_split_title_year_without_year():
    assert cleaning.split_title_year("Black Mirror") == ("Black Mirror", None)


def test_split_title_year_with_range():
    """年份是区间时取起始年份。"""
    assert cleaning.split_title_year("Death Note: Desu nôto (2006–2007)") == ("Death Note: Desu nôto", 2006)


def test_split_title_year_keeps_brackets_in_title():
    assert cleaning.split_title_year("Ballad of Narayama, The (Narayama Bushiko) (1958)") == (
        "Ballad of Narayama, The (Narayama Bushiko)", 1958
    )


def test_normalize_title():
    assert cleaning.normalize_title("Toy, The") == "the toy"
    assert cleaning.normalize_title("The Shawshank Redemption") == "the shawshank redemption"
    assert cleaning.normalize_title("Star Wars: Episode IV - A New Hope") == "star wars episode iv a new hope"


# ---------- 豆瓣的各个字段 ----------
@pytest.mark.parametrize(
    "text, expected",
    [("1982(中国大陆)", 1982), ("1961(中国大陆) / 1978(中国大陆)", 1961), ("1994", 1994), ("", None)],
)
def test_parse_douban_year(text, expected):
    assert cleaning.parse_douban_year(text) == expected


def test_parse_votes():
    assert cleaning.parse_votes("3372812人评价") == 3372812
    assert cleaning.parse_votes("") is None


def test_join_country():
    assert cleaning.join_country("新西兰 美国 英国") == "新西兰/美国/英国"
    assert cleaning.join_country("美国") == "美国"


@pytest.mark.parametrize(
    "line, directors, casts, dropped",
    [
        # 名单完整：截断的省略号前面是"/"
        ("导演: 弗兰克·德拉邦特 Frank Darabont 主演: 蒂姆·罗宾斯 Tim Robbins /...",
         ["弗兰克·德拉邦特 Frank Darabont"], ["蒂姆·罗宾斯 Tim Robbins"], (0, 0)),
        # 最后一个名字被截断，丢弃
        ("导演: 陈凯歌 Kaige Chen 主演: 张国荣 Leslie Cheung / 张丰毅 Fengyi Zha...",
         ["陈凯歌 Kaige Chen"], ["张国荣 Leslie Cheung"], (0, 1)),
        # 唯一的主演名字被截断，主演留空
        ("导演: 弗朗西斯·福特·科波拉 Francis Ford Coppola 主演: 马龙·白兰度 M...",
         ["弗朗西斯·福特·科波拉 Francis Ford Coppola"], [], (0, 1)),
        # 主演部分被页面截掉，只剩省略号
        ("导演: 李·昂克里奇 Lee Unkrich / 阿德里安·莫利纳 Adrian Molina 主演: ...",
         ["李·昂克里奇 Lee Unkrich", "阿德里安·莫利纳 Adrian Molina"], [], (0, 0)),
    ],
)
def test_split_people_line(line, directors, casts, dropped):
    result = cleaning.split_people_line(line)
    assert result[:2] == (directors, casts)
    assert result[2:] == dropped


def test_split_people_line_without_cast_label():
    directors, casts, _, _ = cleaning.split_people_line("导演: 刘伟强 / 麦兆辉")
    assert directors == ["刘伟强", "麦兆辉"]
    assert casts == []


def test_split_people_line_handles_full_width_colon_and_nbsp():
    # 豆瓣页面用不换行空格（\xa0）隔开导演和主演，标签里也可能是全角冒号
    directors, casts, _, _ = cleaning.split_people_line("导演：甲\xa0\xa0\xa0主演：乙 / 丙")
    assert directors == ["甲"]
    assert casts == ["乙", "丙"]


def test_map_genres():
    name_to_code = {name: code for code, name, _ in config.GENRE_DICT}
    assert cleaning.map_genres("犯罪 剧情", name_to_code) == (["Crime", "Drama"], [])
    assert cleaning.map_genres("传记 未知类型", name_to_code) == (["Biography"], ["未知类型"])


def test_clean_douban_maps_genres_and_drops_truncated_names():
    name_to_code = {name: code for code, name, _ in config.GENRE_DICT}
    records = [
        {"douban_id": "1", "rank": "1", "title": "甲", "original_title": "A", "alt_title": "",
         "people": "导演: 张三 主演: 李四 / 王五...", "year": "1994(中国大陆)", "country": "美国 英国",
         "genres_zh": "犯罪 剧情", "rating": "9.7", "votes": "3372812人评价", "quote": "", "cover_url": "http://x/1.jpg"},
        {"douban_id": "1", "rank": "1", "title": "甲", "original_title": "", "alt_title": "",
         "people": "导演: 张三", "year": "1994", "country": "美国", "genres_zh": "剧情",
         "rating": "9.7", "votes": "3372812人评价", "quote": "", "cover_url": "http://x/1.jpg"},
    ]
    pack = cleaning.clean_douban(records, name_to_code)
    df, stats = pack["douban"], pack["stats"]
    assert len(df) == 1 and stats["dup_removed"] == 1  # 按豆瓣编号去重
    row = df.iloc[0]
    assert row["director"] == "张三" and row["casts"] == "李四"
    assert row["year"] == 1994 and row["country"] == "美国/英国"
    assert row["genres_zh"] == "犯罪 剧情" and row["genres"] == "Crime|Drama"
    assert row["original_title"] == "A" and row["quote"] is None
    assert stats["dropped_casts"] == 1


# ---------- 评分表和电影表 ----------
def test_clean_ratings_removes_duplicates_and_out_of_range():
    raw = pd.DataFrame(
        {"userId": [1, 1, 1, 2, 2], "movieId": [10, 10, 11, 11, 12],
         "rating": [5.0, 4.0, 3.5, 6.0, "abc"], "timestamp": [1, 1, 2, 3, 4]}
    )
    pack = cleaning.clean_ratings(raw)
    df, stats = pack["ratings"], pack["stats"]
    assert list(df.columns) == ["user_id", "movie_id", "rating", "timestamp"]
    assert df[["user_id", "movie_id"]].values.tolist() == [[1, 10], [1, 11]]
    assert df["rating"].tolist() == [5.0, 3.5]  # 重复记录保留第一条
    assert stats["dup_removed"] == 1 and stats["out_of_range"] == 1 and stats["invalid_rows"] == 1


def test_clean_movies_splits_genres():
    raw = pd.DataFrame(
        {"movieId": [1, 2, 3], "title": ["Toy Story (1995)", "Black Mirror", "Death Note: Desu nôto (2006–2007)"],
         "genres": ["Adventure|Animation|Comedy", "(no genres listed)", "Animation"]}
    )
    pack = cleaning.clean_movies(raw)
    movies, genre_rows, stats = pack["movies"], pack["genres"], pack["stats"]
    assert movies["clean_title"].tolist() == ["Toy Story", "Black Mirror", "Death Note: Desu nôto"]
    assert movies["year"].tolist()[:1] == [1995] and pd.isna(movies["year"].iloc[1]) and movies["year"].iloc[2] == 2006
    assert movies.loc[0, "norm_title"] == "toy story"
    assert genre_rows.values.tolist() == [[1, "Adventure"], [1, "Animation"], [1, "Comedy"], [3, "Animation"]]
    assert stats["no_year"] == 1 and stats["no_genre"] == 1 and stats["genre_kinds"] == 3


def test_iqr_outliers():
    values = pd.Series([1, 1, 1, 1, 1, 1, 1, 1, 1, 100])
    flags = cleaning.iqr_outliers(values)
    assert flags.tolist() == [False] * 9 + [True]


# ---------- 两张电影表匹配 ----------
def _movies(rows):
    return pd.DataFrame(rows, columns=["movie_id", "title", "clean_title", "norm_title", "year"])


def _douban(rows):
    return pd.DataFrame(rows, columns=["title", "original_title", "alt_title", "year", "douban_id", "rank"])


def test_match_movies_follows_year_rules():
    movies = _movies([
        (1, "A (1994)", "A", "a", 1994),        # 年份相同，置信度 1.0
        (2, "B (1995)", "B", "b", 1995),        # 年份相差 1，置信度 0.8
        (3, "C", "C", "c", None),               # MovieLens 没有年份，置信度 0.6
        (4, "D (2000)", "D", "d", 2000),        # 年份相差 6，不能匹配
    ])
    douban = _douban([
        ("甲", "A", "", 1994, "100", 1), ("乙", "B", "", 1994, "101", 2),
        ("丙", "丙", "C / C (港)", 1990, "102", 3), ("丁", "D", "", 1994, "103", 4),
    ])
    match = cleaning.match_movies(movies, douban)["match"]
    table = match.set_index("movie_id")
    assert table.loc[1, "douban_id"] == "100" and table.loc[1, "score"] == 1.0
    assert table.loc[2, "douban_id"] == "101" and table.loc[2, "score"] == 0.8
    assert table.loc[3, "douban_id"] == "102" and table.loc[3, "score"] == 0.6  # 港台译名也可以匹配
    assert 4 not in table.index


def test_match_movies_keeps_best_candidate():
    movies = _movies([(1, "A (1994)", "A", "a", 1994)])
    douban = _douban([("旧版", "A", "", 1980, "200", 5), ("新版", "A", "", 1994, "201", 9)])
    match = cleaning.match_movies(movies, douban)["match"]
    assert match["douban_id"].tolist() == ["201"]  # 一部电影只保留置信度最高的一条
