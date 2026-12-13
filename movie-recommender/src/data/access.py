"""数据访问层（成员 A 提供）。

界面、统计分析、推荐算法都只通过这里的函数取数，不直接读原始文件和数据库。
函数清单见需求和开发文档 7.2 节。
"""
import re
import sqlite3
from pathlib import Path

import pandas as pd

from src import config

MOVIELENS_SEARCH_SQL = r"""
    SELECT m.movie_id, m.title, m.clean_title, m.year
    FROM movie m
    WHERE (:keyword IS NULL OR m.title LIKE :pattern ESCAPE '\')
      AND (:year_from IS NULL OR m.year >= :year_from)
      AND (:year_to IS NULL OR m.year <= :year_to)
      AND (:genre IS NULL OR EXISTS (
            SELECT 1 FROM movie_genre g
            WHERE g.movie_id = m.movie_id AND g.genre = :genre))
    ORDER BY m.movie_id
"""

DOUBAN_SEARCH_SQL = r"""
    SELECT douban_id, "rank", title, original_title, alt_title, director, casts, year, country,
           genres_zh, genres, rating, votes, quote, cover_url
    FROM douban_movie
    WHERE (:keyword IS NULL OR title LIKE :pattern ESCAPE '\'
                             OR original_title LIKE :pattern ESCAPE '\')
      AND (:year_from IS NULL OR year >= :year_from)
      AND (:year_to IS NULL OR year <= :year_to)
      AND (:genre IS NULL OR ('|' || genres || '|') LIKE :genre_pattern)
      AND (:country IS NULL OR ('/' || country || '/') LIKE :country_pattern)  -- 国家用"/"分隔
      AND (:rating_min IS NULL OR rating >= :rating_min)
      AND (:rating_max IS NULL OR rating <= :rating_max)
      AND (:director_pattern IS NULL OR director LIKE :director_pattern ESCAPE '\')
    ORDER BY "rank"
"""

MOVIE_COLUMNS = ["movie_id", "title", "clean_title", "year", "genres"]
RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
MATCH_COLUMNS = ["movie_id", "douban_id", "douban_title", "douban_rating", "score"]


class DatabaseNotFoundError(FileNotFoundError):
    """数据库文件不存在，需要先运行 scripts/build_database.py。"""


def exists():
    """数据库文件是否存在，并且已经导入了数据。"""
    if not Path(config.DB_PATH).exists():
        return False
    try:
        return bool(get_overview()["has_data"])
    except sqlite3.DatabaseError:
        return False


def _connect():
    if not Path(config.DB_PATH).exists():
        raise DatabaseNotFoundError(
            "还没有找到数据库 data/movie.db。请先运行 python scripts/build_database.py 完成初始化。"
        )
    conn = sqlite3.connect(str(config.DB_PATH))
    try:
        conn.execute("PRAGMA foreign_keys = ON")
    except sqlite3.DatabaseError:
        conn.close()
        raise
    return conn


def _read(sql, params=()):
    """执行查询并返回 DataFrame。查询结束后关闭连接。"""
    conn = _connect()
    try:
        return pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()


def _like_pattern(keyword):
    """把关键词转成 LIKE 的匹配串。关键词里的 % 和 _ 按原样匹配。"""
    escaped = str(keyword).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _text(value):
    return str(value).strip() if value is not None else ""


# ---------- 取数 ----------
def get_ratings():
    """评分表：user_id、movie_id、rating、timestamp。"""
    return _read(f"SELECT {', '.join(RATING_COLUMNS)} FROM rating ORDER BY user_id, movie_id")


def get_movie_genres():
    """电影-类型明细表：movie_id、genre，每行一个"电影-类型"。"""
    return _read("SELECT movie_id, genre FROM movie_genre ORDER BY movie_id, genre")


def get_movies():
    """电影表：movie_id、title、clean_title、year、genres（英文代码，竖线分隔）。"""
    movies = _read("SELECT movie_id, title, clean_title, year FROM movie ORDER BY movie_id")
    genres = get_movie_genres()
    joined = genres.groupby("movie_id")["genre"].agg("|".join).rename("genres")
    movies = movies.merge(joined, how="left", on="movie_id")
    movies["genres"] = movies["genres"].fillna("")
    movies["year"] = movies["year"].astype("Int64")
    return movies[MOVIE_COLUMNS]


def get_douban_movies():
    """豆瓣电影表：douban_movie 表的全部列，按榜单排名排序。"""
    df = _read(
        'SELECT douban_id, "rank", title, original_title, alt_title, director, casts, year, country, '
        "       genres_zh, genres, rating, votes, quote, cover_url "
        'FROM douban_movie ORDER BY "rank"'
    )
    if len(df):
        for column in ("rank", "year", "votes"):
            df[column] = df[column].astype("int64")
        df["rating"] = df["rating"].astype("float64")
    return df


def get_movie_match():
    """两张电影表的匹配结果：movie_id、douban_id、douban_title、douban_rating、score。"""
    return _read(
        "SELECT m.movie_id, m.douban_id, d.title AS douban_title, d.rating AS douban_rating, m.score "
        "FROM movie_match m LEFT JOIN douban_movie d ON d.douban_id = m.douban_id "
        "ORDER BY m.movie_id"
    )


def get_genre_dict():
    """类型中英文对照表：genre、name_zh、in_movielens。"""
    return _read("SELECT genre, name_zh, in_movielens FROM genre_dict ORDER BY in_movielens DESC, genre")


def search_movies(
    source,
    keyword=None,
    year_from=None,
    year_to=None,
    genre=None,
    country=None,
    rating_min=None,
    rating_max=None,
    director=None,
):
    """条件查询。source 取 "movielens" 或 "douban"，不传的条件不生效。

    MovieLens 电影可按片名关键词、年份区间、类型筛选；
    豆瓣电影另有国家、评分区间、导演。返回 DataFrame，列为所选数据源的列。
    """
    if source not in ("movielens", "douban"):
        raise ValueError("source 只能是 'movielens' 或 'douban'")
    keyword, genre, country, director = (_text(value) for value in (keyword, genre, country, director))
    params = {
        "keyword": keyword or None,
        "pattern": _like_pattern(keyword) if keyword else None,
        "year_from": year_from,
        "year_to": year_to,
        "genre": genre or None,
        "genre_pattern": f"%|{genre}|%" if genre else None,
        "country": country or None,
        "country_pattern": f"%/{country}/%" if country else None,
        "rating_min": rating_min,
        "rating_max": rating_max,
        "director_pattern": _like_pattern(director) if director else None,
    }
    if source == "movielens":
        return _search_movielens(params)
    df = _read(DOUBAN_SEARCH_SQL, params)
    if len(df):
        for column in ("rank", "year", "votes"):
            df[column] = df[column].astype("int64")
    return df


def _search_movielens(params):
    """查询 MovieLens 电影，并给结果补上 genres 列（英文代码，竖线分隔）。"""
    df = _read(MOVIELENS_SEARCH_SQL, params)
    genres = get_movie_genres()
    joined = genres.groupby("movie_id")["genre"].agg("|".join).rename("genres")
    df = df.merge(joined, how="left", on="movie_id")
    df["genres"] = df["genres"].fillna("")
    df["year"] = df["year"].astype("Int64")
    return df[MOVIE_COLUMNS]


def get_quality_report():
    """数据质量报告：table_name、raw_rows、clean_rows、dup_removed、missing_cells、outliers、note。"""
    return _read(
        "SELECT table_name, raw_rows, clean_rows, dup_removed, missing_cells, outliers, note "
        "FROM quality_report ORDER BY CASE table_name "
        "WHEN 'rating' THEN 1 WHEN 'movie' THEN 2 WHEN 'movie_genre' THEN 3 ELSE 4 END"
    )


def get_quality_notes():
    """质量报告的补充说明：item、value。"""
    return _read("SELECT item, value FROM quality_note ORDER BY rowid")


def get_outlier_flags():
    """用四分位距法标记的异常值：source、record_id、field、value。"""
    return _read("SELECT source, record_id, field, value FROM outlier_flag ORDER BY source, value DESC")


def get_data_log(limit=50):
    """最近的数据更新日志：step、status、message、created_at，新的在前。limit 是条数。"""
    return _read(
        "SELECT step, status, message, created_at FROM data_log ORDER BY id DESC LIMIT ?",
        (int(limit),),
    )


def get_overview():
    """数据概况。返回字典，含用户数、电影数、评分数、豆瓣电影数和最近一次更新的信息。"""
    result = {
        "user_count": 0, "movie_count": 0, "rating_count": 0, "douban_count": 0, "genre_count": 0,
        "has_data": False, "last_update": None, "last_status": None, "last_message": None,
    }
    conn = _connect()
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "rating" not in tables:
            return result
        for key, sql in (
            ("user_count", "SELECT COUNT(DISTINCT user_id) FROM rating"),
            ("movie_count", "SELECT COUNT(*) FROM movie"),
            ("rating_count", "SELECT COUNT(*) FROM rating"),
            ("genre_count", "SELECT COUNT(*) FROM genre_dict WHERE in_movielens = 1"),
        ):
            result[key] = int(conn.execute(sql).fetchone()[0])
        if "douban_movie" in tables:
            result["douban_count"] = int(conn.execute("SELECT COUNT(*) FROM douban_movie").fetchone()[0])
        if "data_log" in tables:
            row = conn.execute(
                "SELECT status, message, created_at FROM data_log WHERE step = ? ORDER BY id DESC LIMIT 1",
                ("更新完成",),
            ).fetchone()
            if row:
                result["last_status"], result["last_message"], result["last_update"] = row
        result["has_data"] = result["rating_count"] > 0
    finally:
        conn.close()
    return result


def attach_douban_info(df):
    """给含 movie_id 的结果表补上中文片名。没匹配到豆瓣条目的电影，中文片名留空。"""
    if df is None or len(df) == 0:
        return df
    match = get_movie_match()[["movie_id", "douban_title"]]
    merged = df.merge(match, how="left", on="movie_id")
    return merged


def export_excel_sheets(sheets, filename, directory=None):
    """把几个数据表写进同一个 Excel 文件的不同工作表。

    sheets 是 {工作表名: 数据表} 的字典。directory 是保存的目录，不传时保存到 data/output/exports/。返回文件路径。
    """
    safe_name = _safe_filename(filename)
    path = Path(directory or config.EXPORTS_DIR) / f"{safe_name}.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path) as writer:
        for sheet_name, df in sheets.items():
            # 工作表名最长 31 个字符，不能含 : \ / ? * [ ]
            name = re.sub(r"[:\\/?*\[\]]", "_", str(sheet_name))[:31] or "Sheet1"
            export_ready(df).to_excel(writer, sheet_name=name, index=False)
    return path


def export_ready(df):
    """把数据表整理成可以直接写入 Excel 的形式：可空类型转成普通类型，缺失值写成空单元格。"""
    out = df.copy()
    for column in out.columns:
        dtype = out[column].dtype
        if pd.api.types.is_extension_array_dtype(dtype) and not pd.api.types.is_datetime64_any_dtype(dtype):
            out[column] = out[column].astype(object).where(out[column].notna(), None)
    return out


def _safe_filename(filename):
    """去掉文件名里 Windows 不允许的字符。"""
    return re.sub(r'[\\/:*?"<>|]+', "_", Path(filename).stem).strip() or "导出数据"


def export_excel(df, filename, directory=None):
    """把数据表导出为 .xlsx，返回文件路径。

    directory 是保存的目录，不传时保存到 data/output/exports/。
    用 pandas 的 to_excel 写入，中文不会乱码，可以用 Excel 或 WPS 打开。
    """
    safe_name = _safe_filename(filename)
    path = Path(directory or config.EXPORTS_DIR) / f"{safe_name}.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    export_ready(df).to_excel(path, index=False)  # 可空类型先转成普通类型，缺失值写成空单元格
    return path
