"""数据清洗（成员 A）。规则见需求和开发文档 3.4 节和 3.6 节。

所有函数只做计算，返回 DataFrame 和统计数字，不读写文件和数据库。
"""
import re
import unicodedata

import pandas as pd

from src import config

# "片名 (年份)"。年份可能是区间，如 (2006–2007)，取起始年份
TITLE_YEAR_RE = re.compile(r"^(?P<title>.+?)\s*\((?P<year>\d{4})(?:\s*[-–—]\s*\d{4})?\)\s*$")
# 结尾的冠词，如 "Toy, The" 去掉标点后是 "toy the"
ARTICLE_RE = re.compile(r"^(?P<name>.+?)\s+(?P<article>the|a|an)$")
REGION_SUFFIX_RE = re.compile(r"[(（][^()（）]*[)）]\s*$")
DIRECTOR_LABEL_RE = re.compile(r"^\s*导演\s*[：:]\s*")


# ---------- 片名 ----------
def split_title_year(title):
    """把"片名 (年份)"拆成片名和年份。没有年份时年份记为 None；年份是区间时取起始年份。"""
    title = str(title).strip()
    match = TITLE_YEAR_RE.match(title)
    if not match:
        return title, None
    return match.group("title").strip(), int(match.group("year"))


def normalize_title(title):
    """归一化片名：转小写，去掉标点，把结尾的", The"这类冠词移到开头。"""
    text = unicodedata.normalize("NFKC", str(title)).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    match = ARTICLE_RE.match(text)
    if match:
        text = f"{match.group('article')} {match.group('name')}"
    return text


# ---------- 豆瓣的各个字段 ----------
def parse_douban_year(text):
    """年份去掉括号及其中的地区名，取第一个四位数字。取不到时返回 None。"""
    match = re.search(r"\d{4}", str(text))
    return int(match.group()) if match else None


def parse_votes(text):
    """评价人数去掉"人评价"，转成整数。"""
    match = re.search(r"\d+", str(text))
    return int(match.group()) if match else None


def join_country(text):
    """国家按空格拆开，再用"/"重新连接。"""
    return "/".join(str(text).split())


def _split_names(segment):
    """把"名字 / 名字 /…"形式的一段文字拆成名单，返回 (名单, 丢弃的截断名字个数)。"""
    text = segment.strip()
    complete = True
    if text.endswith(("...", "…")):
        text = text.rstrip(".…").rstrip()
        # 去掉结尾的"..."之后以"/"结尾，说明名单是完整的；否则最后一个名字被截断
        complete = text.endswith("/")
    names = [name.strip() for name in text.split("/") if name.strip()]
    dropped = 0
    if not complete and names:
        names.pop()
        dropped = 1
    return names, dropped


def split_people_line(line):
    """解析豆瓣的"导演: … 主演: …"这一行。

    返回 (导演名单, 主演名单, 丢弃的导演名字数, 丢弃的主演名字数)。
    没有"主演:"时主演为空列表。
    """
    line = str(line).replace("\xa0", " ").replace("：", ":").strip()
    cast_text = ""
    if "主演:" in line:
        director_text, cast_text = line.split("主演:", 1)
    else:
        director_text = line
    director_text = DIRECTOR_LABEL_RE.sub("", director_text).strip()
    directors, dropped_directors = _split_names(director_text)
    casts, dropped_casts = _split_names(cast_text)
    return directors, casts, dropped_directors, dropped_casts


def map_genres(genres_zh, name_to_code):
    """按对照表把中文类型转成英文代码。返回 (英文代码列表, 对照表里没有的类型列表)。"""
    codes, unknown = [], []
    for name in str(genres_zh).split():
        code = name_to_code.get(name)
        if code is None:
            unknown.append(name)
        elif code not in codes:
            codes.append(code)
    return codes, unknown


def _has_text(value):
    return value is not None and not pd.isna(value) and bool(str(value).strip())


def douban_name_variants(title, original_title, alt_title):
    """一部豆瓣电影可以用来匹配的归一化片名。

    包括原名、港台译名中的每一项（去掉结尾的"(港)""(台)"）；没有原名时用中文片名。
    """
    names = [str(original_title)] if _has_text(original_title) else [str(title)]
    if _has_text(alt_title):
        names.extend(str(alt_title).split("/"))
    variants = set()
    for name in names:
        name = REGION_SUFFIX_RE.sub("", name).strip()
        if name:
            variants.add(normalize_title(name))
    return variants


# ---------- 异常值 ----------
def iqr_outliers(values):
    """四分位距法：小于 Q1 - 1.5 IQR 或大于 Q3 + 1.5 IQR 的记为异常值。返回布尔序列。"""
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    return (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)


# ---------- 三张表的清洗 ----------
def _rename_columns(raw, expected):
    """把列名统一成小写下划线形式，并检查需要的列是否齐全。"""
    mapping = {column.lower(): column for column in raw.columns}
    missing = [name for name in expected if name not in mapping]
    if missing:
        raise ValueError(f"原始数据缺少这些列：{missing}")
def _rename_columns(raw, expected):
    """把列名统一成小写下划线形式，并检查需要的列是否齐全。

    匹配列名时忽略大小写和下划线，所以 MovieLens 的 userId 对应 user_id。
    """
    def key(name):
        return str(name).strip().lower().replace("_", "")

    mapping = {key(column): column for column in raw.columns}
    missing = [name for name in expected if key(name) not in mapping]
    if missing:
        raise ValueError(f"原始数据缺少这些列：{missing}")
    return raw.rename(columns={mapping[key(name)]: name for name in expected})


def clean_ratings(raw, movie_ids=None):
    """清洗评分表：去重，类型转换，范围校验。

    movie_ids 传入时，去掉电影表里没有的评分（这些评分无法关联到电影）。
    返回 {"ratings": DataFrame, "stats": 统计数字}。
    """
    df = _rename_columns(raw, ["user_id", "movie_id", "rating", "timestamp"])
    columns = ["user_id", "movie_id", "rating", "timestamp"]
    raw_rows = len(df)

    df = df.drop_duplicates(subset=["user_id", "movie_id"], keep="first")
    dup_removed = raw_rows - len(df)

    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    invalid_rows = int(df[columns].isna().any(axis=1).sum())
    df = df.dropna(subset=columns)

    before = len(df)
    df = df[(df["rating"] >= 0.5) & (df["rating"] <= 5.0)]
    out_of_range = before - len(df)

    orphan_rows = 0
    if movie_ids is not None:
        before = len(df)
        df = df[df["movie_id"].isin(set(movie_ids))]
        orphan_rows = before - len(df)

    df = df.astype({"user_id": "int64", "movie_id": "int64", "rating": "float64", "timestamp": "int64"})
    df = df.sort_values(["user_id", "movie_id"], ignore_index=True)
    df = df[columns]
    stats = {
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "dup_removed": dup_removed,
        "missing_cells": int(df.isna().sum().sum()),
        "out_of_range": out_of_range,
        "invalid_rows": invalid_rows,
        "orphan_rows": orphan_rows,
        "user_count": int(df["user_id"].nunique()),
    }
    return {"ratings": df, "stats": stats}


def clean_movies(raw):
    """清洗电影表：片名与年份拆分，归一化片名，类型拆分成明细表。

    返回 {"movies": DataFrame, "genres": DataFrame, "stats": 统计数字}。
    """
    df = _rename_columns(raw, ["movie_id", "title", "genres"])
    raw_rows = len(df)
    df["movie_id"] = pd.to_numeric(df["movie_id"], errors="coerce")
    df = df.dropna(subset=["movie_id"])
    df["movie_id"] = df["movie_id"].astype("int64")
    df = df.drop_duplicates(subset="movie_id", keep="first")
    dup_removed = raw_rows - len(df)
    df["title"] = df["title"].astype(str).str.strip()
    df["genres"] = df["genres"].fillna("").astype(str).str.strip()

    split = df["title"].map(split_title_year)
    df["clean_title"] = [title for title, _ in split]
    df["year"] = [year for _, year in split]
    df["norm_title"] = df["clean_title"].map(normalize_title)

    genre_rows = df[["movie_id", "genres"]].copy()
    genre_rows["genre"] = genre_rows["genres"].str.split("|")
    genre_rows = genre_rows.explode("genre")
    genre_rows = genre_rows[genre_rows["genre"].notna()]
    genre_rows = genre_rows[genre_rows["genre"].str.strip().ne("")]
    genre_rows = genre_rows[genre_rows["genre"].ne(config.NO_GENRE)]
    genre_rows = genre_rows.drop_duplicates(subset=["movie_id", "genre"])
    genre_rows = (
        genre_rows[["movie_id", "genre"]].sort_values(["movie_id", "genre"], ignore_index=True).reset_index(drop=True)
    )

    movies = df[["movie_id", "title", "clean_title", "norm_title", "year"]].copy()
    movies["year"] = movies["year"].astype("Int64")
    movies = movies.sort_values("movie_id", ignore_index=True)
    movies = movies.reset_index(drop=True)

    rated_with_genre = set(genre_rows["movie_id"])
    stats = {
        "raw_rows": raw_rows,
        "clean_rows": len(movies),
        "dup_removed": dup_removed,
        "missing_cells": int(movies.isna().sum().sum()),
        "no_year": int(movies["year"].isna().sum()),
        "no_genre": int((~movies["movie_id"].isin(rated_with_genre)).sum()),
        "genre_rows": len(genre_rows),
        "genre_kinds": int(genre_rows["genre"].nunique()),
    }
    return {"movies": movies, "genres": genre_rows, "stats": stats}


DOUBAN_COLUMNS = [
    "douban_id", "rank", "title", "original_title", "alt_title", "director", "casts", "year", "country",
    "genres_zh", "genres", "rating", "votes", "quote", "cover_url",
]


def clean_douban(records, name_to_code):
    """清洗豆瓣数据：字段解析、类型映射。

    records 是爬虫返回的记录列表（字段都是网页上的原始文字），name_to_code 是"中文名 → 英文代码"。
    返回 {"douban": DataFrame, "stats": 统计数字}。
    """
    rows = []
    dropped_directors = dropped_casts = 0
    raw_has_cast = 0  # 页面上主演一栏有内容的记录数（丢弃截断名字之前）
    unknown_genres = set()
    mapped_tokens = unknown_tokens = 0
    for record in records:
        line = str(record.get("people", "")).replace("\xa0", " ").replace("：", ":")
        cast_text = line.split("主演:", 1)[1] if "主演:" in line else ""
        if cast_text.strip():  # "主演:"后面有内容，哪怕只是省略号
            raw_has_cast += 1
        directors, casts, d_dropped, c_dropped = split_people_line(record.get("people", ""))
        dropped_directors += d_dropped
        dropped_casts += c_dropped
        codes, unknown = map_genres(record.get("genres_zh", ""), name_to_code)
        unknown_genres.update(unknown)
        mapped_tokens += len(codes)
        unknown_tokens += len(unknown)
        year = parse_douban_year(record.get("year", ""))
        votes = parse_votes(record.get("votes", ""))
        rating = record.get("rating", "")
        row = {
            "douban_id": str(record.get("douban_id", "")).strip(),
            "rank": record.get("rank", ""),
            "title": str(record.get("title", "")).strip(),
            "original_title": str(record.get("original_title", "")).strip() or None,
            "alt_title": str(record.get("alt_title", "")).strip() or None,
            "director": "/".join(directors),
            "casts": "/".join(casts) or None,
            "year": year,
            "country": join_country(record.get("country", "")),
            "genres_zh": " ".join(str(record.get("genres_zh", "")).split()),
            "genres": "|".join(codes),
            "rating": float(rating) if rating else None,
            "votes": votes,
            "quote": str(record.get("quote", "")).strip() or None,
            "cover_url": str(record.get("cover_url", "")).strip(),
        }
        for field in ("douban_id", "rank", "title", "year", "country", "genres_zh", "rating", "votes", "cover_url"):
            if row[field] in (None, ""):
                raise ValueError(f"豆瓣第 {record.get('rank', '?')} 条《{record.get('title', '?')}》缺少字段 {field}")
        rows.append(row)

    df = pd.DataFrame(rows, columns=DOUBAN_COLUMNS)
    raw_rows = len(df)
    if raw_rows:
        df["rank"] = df["rank"].astype(int)
        df["year"] = df["year"].astype(int)
        df["rating"] = df["rating"].astype(float)
        df["votes"] = df["votes"].astype(int)
        df = df.drop_duplicates(subset="douban_id", keep="first")
        df = df.sort_values("rank", ignore_index=True)
    dup_removed = raw_rows - len(df)
    stats = {
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "dup_removed": dup_removed,
        "missing_cells": int(df.isna().sum().sum()),
        "no_original_title": int(df["original_title"].isna().sum()),
        "raw_has_cast": raw_has_cast,
        "no_cast": int(df["casts"].isna().sum()),
        "no_quote": int(df["quote"].isna().sum()),
        "dropped_directors": dropped_directors,
        "dropped_casts": dropped_casts,
        "unknown_genres": sorted(unknown_genres),
        "mapped_tokens": mapped_tokens,
        "unknown_tokens": unknown_tokens,
    }
    return {"douban": df, "stats": stats}


def _match_score(movie_year, douban_year):
    """按年份规则给出匹配置信度和匹配方式。不能匹配时返回 (None, None)。"""
    if pd.isna(movie_year):
        return 0.6, "片名一致，MovieLens 无年份"
    diff = abs(int(movie_year) - int(douban_year))
    if diff == 0:
        return 1.0, "片名加年份完全一致"
    if diff == 1:
        return 0.8, "片名一致，年份相差 1 年"
    return None, None


def match_movies(movies, douban):
    """两张电影表匹配。

    归一化片名相同且年份相同，置信度 1.0；年份相差 1，置信度 0.8；
    片名相同但 MovieLens 一方没有年份，置信度 0.6。一部电影只保留置信度最高的一条。
    返回 {"match": DataFrame, "stats": 统计数字}。
    """
    index = {}  # 归一化片名 -> [(豆瓣年份, 豆瓣编号, 排名)]
    columns = douban[["title", "original_title", "alt_title", "year", "douban_id", "rank"]].itertuples(index=False, name=None)
    for title, original_title, alt_title, year, douban_id, rank in columns:
        for name in douban_name_variants(title, original_title, alt_title):
            index.setdefault(name, []).append((int(year), str(douban_id), int(rank)))

    rows = []
    for movie in movies.itertuples(index=False):
        best = None  # (置信度, 排名, 豆瓣编号, 匹配方式)
        for douban_year, douban_id, rank in index.get(movie.norm_title, []):
            score, method = _match_score(movie.year, douban_year)
            if score is None:
                continue
            if best is None or score > best[0] or (score == best[0] and rank < best[1]):
                best = (score, rank, douban_id, method)
        if best is not None:
            rows.append((int(movie.movie_id), best[2], best[3], best[0]))

    match = pd.DataFrame(rows, columns=["movie_id", "douban_id", "match_method", "score"])
    if len(match):
        match = match.sort_values("movie_id", ignore_index=True)
        match["movie_id"] = match["movie_id"].astype("int64")
        match["score"] = match["score"].astype(float)
    stats = {
        "matched": len(match),
        "douban_total": len(douban),
        "movie_total": len(movies),
        "by_method": match["match_method"].value_counts().to_dict() if len(match) else {},
    }
    return {"match": match, "stats": stats}
