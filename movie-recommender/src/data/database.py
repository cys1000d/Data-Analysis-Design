"""SQLite 数据库的表结构和写入函数（成员 A）。

数据库名 data/movie.db，用 Python 自带的 sqlite3，不需要另外安装数据库软件。
"""
import math
import sqlite3
from datetime import datetime

import pandas as pd

from src import config

LOG_STEP_DONE = "更新完成"  # 每次初始化最后写入的一行，界面用它显示"最近一次更新的时间和结果"

# 3.5 节的 7 张表，另有 3 张辅助表：
#   quality_report  数据质量报告
#   quality_note    质量报告的补充说明（匹配率、丢弃的截断名字、缺少的类型）
#   outlier_flag    用四分位距法标记的异常值
TABLES = {
    "movie": """
        CREATE TABLE IF NOT EXISTS movie (
            movie_id    INTEGER PRIMARY KEY,
            title       TEXT    NOT NULL,
            clean_title TEXT    NOT NULL,
            norm_title  TEXT    NOT NULL,
            year        INTEGER
        )""",
    "movie_genre": """
        CREATE TABLE IF NOT EXISTS movie_genre (
            movie_id INTEGER NOT NULL,
            genre    TEXT    NOT NULL,
            PRIMARY KEY (movie_id, genre),
            FOREIGN KEY (movie_id) REFERENCES movie(movie_id)
        )""",
    "rating": """
        CREATE TABLE IF NOT EXISTS rating (
            user_id    INTEGER NOT NULL,
            movie_id   INTEGER NOT NULL,
            rating     REAL    NOT NULL CHECK (rating BETWEEN 0.5 AND 5.0),
            timestamp  INTEGER NOT NULL,
            PRIMARY KEY (user_id, movie_id),
            FOREIGN KEY (movie_id) REFERENCES movie(movie_id)
        )""",
    "douban_movie": """
        CREATE TABLE IF NOT EXISTS douban_movie (
            douban_id      TEXT    PRIMARY KEY,
            "rank"         INTEGER NOT NULL UNIQUE,
            title          TEXT    NOT NULL,
            original_title TEXT,
            alt_title      TEXT,
            director       TEXT    NOT NULL,
            casts          TEXT,
            year           INTEGER NOT NULL,
            country        TEXT    NOT NULL,
            genres_zh      TEXT    NOT NULL,
            genres         TEXT    NOT NULL,
            rating         REAL    NOT NULL,
            votes          INTEGER NOT NULL,
            quote          TEXT,
            cover_url      TEXT    NOT NULL
        )""",
    "movie_match": """
        CREATE TABLE IF NOT EXISTS movie_match (
            movie_id     INTEGER PRIMARY KEY,
            douban_id    TEXT    NOT NULL,
            match_method TEXT    NOT NULL,
            score        REAL    NOT NULL,
            FOREIGN KEY (movie_id) REFERENCES movie(movie_id),
            FOREIGN KEY (douban_id) REFERENCES douban_movie(douban_id)
        )""",
    "genre_dict": """
        CREATE TABLE IF NOT EXISTS genre_dict (
            genre         TEXT    PRIMARY KEY,
            name_zh       TEXT    NOT NULL,
            in_movielens  INTEGER NOT NULL
        )""",
    "data_log": """
        CREATE TABLE IF NOT EXISTS data_log (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            step       TEXT    NOT NULL,
            status     TEXT    NOT NULL,
            message    TEXT,
            created_at TEXT    NOT NULL
        )""",
    "quality_report": """
        CREATE TABLE IF NOT EXISTS quality_report (
            table_name     TEXT PRIMARY KEY,
            raw_rows       INTEGER NOT NULL,
            clean_rows     INTEGER NOT NULL,
            dup_removed    INTEGER NOT NULL,
            missing_cells  INTEGER NOT NULL,
            outliers       INTEGER NOT NULL,
            note           TEXT
        )""",
    "quality_note": """
        CREATE TABLE IF NOT EXISTS quality_note (
            item  TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )""",
    "outlier_flag": """
        CREATE TABLE IF NOT EXISTS outlier_flag (
            source    TEXT    NOT NULL,
            record_id INTEGER NOT NULL,
            field     TEXT    NOT NULL,
            value     REAL    NOT NULL,
            PRIMARY KEY (source, record_id, field)
        )""",
}

# 重建时先删除子表再删除父表，否则外键约束会阻止删除
DROP_ORDER = ["movie_match", "movie_genre", "rating", "movie", "douban_movie", "genre_dict",
              "quality_report", "quality_note", "outlier_flag"]
INDEXES = ["CREATE INDEX IF NOT EXISTS idx_rating_movie ON rating(movie_id)"]


def connect(path=None):
    """打开数据库连接，并启用外键约束。"""
    conn = sqlite3.connect(str(path or config.DB_PATH))
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_schema(conn, rebuild=False):
    """建表。rebuild 为 True 时先删除已有的数据表再重建。

    data_log 不删除，日志要跨多次运行累积。整个过程在一个事务里完成。
    """
    conn.execute("BEGIN")
    try:
        if rebuild:
            for name in DROP_ORDER:
                conn.execute(f"DROP TABLE IF EXISTS {name}")
        for ddl in TABLES.values():
            conn.execute(ddl)
        for ddl in INDEXES:
            conn.execute(ddl)
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _to_python(value):
    """把单元格的值转成 Python 自带的类型；缺失值转成 None，写入数据库后是 NULL。"""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value.item() if hasattr(value, "item") else value


def insert_dataframe(conn, table, df):
    """把 DataFrame 写入数据表。表应当是刚建好的空表。"""
    columns = list(df.columns)
    if not columns:
        return 0
    placeholders = ", ".join("?" for _ in columns)
    sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
    rows = [tuple(_to_python(value) for value in row) for row in df.itertuples(index=False, name=None)]
    conn.executemany(sql, rows)
    return len(rows)


def log_step(conn, step, status, message=""):
    """往 data_log 写一行日志。status 取"成功""失败""使用存档"之一。"""
    conn.execute(
        "INSERT INTO data_log (step, status, message, created_at) VALUES (?, ?, ?, ?)",
        (step, status, message, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )


def write_logs(logs):
    """把日志行写入 data_log，每行是 (步骤, 状态, 说明)。

    数据库文件还不存在时，新建一个只有表结构的库，界面上能看到失败原因。
    """
    conn = connect()
    try:
        init_schema(conn)
        conn.execute("BEGIN")
        for step, status, message in logs:
            log_step(conn, step, status, message)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def write_database(tables, report, notes, logs):
    """重建全部数据表并写入内容。

    tables 是"表名 → DataFrame"的字典，对应 3.5 节的数据表和 outlier_flag；
    report、notes 是数据质量报告；logs 是本次运行的日志行。全部写入在一个事务里完成。
    """
    conn = connect()
    try:
        init_schema(conn, rebuild=True)
        conn.execute("BEGIN")
        for name, df in tables.items():
            insert_dataframe(conn, name, df)
        insert_dataframe(conn, "quality_report", report)
        insert_dataframe(conn, "quality_note", notes)
        for step, status, message in logs:
            log_step(conn, step, status, message)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
