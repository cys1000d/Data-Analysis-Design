"""一键初始化：采集 → 清洗 → 入库 → 质量报告 → 写日志（成员 A）。

scripts/build_database.py 和界面上的"更新数据"按钮都调用 run_pipeline。
"""
import time

import pandas as pd

from src import config
from src.crawler import douban, movielens
from src.crawler._http import CrawlError
from src.data import cleaning, database

OUTLIER_COLUMNS = ["source", "record_id", "field", "value"]


class PipelineError(RuntimeError):
    """初始化没有完成。"""


def _build_quality_report(movies_pack, ratings_pack, douban_pack, unrated_movies, movie_outliers, douban_outliers):
    """按 3.6 节的格式整理数据质量报告，返回 (报告表, 补充说明表)。"""
    r, m, d = ratings_pack["stats"], movies_pack["stats"], douban_pack["stats"]
    report = pd.DataFrame(
        [
            {
                "table_name": "rating",
                "raw_rows": r["raw_rows"],
                "clean_rows": r["clean_rows"],
                "dup_removed": r["dup_removed"],
                "missing_cells": r["missing_cells"],
                "outliers": 0,
                "note": (
                    f"评分限定在 0.5~5.0，范围外的记录 {r['out_of_range']} 条；"
                    f"编号或评分无法转换的记录 {r['invalid_rows']} 条；关联不到电影表的评分 {r['orphan_rows']} 条"
                ),
            },
            {
                "table_name": "movie",
                "raw_rows": m["raw_rows"],
                "clean_rows": m["clean_rows"],
                "dup_removed": m["dup_removed"],
                "missing_cells": m["missing_cells"],
                "outliers": movie_outliers,
                "note": (
                    f"{m['no_year']} 部电影没有年份；{m['no_genre']} 部电影没有标注类型；"
                    f"{unrated_movies} 部电影没有任何评分，保留在表中；异常值按评分人数用四分位距法标记，只标记不删除"
                ),
            },
            {
                "table_name": "movie_genre",
                "raw_rows": m["genre_rows"] + m["dup_removed"],
                "clean_rows": m["genre_rows"],
                "dup_removed": 0,
                "missing_cells": 0,
                "outliers": 0,
                "note": f"按竖线拆开后共 {m['genre_kinds']} 种类型；{config.NO_GENRE} 不写入明细表",
            },
            {
                "table_name": "douban_movie",
                "raw_rows": d["raw_rows"],
                "clean_rows": d["clean_rows"],
                "dup_removed": d["dup_removed"],
                "missing_cells": d["missing_cells"],
                "outliers": douban_outliers,
                "note": (
                    f"原名缺失 {d['no_original_title']} 条，主演缺失 {d['no_cast']} 条，简介缺失 {d['no_quote']} 条；"
                    f"被截断的名字已丢弃；异常值按评价人数用四分位距法标记，只标记不删除"
                ),
            },
        ],
        columns=["table_name", "raw_rows", "clean_rows", "dup_removed", "missing_cells", "outliers", "note"],
    )

    match = douban_pack.get("match_stats", {})
    matched = match.get("matched", 0)
    douban_total = d["clean_rows"]
    movie_total = m["clean_rows"]
    by_method = match.get("by_method", {})
    method_text = "；".join(f"{method} {count} 部" for method, count in sorted(by_method.items(), key=lambda x: -x[1]))
    notes = pd.DataFrame(
        [
            ("两张电影表匹配成功数", f"{matched} 部"),
            ("匹配率（占豆瓣电影）", f"{matched / douban_total:.1%}" if douban_total else "无豆瓣数据"),
            ("匹配率（占 MovieLens 电影）", f"{matched / movie_total:.2%}" if movie_total else ""),
            ("匹配方式", method_text or "无"),
            (
                "被丢弃的截断名字个数",
                f"导演 {d['dropped_directors']} 个，主演 {d['dropped_casts']} 个，共 "
                f"{d['dropped_directors'] + d['dropped_casts']} 个",
            ),
            (
                "主演字段的完整情况",
                f"页面上主演一栏有内容的 {d['raw_has_cast']} 条，没有主演信息的 "
                f"{douban_total - d['raw_has_cast']} 条；丢弃被截断的名字后，有完整主演的 "
                f"{douban_total - d['no_cast']} 条，其余 {d['no_cast']} 条留空",
            ),
            ("对照表里缺少的类型", "、".join(d["unknown_genres"]) if d["unknown_genres"] else "无"),
            (
                "豆瓣类型映射",
                f"映射成功 {d['mapped_tokens']} 个，对照表里没有 {d['unknown_tokens']} 个",
            ),
        ],
        columns=["item", "value"],
    )
    return report, notes


def run_pipeline(force_douban=False, force_movielens=False, progress=None):
    """依次完成采集、清洗、入库、质量报告，并把每个步骤的结果写入 data_log。

    force_douban 为 True 时强制重新爬取豆瓣；force_movielens 为 True 时强制重新下载 MovieLens。
    progress 是回调函数，用来报告进度，参数是一段文字。
    返回本次运行的摘要。豆瓣数据不可用时不中断，只导入 MovieLens；MovieLens 不可用时抛出 PipelineError。
    """
    started = time.perf_counter()
    notify = progress or (lambda message: None)
    logs = []  # 本次运行写进 data_log 的行：(步骤, 状态, 说明)

    def fail(message, error=None):
        """中途失败时也把日志写进数据库，界面上能看到失败的原因。"""
        logs.append((database.LOG_STEP_DONE, "失败", message))
        database.write_logs(logs)
        raise PipelineError(message) from error

    # ---- 1. 爬取豆瓣 Top250 ----
    douban_records, douban_pages, douban_status, douban_message = [], [], "失败", ""
    try:
        notify("正在准备豆瓣 Top250 数据……")
        result = douban.crawl(force=force_douban, progress=progress)
        douban_records, douban_pages = result["records"], result["pages"]
        fallback_pages = [page["page"] for page in douban_pages if page["fallback"]]
        fetched = sum(page["status"] == "成功" for page in douban_pages)
        if fallback_pages:
            douban_status = "使用存档"
            douban_message = f"第 {fallback_pages[0]} 页抓取失败，已停止爬取并改用存档；共读取 {len(douban_records)} 条"
        elif fetched == len(douban_pages):
            douban_status = "成功"
            douban_message = f"{fetched} 页全部抓取成功，共 {len(douban_records)} 条"
        else:
            douban_status = "使用存档"
            douban_message = f"存档已存在，未联网爬取；从存档读取 {len(douban_records)} 条"
    except CrawlError as e:
        douban_message = f"豆瓣数据不可用：{e}"
    logs.append(("爬取豆瓣", douban_status, douban_message))

    # ---- 2. 下载 MovieLens ----
    notify("正在准备 MovieLens 数据……")
    try:
        entries = movielens.download(force=force_movielens, progress=progress)
    except CrawlError as e:
        logs.append(("下载 MovieLens", "失败", str(e)))
        fail(f"MovieLens 数据不可用，初始化中止。{e} 可以按 README 的说明从官网手动下载。", e)
    downloaded = [entry for entry in entries if entry["status"] == "成功"]
    logs.append(
        (
            "下载 MovieLens",
            "成功" if downloaded else "使用存档",
            "；".join(f"{entry['file']} {entry['message']}" for entry in entries),
        )
    )

    try:
        # ---- 3. 清洗 ----
        notify("正在清洗数据……")
        raw_ratings = pd.read_csv(config.RATINGS_FILE)
        raw_movies = pd.read_csv(config.MOVIES_FILE)
        movies_pack = cleaning.clean_movies(raw_movies)
        ratings_pack = cleaning.clean_ratings(raw_ratings, movie_ids=movies_pack["movies"]["movie_id"])
        name_to_code = {name_zh: code for code, name_zh, _ in config.GENRE_DICT}
        douban_pack = cleaning.clean_douban(douban_records, name_to_code)
        match_pack = cleaning.match_movies(movies_pack["movies"], douban_pack["douban"])
        douban_pack["match_stats"] = match_pack["stats"]

        r_stats, m_stats = ratings_pack["stats"], movies_pack["stats"]
        d_stats, match_stats = douban_pack["stats"], match_pack["stats"]
        logs.append(
            (
                "清洗 MovieLens",
                "成功",
                f"评分 {r_stats['clean_rows']:,} 条，用户 {r_stats['user_count']:,} 位；"
                f"电影 {m_stats['clean_rows']:,} 部，其中 {m_stats['no_year']} 部没有年份；类型 {m_stats['genre_kinds']} 种",
            )
        )
        if douban_records:
            unknown_text = f"，{len(d_stats['unknown_genres'])} 种类型不在对照表中" if d_stats["unknown_genres"] else ""
            logs.append(
                (
                    "清洗豆瓣",
                    "成功",
                    f"{d_stats['clean_rows']} 条记录，类型全部转成英文代码{unknown_text}；"
                    f"丢弃被截断的名字 {d_stats['dropped_directors'] + d_stats['dropped_casts']} 个",
                )
            )
        else:
            logs.append(("清洗豆瓣", "失败", douban_message))
        logs.append(
            (
                "匹配电影表",
                "成功",
                f"匹配成功 {match_stats['matched']} 部，占豆瓣电影的 "
                f"{match_stats['matched'] / max(match_stats['douban_total'], 1):.1%}",
            )
        )

        # ---- 4. 标记异常值：四分位距法，只标记不删除 ----
        ratings = ratings_pack["ratings"]
        movies = movies_pack["movies"]
        rating_counts = ratings.groupby("movie_id").size()
        flagged_counts = rating_counts[cleaning.iqr_outliers(rating_counts)]
        outlier_rows = [("movie", int(movie_id), "rating_count", int(value)) for movie_id, value in flagged_counts.items()]
        douban_movies = douban_pack["douban"]
        if len(douban_movies):
            votes = douban_movies["votes"]
            mask = cleaning.iqr_outliers(votes)
            outlier_rows += [
                ("douban_movie", int(row.douban_id), "votes", float(row.votes))
                for row in douban_movies.loc[mask, ["douban_id", "votes"]].itertuples(index=False)
            ]

        # ---- 5. 数据质量报告 ----
        unrated_movies = int((~movies["movie_id"].isin(ratings["movie_id"])).sum())
        report, notes = _build_quality_report(
            movies_pack, ratings_pack, douban_pack, unrated_movies, len(flagged_counts),
            int(mask.sum()) if len(douban_movies) else 0,
        )
    except PipelineError:
        raise
    except Exception as e:  # 数据有问题时记下原因再报错
        fail(f"清洗或入库时出错：{type(e).__name__}: {e}", e)

    # ---- 6. 写入 SQLite ----
    notify("正在写入数据库……")
    genre_dict = pd.DataFrame(config.GENRE_DICT, columns=["genre", "name_zh", "in_movielens"])
    tables = {
        "movie": movies,
        "movie_genre": movies_pack["genres"],
        "rating": ratings,
        "douban_movie": douban_movies,
        "movie_match": match_pack["match"],
        "genre_dict": genre_dict,
        "outlier_flag": pd.DataFrame(outlier_rows, columns=OUTLIER_COLUMNS),
    }
    done_status = "成功" if douban_records else "失败"
    if douban_records:
        done_message = (
            f"评分 {len(ratings):,} 条、电影 {len(movies):,} 部、豆瓣电影 {len(douban_movies)} 部已写入 "
            f"{config.DB_PATH.name}；两张电影表匹配 {match_stats['matched']} 部"
        )
    else:
        done_message = f"MovieLens 数据已导入，但{douban_message}。MovieLens 相关的功能可以正常使用"
    logs.append((database.LOG_STEP_DONE, done_status, done_message))
    try:
        database.write_database(tables, report, notes, logs)
    except Exception as e:
        raise PipelineError(f"写入数据库失败：{type(e).__name__}: {e}") from e
    notify("初始化完成")

    return {
        "ok": done_status == "成功",
        "seconds": time.perf_counter() - started,
        "message": done_message,
        "douban_status": douban_status,
        "douban_pages": douban_pages,
        "logs": pd.DataFrame(logs, columns=["step", "status", "message"]),
        "quality": report,
        "notes": notes,
    }
