"""热门榜与加权评分榜（成员 B）。公式见需求和开发文档 5.2.1 节。

评分人数少的电影，平均分不可靠。用评分人数对平均分做加权，人数越少的结果越接近整体平均分：
    WR(i) = v(i) / (v(i) + m) * R(i) + m / (v(i) + m) * C
"""
import numpy as np
import pandas as pd

from src import config

RANK_COLUMNS = ["movie_id", "title", "year", "genres", "rating_count", "mean_rating"]


class PopularityRecommender:
    """热门榜（按评分人数排序）和加权评分榜。"""

    def __init__(self):
        self.global_mean = np.nan
        self.movie_stats = pd.DataFrame(columns=["movie_id", "rating_count", "mean_rating"])
        self.movies = pd.DataFrame(columns=["movie_id", "title", "year", "genres"])

    def fit(self, ratings, movies=None):
        """ratings 的列是 user_id、movie_id、rating；movies 提供片名、年份和类型。"""
        stats = ratings.groupby("movie_id")["rating"].agg(rating_count="size", mean_rating="mean").reset_index()
        self.movie_stats = stats
        self.global_mean = float(ratings["rating"].mean())
        if movies is not None:
            self.movies = movies[["movie_id", "title", "year", "genres"]].copy()
        return self

    def _rank_table(self, stats, score_column):
        """把评分统计和电影信息合并，按得分从高到低排列。得分相同时评分人数多的在前。"""
        table = stats.merge(self.movies, how="left", on="movie_id")
        table = table.sort_values([score_column, "rating_count", "movie_id"], ascending=[False, False, True])
        table = table.reset_index(drop=True)
        return table[RANK_COLUMNS + [score_column]]

    def weighted_rank(self, m=None):
        """加权评分榜。只有评分人数不少于 m 的电影进入榜单。"""
        m = config.WEIGHTED_RANK_M if m is None else m
        stats = self.movie_stats[self.movie_stats["rating_count"] >= m].copy()
        v = stats["rating_count"].astype(float)
        stats["weighted_rating"] = v / (v + m) * stats["mean_rating"] + m / (v + m) * self.global_mean
        return self._rank_table(stats, "weighted_rating")

    def top_n(self, n=config.TOP_N, m=None):
        """加权评分榜的前 n 部。"""
        return self.weighted_rank(m).head(int(n))

    def popular_rank(self, min_ratings=None):
        """按评分人数排序的热门榜。min_ratings 传入时只保留候选电影。"""
        stats = self.movie_stats
        if min_ratings is not None:
            stats = stats[stats["rating_count"] >= min_ratings]
        stats = stats.assign(popularity=stats["rating_count"].astype(float))
        return self._rank_table(stats, "popularity")

    def recommend(self, user_id, n=config.TOP_N, m=None):
        """冷启动推荐：用户没有可用的评分时，返回加权评分榜。"""
        return self.top_n(n, m)
