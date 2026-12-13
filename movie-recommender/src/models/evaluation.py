"""模型评估（成员 B）。评估方案见需求和开发文档 5.5 节。

评分预测的评估：评分记录随机划分为训练集 80%、测试集 20%，比较全局平均分、用户平均分、
协同过滤、矩阵分解四种方法的 RMSE 和 MAE。
Top-N 推荐的评估：每位用户按时间留出最后 10 条评分作为测试集，比较热门榜、协同过滤、
矩阵分解三种方法的 Precision@N、Recall@N、Coverage@N。

数据划分和模型训练的随机种子都是 42，所以连续运行两次的结果相同（运行时间除外）。
"""
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.data import access
from src.models.item_cf import ItemCFRecommender
from src.models.mf import MatrixFactorization
from src.models.popularity import PopularityRecommender

GLOBAL_MEAN, USER_MEAN, ITEM_CF, MF = "全局平均分", "用户平均分", "协同过滤", "矩阵分解"
POPULAR = "热门榜"
TOP_N_METHODS = [POPULAR, ITEM_CF, MF]


def rating_metrics(truth, prediction):
    """由真实评分和预测评分算出 RMSE 和 MAE。"""
    error = np.asarray(truth, dtype=float) - np.asarray(prediction, dtype=float)
    return float(np.sqrt(np.mean(error ** 2))), float(np.mean(np.abs(error)))


def split_rating_prediction(ratings, test_size=None, seed=None):
    """评分记录随机划分为训练集和测试集，返回 (训练集, 测试集)。"""
    return train_test_split(
        ratings,
        test_size=config.RATING_TEST_SIZE if test_size is None else test_size,
        random_state=config.RANDOM_SEED if seed is None else seed,
    )


def split_top_n(ratings, holdout=None):
    """每位用户按时间留出最后 holdout 条评分作为测试集，其余作为训练集。返回 (训练集, 测试集)。"""
    holdout = config.TOPN_HOLDOUT if holdout is None else holdout
    ordered = ratings.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)
    position = ordered.groupby("user_id").cumcount()
    size = ordered.groupby("user_id")["movie_id"].transform("size")
    is_test = position >= size - holdout
    return ordered[~is_test].reset_index(drop=True), ordered[is_test].reset_index(drop=True)


def top_n_metrics(recommendations, liked, n_candidates, n):
    """由各用户的推荐结果算出 Precision@N、Recall@N、Coverage@N。

    recommendations 是 {user_id: [推荐的电影编号]}，liked 是 {user_id: {测试集中喜欢的电影编号}}。
    Precision 和 Recall 只统计测试集中至少有一部喜欢电影的用户。
    """
    precision, recall = [], []
    for user, recs in recommendations.items():
        hits = len(set(recs) & liked.get(user, set()))
        if liked.get(user):
            precision.append(hits / n)
            recall.append(hits / len(liked[user]))
    covered = {movie for recs in recommendations.values() for movie in recs}
    return {
        "precision": float(np.mean(precision)) if precision else 0.0,
        "recall": float(np.mean(recall)) if recall else 0.0,
        "coverage": len(covered) / n_candidates if n_candidates else 0.0,
    }


def run_rating_prediction_evaluation(
    min_ratings=None, cf_k=None, factors=None, lr=None, reg=None, epochs=None, seed=None, centered=None
):
    """评分预测评估。返回 DataFrame：method、rmse、mae、seconds。"""
    ratings, movies = access.get_ratings(), access.get_movies()
    train, test = split_rating_prediction(ratings, seed=seed)
    pairs, truth = test[["user_id", "movie_id"]], test["rating"].to_numpy()

    rows = []
    started = time.perf_counter()
    rmse, mae = rating_metrics(truth, np.full(len(test), train["rating"].mean()))
    rows.append({"method": GLOBAL_MEAN, "rmse": rmse, "mae": mae, "seconds": time.perf_counter() - started})

    started = time.perf_counter()
    user_mean = train.groupby("user_id")["rating"].mean()
    prediction = pairs["user_id"].map(user_mean).fillna(train["rating"].mean()).to_numpy()
    rmse, mae = rating_metrics(truth, prediction)
    rows.append({"method": USER_MEAN, "rmse": rmse, "mae": mae, "seconds": time.perf_counter() - started})

    started = time.perf_counter()
    model = ItemCFRecommender().fit(train, min_ratings, cf_k, movies=movies, centered=centered)
    seconds = time.perf_counter() - started
    prediction = model.predict_pairs(pairs)["prediction"].to_numpy()
    rmse, mae = rating_metrics(truth, prediction)
    rows.append({"method": ITEM_CF, "rmse": rmse, "mae": mae, "seconds": seconds})

    started = time.perf_counter()
    model = MatrixFactorization().fit(train, factors, lr, reg, epochs, seed=seed, movies=movies)
    seconds = time.perf_counter() - started
    prediction = model.predict_pairs(pairs)["prediction"].to_numpy()
    rmse, mae = rating_metrics(truth, prediction)
    rows.append({"method": MF, "rmse": rmse, "mae": mae, "seconds": seconds})

    table = pd.DataFrame(rows)
    for column in ("rmse", "mae", "seconds"):
        table[column] = table[column].astype(float)
    return table


def run_top_n_evaluation(
    n=None, min_ratings=None, cf_k=None, factors=None, lr=None, reg=None, epochs=None, seed=None, centered=None
):
    """Top-N 推荐评估。返回 DataFrame：method、precision、recall、coverage。

    候选电影是训练集中评分人数不少于门槛的电影。协同过滤遇到冷启动用户时改用加权评分榜。
    """
    n = config.TOP_N if n is None else int(n)
    ratings, movies = access.get_ratings(), access.get_movies()
    train, test = split_top_n(ratings)
    liked_series = test[test["rating"] >= config.LIKED_RATING].groupby("user_id")["movie_id"].apply(set)
    liked = {int(user): set(movies_) for user, movies_ in liked_series.items()}
    users = sorted(int(user) for user in ratings["user_id"].unique())
    rated = train.groupby("user_id")["movie_id"].apply(set).to_dict()
    min_ratings = config.MIN_RATINGS if min_ratings is None else min_ratings
    candidate_count = int((train.groupby("movie_id").size() >= min_ratings).sum())

    popularity = PopularityRecommender().fit(train, movies)
    popular_ids = popularity.popular_rank(min_ratings)["movie_id"].tolist()
    cold_start_ids = popularity.top_n(n)["movie_id"].tolist()  # 冷启动：加权评分榜
    item_cf = ItemCFRecommender().fit(train, min_ratings, cf_k, movies=movies, centered=centered)
    factorization = MatrixFactorization().fit(train, factors, lr, reg, epochs, seed=seed, movies=movies)

    rows = []
    for method in TOP_N_METHODS:
        recommendations = {}
        for user in users:
            if method == POPULAR:
                recommendations[user] = [movie for movie in popular_ids if movie not in rated[user]][:n]
            elif method == ITEM_CF:
                if item_cf.is_cold(user):
                    recommendations[user] = [movie for movie in cold_start_ids if movie not in rated[user]][:n]
                else:
                    recommendations[user] = item_cf.recommend(user, n)["movie_id"].tolist()
            else:
                recommendations[user] = factorization.recommend(user, n, min_ratings=min_ratings)["movie_id"].tolist()
        row = {"method": method, **top_n_metrics(recommendations, liked, candidate_count, n)}
        rows.append(row)
    table = pd.DataFrame(rows)[["method", "precision", "recall", "coverage"]]
    for column in ("precision", "recall", "coverage"):
        table[column] = table[column].astype(float)
    return table
