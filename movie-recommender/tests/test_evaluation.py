"""模型评估的测试，对应测试用例 T13~T16：评分预测评估、可复现性、分类、聚类。"""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.models import run_classification, run_clustering, run_rating_prediction_evaluation, run_top_n_evaluation
from src.models.evaluation import split_rating_prediction, split_top_n


@pytest.fixture(scope="module")
def rating_table():
    return run_rating_prediction_evaluation()


@pytest.fixture(scope="module")
def top_n_table():
    return run_top_n_evaluation()


@pytest.fixture(scope="module")
def classification():
    return run_classification()


@pytest.fixture(scope="module")
def clustering():
    return run_clustering(2, 6)


# ---------- 数据划分 ----------
def test_rating_split(ratings):
    train, test = split_rating_prediction(ratings)
    assert abs(len(test) - len(ratings) * config.RATING_TEST_SIZE) <= 1  # 比例是 8:2，条数取整
    assert len(train) + len(test) == len(ratings)
    assert not set(zip(train["user_id"], train["movie_id"])) & set(zip(test["user_id"], test["movie_id"]))
    again_train, _ = split_rating_prediction(ratings)
    assert again_train.equals(train)  # 随机种子固定，划分相同


def test_top_n_split_holds_out_last_ten(ratings):
    train, test = split_top_n(ratings)
    assert (test.groupby("user_id").size() == config.TOPN_HOLDOUT).all()  # 每位用户留出 10 条
    assert train.groupby("user_id").size().min() >= 10  # 留出之后训练集里仍有数据
    assert (train.groupby("user_id")["timestamp"].max() <= test.groupby("user_id")["timestamp"].min()).all()
    assert len(train) + len(test) == len(ratings)


# ---------- T13 评分预测评估 ----------
def test_rating_prediction_table(rating_table):
    assert list(rating_table.columns) == ["method", "rmse", "mae", "seconds"]
    assert rating_table["method"].tolist() == ["全局平均分", "用户平均分", "协同过滤", "矩阵分解"]
    assert (rating_table["rmse"] > 0).all() and (rating_table["mae"] > 0).all()
    assert (rating_table["rmse"] >= rating_table["mae"]).all()  # 同一组误差的 RMSE 不小于 MAE
    assert (rating_table["seconds"] > 0).all()


def test_models_beat_global_mean(rating_table):
    """协同过滤和矩阵分解的 RMSE 都低于始终预测全局平均分。"""
    value = rating_table.set_index("method")
    baseline = value.loc["全局平均分", "rmse"]
    assert value.loc["协同过滤", "rmse"] < baseline
    assert value.loc["矩阵分解", "rmse"] < baseline


# ---------- T14 结果可复现 ----------
def test_rating_prediction_is_reproducible(rating_table):
    again = run_rating_prediction_evaluation()
    pd.testing.assert_frame_equal(rating_table.drop(columns="seconds"), again.drop(columns="seconds"))


def test_top_n_evaluation_is_reproducible(top_n_table):
    assert top_n_table.equals(run_top_n_evaluation())


def test_classification_is_reproducible(classification):
    again = run_classification()
    pd.testing.assert_frame_equal(classification["metrics"].drop(columns="seconds"), again["metrics"].drop(columns="seconds"))
    pd.testing.assert_frame_equal(classification["importance"], again["importance"])
    pd.testing.assert_frame_equal(classification["coefficients"], again["coefficients"])


def test_clustering_is_reproducible(clustering):
    again = run_clustering(2, 6)
    pd.testing.assert_frame_equal(clustering["labels"], again["labels"])
    pd.testing.assert_frame_equal(clustering["metrics"], again["metrics"])


# ---------- F7.2 Top-N 评估 ----------
def test_top_n_table(top_n_table):
    assert list(top_n_table.columns) == ["method", "precision", "recall", "coverage"]
    assert top_n_table["method"].tolist() == ["热门榜", "协同过滤", "矩阵分解"]
    numbers = top_n_table[["precision", "recall", "coverage"]]
    assert ((numbers >= 0) & (numbers <= 1)).all().all()
    value = top_n_table.set_index("method")
    # 每位用户留出 10 条评分，喜欢的电影不超过 10 部，与 N = 10 相同：每个用户的召回率不低于精确率
    assert value["recall"].ge(value["precision"]).all()


# ---------- T15 分类 ----------
def test_classification_outputs(classification):
    metrics = classification["metrics"]
    assert metrics["model"].tolist() == ["逻辑回归", "决策树", "随机森林"]  # 三种模型
    for column in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert column in metrics.columns and metrics[column].between(0, 1).all()
    info = classification["info"]
    assert (info["n_samples"], info["n_positive"]) == (2_269, 277)  # 文档 5.3 节：277 部高分电影
    assert info["positive_rate"] == pytest.approx(0.1221, abs=1e-4)
    assert info["n_train"] + info["n_test"] == info["n_samples"]
    for name, matrix in classification["confusion"].items():
        assert matrix.shape == (2, 2) and matrix.sum() == info["n_test"]  # 每种模型都有混淆矩阵
    assert set(classification["roc"]) == {"逻辑回归", "决策树", "随机森林"}
    for curve in classification["roc"].values():  # 每种模型都有 ROC 曲线
        assert {"fpr", "tpr", "threshold"} <= set(curve.columns)
        assert curve["fpr"].is_monotonic_increasing and curve["tpr"].is_monotonic_increasing
    importance = classification["importance"]
    assert len(importance) == info["n_features"] == 21  # 19 个类型、上映年份、评分人数的常用对数
    assert importance["importance"].sum() == pytest.approx(1.0)
    assert {"上映年份", "评分人数（常用对数）"} < set(importance["feature"])
    assert len(classification["coefficients"]) == info["n_features"]


def test_classification_threshold_changes_labels(ratings, movies, genres):
    from src.models.classification import build_dataset

    strict = build_dataset(movies, genres, ratings, min_votes=10, threshold=4.0)["label"].sum()
    loose = build_dataset(movies, genres, ratings, min_votes=10, threshold=3.5)["label"].sum()
    assert loose > strict


# ---------- T16 聚类 ----------
def test_clustering_labels_every_user(clustering, ratings):
    labels = clustering["labels"]
    assert len(labels) == 610 and labels["user_id"].is_unique  # 610 位用户都有簇标签
    assert set(labels["user_id"]) == set(ratings["user_id"])
    assert labels["cluster"].between(0, clustering["best_k"] - 1).all()
    assert clustering["info"]["n_features"] == 22  # 19 个类型的评分占比、平均评分、评分标准差、评分数对数


def test_clustering_chooses_k_by_silhouette(clustering):
    metrics = clustering["metrics"]
    assert list(metrics.columns) == ["k", "inertia", "silhouette"]
    assert metrics["k"].tolist() == [2, 3, 4, 5, 6]
    assert metrics["inertia"].is_monotonic_decreasing  # 簇数越多，簇内误差平方和越小
    assert clustering["best_k"] == int(metrics.loc[metrics["silhouette"].idxmax(), "k"])


def test_clustering_profile(clustering):
    profile = clustering["profile"]
    assert {"cluster", "cluster_name", "size", "share", "mean_rating", "top_genres"} <= set(profile.columns)
    assert profile["size"].sum() == 610 and profile["share"].sum() == pytest.approx(1.0)
    assert profile["top_genres"].str.count("、").eq(2).all()  # 评分最多的三个类型
    assert clustering["genre_share"].shape == (clustering["best_k"], 19)
    assert clustering["pca"][["pc1", "pc2"]].notna().all().all()
    assert len(clustering["explained"]) == 2


def test_clustering_rejects_bad_range():
    with pytest.raises(ValueError):
        run_clustering(5, 2)
