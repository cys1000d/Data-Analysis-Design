"""高分电影识别（成员 B）。见需求和开发文档 5.3 节。

样本：评分人数不少于门槛的电影，每行一部。
标签：平均评分不低于阈值的记为高分电影。
特征：19 个类型（每个类型一列）、上映年份、评分人数的常用对数。
模型：逻辑回归、决策树、随机森林，三个模型都设置类别权重为"平衡"。
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.data import access

GENRE_FEATURES = sorted(code for code, _, in_movielens in config.GENRE_DICT if in_movielens)  # 19 个类型
FEATURE_LABELS = {code: name for code, name, in_movielens in config.GENRE_DICT if in_movielens}
FEATURE_LABELS.update({"year": "上映年份", "log_count": "评分人数（常用对数）"})  # 特征在图和表中的中文名称
FEATURES = GENRE_FEATURES + ["year", "log_count"]
NON_HIGH, HIGH = 0, 1  # 标签：0 非高分电影，1 高分电影


def build_dataset(movies, genres, ratings, min_votes=None, threshold=None):
    """整理出分类用的样本，一行一部电影。多出 rating_count、mean_rating、label 三列和 19 个类型的列。"""
    min_votes = config.CLASS_MIN_VOTES if min_votes is None else min_votes
    threshold = config.HIGH_RATING_THRESHOLD if threshold is None else threshold
    stats = ratings.groupby("movie_id")["rating"].agg(rating_count="size", mean_rating="mean").reset_index()
    data = movies.merge(stats, on="movie_id", how="inner")
    data = data[data["rating_count"] >= min_votes].copy()

    # 类型哑变量：电影有这个类型记为 1，没有记为 0
    labeled = genres[genres["movie_id"].isin(data["movie_id"])]
    wide = labeled.assign(value=1).pivot(index="movie_id", columns="genre", values="value")
    for genre in GENRE_FEATURES:
        data[genre] = data["movie_id"].map(wide[genre]).fillna(0).astype(int) if genre in wide.columns else 0

    data["log_count"] = np.log10(data["rating_count"])
    data["label"] = (data["mean_rating"] >= threshold).astype(int)
    return data.reset_index(drop=True)


def make_models(seed=None):
    """三种分类模型。没有年份的电影用训练集的年份中位数填补；逻辑回归先把特征标准化。"""
    seed = config.RANDOM_SEED if seed is None else seed
    return {
        "逻辑回归": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=5000, random_state=seed),
        ),
        "决策树": make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeClassifier(class_weight="balanced", random_state=seed),
        ),
        "随机森林": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(class_weight="balanced", n_estimators=300, random_state=seed, n_jobs=-1),
        ),
    }


def run_classification(threshold=None, min_votes=None):
    """高分电影识别的完整流程。返回字典：

    metrics        各模型的指标表：model、accuracy、precision、recall、f1、roc_auc、train_accuracy、seconds
    confusion      {模型名: 2×2 混淆矩阵}，行是实际类别，列是预测类别
    roc            {模型名: ROC 曲线数据}，列是 fpr、tpr、threshold
    importance     随机森林的特征重要性：feature、importance
    coefficients   逻辑回归的系数：feature、coefficient
    info           样本数、高分电影数和占比等
    """
    threshold = config.HIGH_RATING_THRESHOLD if threshold is None else threshold
    min_votes = config.CLASS_MIN_VOTES if min_votes is None else min_votes
    data = build_dataset(access.get_movies(), access.get_movie_genres(), access.get_ratings(), min_votes, threshold)

    X = data[FEATURES].to_numpy(dtype=float)  # 没有年份的电影是 NaN，交给模型里的 SimpleImputer 填补
    y = data["label"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.CLASS_TEST_SIZE, stratify=y, random_state=config.RANDOM_SEED
    )

    metrics, confusion, roc, importance, coefficients = [], {}, {}, pd.DataFrame(), pd.DataFrame()
    for name, model in make_models().items():
        started = time.perf_counter()
        model.fit(X_train, y_train)
        seconds = time.perf_counter() - started
        probability = model.predict_proba(X_test)[:, 1]
        prediction = (probability >= 0.5).astype(int)
        if len(np.unique(y_test)) < 2:
            auc = np.nan
        else:
            auc = float(roc_auc_score(y_test, probability))
        metrics.append(
            {
                "model": name,
                "accuracy": float(accuracy_score(y_test, prediction)),
                "precision": float(precision_score(y_test, prediction, zero_division=0)),
                "recall": float(recall_score(y_test, prediction, zero_division=0)),
                "f1": float(f1_score(y_test, prediction, zero_division=0)),
                "roc_auc": auc,
                "train_accuracy": float(accuracy_score(y_train, model.predict(X_train))),
                "seconds": seconds,
            }
        )
        confusion[name] = confusion_matrix(y_test, prediction, labels=[NON_HIGH, HIGH])
        fpr, tpr, cut = roc_curve(y_test, probability)
        roc[name] = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": cut})

        forest = model.named_steps.get("randomforestclassifier")
        logistic = model.named_steps.get("logisticregression")
        if forest is not None:
            importance = pd.DataFrame(
                {"feature": [FEATURE_LABELS[f] for f in FEATURES], "importance": forest.feature_importances_}
            ).sort_values("importance", ascending=False, ignore_index=True)
        if logistic is not None:
            coefficients = pd.DataFrame(
                {"feature": [FEATURE_LABELS[f] for f in FEATURES], "coefficient": logistic.coef_[0]}
            )
    # 按系数的绝对值从大到小排列
    order = coefficients["coefficient"].abs().sort_values(ascending=False).index
    coefficients = coefficients.loc[order].reset_index(drop=True)

    positive = int(y.sum())
    return {
        "metrics": pd.DataFrame(metrics),
        "confusion": confusion,
        "roc": roc,
        "importance": importance,
        "coefficients": coefficients,
        "info": {
            "threshold": threshold,
            "min_votes": min_votes,
            "n_samples": int(len(y)),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "n_positive": positive,
            "positive_rate": positive / len(y),
            "n_features": len(FEATURES),
        },
    }
