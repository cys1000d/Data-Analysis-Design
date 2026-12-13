"""用户聚类（成员 B）。见需求和开发文档 5.4 节。

每位用户的特征：19 个类型的评分占比、平均评分、评分标准差、评分数的常用对数。
特征先标准化，再用 K-Means 聚类。簇数 K 在给定范围内选取轮廓系数最大的一个。
"""
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src import config
from src.data import access
from src.models.classification import GENRE_FEATURES

NAME_ZH = {code: name for code, name, _ in config.GENRE_DICT}
MEAN_LABEL, STD_LABEL, LOG_COUNT_LABEL = "平均评分", "评分标准差", "评分数（常用对数）"
USER_FEATURES = [NAME_ZH[genre] for genre in GENRE_FEATURES] + [MEAN_LABEL, STD_LABEL, LOG_COUNT_LABEL]


def cluster_label(cluster):
    """簇的编号转成"第 1 类"这样的名称。编号从 1 开始。"""
    return f"第 {cluster + 1} 类"


def build_user_features(ratings, genres):
    """整理出每位用户的特征，返回 (特征表, 各用户对各类型的评分数)。

    评分占比 = 该用户给某类电影的评分数 ÷ 他的评分数。一部电影属于几个类型就计入几次。
    """
    counts = ratings.merge(genres, on="movie_id", how="left").groupby(["user_id", "genre"]).size().unstack(fill_value=0)
    for genre in GENRE_FEATURES:  # 数据里没有的类型补上一列 0
        if genre not in counts.columns:
            counts[genre] = 0
    counts = counts.loc[sorted(counts.index), GENRE_FEATURES]
    counts.columns = [NAME_ZH[genre] for genre in GENRE_FEATURES]

    share = counts.div(ratings.groupby("user_id").size(), axis=0)  # 每一行的和不超过 1
    stats = ratings.groupby("user_id")["rating"].agg(mean_rating="mean", rating_std="std", rating_count="size")
    features = pd.concat([share, stats], axis=1)
    features[LOG_COUNT_LABEL] = np.log10(features.pop("rating_count"))
    features = features.rename(columns={"mean_rating": MEAN_LABEL, "rating_std": STD_LABEL})
    features.index.name = "user_id"
    return features[USER_FEATURES], counts


def run_clustering(k_min=None, k_max=None):
    """用户聚类的完整流程。k_min、k_max 是簇数的范围。返回字典：

    metrics      各 K 的指标表：k、inertia（簇内误差平方和）、silhouette（轮廓系数）
    best_k       选定的簇数，即轮廓系数最大的 K
    labels       每位用户的簇标签：user_id、cluster、cluster_name
    profile      每个簇的画像：cluster、cluster_name、size、share、mean_rating、rating_count、top_genres
    genre_share  各簇的类型偏好（平均评分占比），行是簇，列是类型，用于画热力图
    pca          每位用户降到两维后的坐标：user_id、cluster、pc1、pc2
    explained    两个主成分解释的方差比例
    info         用户数、特征数等
    """
    k_min = config.CLUSTER_K_MIN if k_min is None else int(k_min)
    k_max = config.CLUSTER_K_MAX if k_max is None else int(k_max)
    if not 2 <= k_min <= k_max:
        raise ValueError("簇数范围应当满足 2 ≤ 最小值 ≤ 最大值")
    started = time.perf_counter()

    ratings, genres = access.get_ratings(), access.get_movie_genres()
    features, counts = build_user_features(ratings, genres)
    scaled = StandardScaler().fit_transform(features.to_numpy(dtype=float))

    metrics, models = [], {}
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, random_state=config.RANDOM_SEED, n_init=10).fit(scaled)
        models[k] = model
        metrics.append({"k": k, "inertia": float(model.inertia_), "silhouette": float(silhouette_score(scaled, model.labels_))})
    metrics = pd.DataFrame(metrics)
    best_k = int(metrics.loc[metrics["silhouette"].idxmax(), "k"])  # 轮廓系数相同时取小的 K
    best = models[best_k]

    labels = pd.DataFrame({"user_id": features.index, "cluster": best.labels_})
    labels["cluster_name"] = labels["cluster"].map(cluster_label)

    # 用户画像：每个簇的人数、平均评分、评分最多的三个类型
    rating_stats = ratings.groupby("user_id")["rating"].agg(mean_rating="mean", rating_count="size")
    profile_rows = []
    for cluster in range(best_k):
        members = labels.loc[labels["cluster"] == cluster, "user_id"]
        genre_totals = counts.loc[members].sum().sort_values(ascending=False)
        profile_rows.append(
            {
                "cluster": cluster,
                "cluster_name": cluster_label(cluster),
                "size": int(len(members)),
                "share": len(members) / len(labels),
                "mean_rating": float(rating_stats.loc[members, "mean_rating"].mean()),
                "rating_count_mean": float(rating_stats.loc[members, "rating_count"].mean()),
                "top_genres": "、".join(genre_totals.index[:3]),
            }
        )
    profile = pd.DataFrame(profile_rows)

    genre_share = features.loc[labels["user_id"], [NAME_ZH[g] for g in GENRE_FEATURES]].copy()
    genre_share["cluster"] = best.labels_
    genre_share = genre_share.groupby("cluster").mean()
    genre_share.index = [cluster_label(cluster) for cluster in genre_share.index]
    genre_share.index.name = "cluster"

    coords = PCA(n_components=2, random_state=config.RANDOM_SEED).fit(scaled)
    pca = labels.copy()
    pca[["pc1", "pc2"]] = coords.transform(scaled)
    pca = pca[["user_id", "cluster", "cluster_name", "pc1", "pc2"]]

    return {
        "metrics": metrics,
        "best_k": best_k,
        "labels": labels,
        "profile": profile,
        "genre_share": genre_share,
        "pca": pca,
        "explained": coords.explained_variance_ratio_.tolist(),
        "info": {
            "n_users": int(len(features)),
            "n_features": int(features.shape[1]),
            "k_min": k_min,
            "k_max": k_max,
            "seconds": time.perf_counter() - started,
        },
    }
