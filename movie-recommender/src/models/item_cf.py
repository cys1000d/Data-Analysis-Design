"""基于物品的协同过滤（成员 B）。公式见需求和开发文档 5.2.2 节。

相似度（余弦相似度，用户没评分的位置按 0 计算）：
    sim(i, j) = Σ r(u, i) * r(u, j) / ( sqrt(Σ r(u, i)²) * sqrt(Σ r(u, j)²) )
评分预测（j 是用户评过分、并且是与 i 最相似的 k 部电影之一）：
    p(u, i) = Σ sim(i, j) * r(u, j) / Σ |sim(i, j)|，分母为 0 时取全局平均分
用户推荐的打分（j 遍历用户评过分的电影）：
    score(u, i) = Σ sim(i, j) * r(u, j)，从高到低取前 N 部

相似度只在候选电影（评分人数不少于门槛的电影）之间计算。

关于 centered 参数：直接用原始评分算余弦相似度，结果会偏向评分人数多的热门电影。
centered 为 True 时，先给每位用户的评分减去他的平均分，再按上面的公式计算（预测时把平均分加回来），
这样更看重"比用户自己的平均水平更喜欢的电影"，个性化更明显。默认按文档的公式，即 centered 为 False。
"""
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src import config

RESULT_COLUMNS = ["movie_id", "title", "year", "genres"]
STATE_VERSION = 1


def _keep_top_k(sim, k):
    """相似度矩阵每行只保留最大的 k 个，转成稀疏矩阵。"""
    size = sim.shape[0]
    if k <= 0:
        return sparse.csr_matrix((size, size))
    top = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(size), k)
    cols = top.ravel()
    values = sim[rows, cols]
    keep = values > 0
    return sparse.csr_matrix((values[keep], (rows[keep], cols[keep])), shape=(size, size))


def similarity_label(centered):
    """相似度计算方式的中文名称。"""
    return "去掉用户平均分后的余弦相似度" if centered else "原始评分的余弦相似度"


def model_path(min_ratings=None, k=None, centered=None):
    """给定参数对应的模型文件路径。"""
    min_ratings = config.MIN_RATINGS if min_ratings is None else min_ratings
    k = config.CF_K if k is None else k
    centered = config.CF_CENTERED if centered is None else centered
    return config.MODELS_DIR / f"item_cf_min{min_ratings}_k{k}_{'c' if centered else 'r'}.pkl"


def find_latest_model():
    """MODELS_DIR 下最新保存的协同过滤模型文件，没有时返回 None。"""
    files = sorted(config.MODELS_DIR.glob("item_cf_*.pkl"), key=lambda path: path.stat().st_mtime)
    return files[-1] if files else None


class ItemCFRecommender:
    """基于物品的协同过滤。"""

    def __init__(self):
        self.min_ratings = None
        self.k = None
        self.centered = None
        self.movie_ids = None  # 候选电影的 movie_id，它在数组里的位置就是矩阵的列号
        self.item_index = None  # movie_id → 列号
        self.user_index = None  # user_id → 行号
        self.ratings_matrix = None  # 用户 × 候选电影 的稀疏矩阵，没评分的位置是 0
        self.rated_mask = None  # 与 ratings_matrix 同样形状，评过分为 1，没评过分为 0
        self.rating_counts = None  # 每部候选电影的评分人数
        self.item_norms = None  # 每部电影评分向量的长度
        self.sim_k = None  # 相似度矩阵，每部电影只保留最相似的 k 部
        self.user_ratings = {}  # user_id → {movie_id: 评分矩阵里的值}，只含候选电影
        self.user_means = {}  # user_id → 该用户在训练集上的平均分
        self.global_mean = np.nan
        self.movies = pd.DataFrame(columns=RESULT_COLUMNS)  # 候选电影的片名、年份、类型
        self.trained_at = None

    # ---------- 训练 ----------
    def fit(self, ratings, min_ratings=None, k=None, movies=None, centered=None):
        """用评分表训练。

        min_ratings 是候选电影的评分人数门槛，k 是预测评分时用到的相似电影数。
        movies 提供片名、年份和类型，只用于显示。centered 见文件开头的说明。
        """
        min_ratings = config.MIN_RATINGS if min_ratings is None else min_ratings
        k = config.CF_K if k is None else k
        centered = config.CF_CENTERED if centered is None else bool(centered)
        counts = ratings.groupby("movie_id").size()
        self.movie_ids = np.array(sorted(counts[counts >= min_ratings].index))
        self.item_index = pd.Series(np.arange(len(self.movie_ids)), index=self.movie_ids)
        self.min_ratings, self.k, self.centered = int(min_ratings), int(k), centered

        data = ratings[ratings["movie_id"].isin(self.movie_ids)]
        user_codes, user_ids = pd.factorize(data["user_id"], sort=True)
        item_codes = data["movie_id"].map(self.item_index).to_numpy()
        self.user_index = pd.Series(np.arange(len(user_ids)), index=user_ids)
        means = ratings.groupby("user_id")["rating"].mean()
        self.user_means = {int(user): float(means[user]) for user in user_ids}

        values = data["rating"].to_numpy(dtype=float)
        if centered:
            values = values - means.reindex(data["user_id"]).to_numpy()
        shape = (len(user_ids), len(self.movie_ids))
        self.ratings_matrix = sparse.csr_matrix((values, (user_codes, item_codes)), shape=shape)
        self.rated_mask = sparse.csr_matrix((np.ones(len(values)), (user_codes, item_codes)), shape=shape)
        self.rating_counts = np.asarray(self.rated_mask.sum(axis=0)).ravel()
        norms = np.sqrt(self.ratings_matrix.multiply(self.ratings_matrix).sum(axis=0)).A1
        self.item_norms = np.asarray(norms, dtype=float)

        # 余弦相似度：分子是两个评分向量的点积，分母是两个向量长度的乘积
        dot = (self.ratings_matrix.T @ self.ratings_matrix).toarray()
        with np.errstate(invalid="ignore", divide="ignore"):
            sim = np.divide(
                dot, np.outer(self.item_norms, self.item_norms), out=np.zeros_like(dot), where=self.item_norms > 0
            )
        np.fill_diagonal(sim, 0.0)
        self.sim_k = _keep_top_k(sim, min(self.k, len(self.movie_ids) - 1))

        self.user_ratings = {int(user): {} for user in user_ids}
        for user, movie_id, value in zip(data["user_id"], data["movie_id"], values):
            self.user_ratings[int(user)][int(movie_id)] = float(value)

        self.global_mean = float(ratings["rating"].mean())
        if movies is not None:
            self.movies = movies[movies["movie_id"].isin(self.movie_ids)][RESULT_COLUMNS].reset_index(drop=True)
        self.trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return self

    # ---------- 内部计算 ----------
    def _similarity_row(self, position):
        """某部电影与所有候选电影的相似度，不含它本身。"""
        column = self.ratings_matrix[:, position]
        dot = (self.ratings_matrix.T @ column).toarray().ravel()
        with np.errstate(invalid="ignore", divide="ignore"):
            row = np.divide(
                dot, self.item_norms * self.item_norms[position], out=np.zeros_like(dot), where=self.item_norms > 0
            )
        row[position] = 0.0
        return row

    def _scores(self, ratings):
        """score(i) = Σ sim(i, j) * r(j)，j 遍历给定的评分。ratings 的值是评分矩阵里的值。

        把公式展开：score(i) = (1 / ‖x_i‖) * x_i · y，其中 y = Σ_j x_j * r(j) / ‖x_j‖。
        """
        positions = self.item_index.reindex(list(ratings)).fillna(-1).astype(int).to_numpy()
        values = np.array(list(ratings.values()), dtype=float)
        known = positions >= 0
        scaled = sparse.csr_matrix(
            (values[known] / self.item_norms[positions[known]], (np.zeros(int(known.sum()), dtype=int), positions[known])),
            shape=(1, len(self.movie_ids)),
        )
        weighted = self.ratings_matrix @ scaled.T  # y = Σ_j x_j * r(j) / ‖x_j‖，用户 × 1
        scores = (self.ratings_matrix.T @ weighted).toarray().ravel()  # 每部电影的评分向量与 y 的点积
        with np.errstate(invalid="ignore", divide="ignore"):
            scores = np.divide(scores, self.item_norms, out=np.zeros_like(scores), where=self.item_norms > 0)
        # 电影与它自己的相似度按公式是 1，这里把它记为 0：不计入它自己的评分
        scores[positions[known]] -= values[known]
        return scores

    def _with_movie_info(self, table):
        return table.merge(self.movies, how="left", on="movie_id")

    def _top_table(self, scores, n, score_column, exclude=()):
        """按得分从高到低取前 n 部。得分相同时评分人数多的在前；exclude 里的电影不参与。"""
        exclude = set(exclude)
        order = np.lexsort((self.movie_ids, -self.rating_counts.astype(float), -scores))
        chosen = [position for position in order if self.movie_ids[position] not in exclude][: int(n)]
        table = pd.DataFrame({"movie_id": self.movie_ids[chosen], score_column: scores[chosen]})
        return self._with_movie_info(table)

    @staticmethod
    def _empty_table(score_column):
        return pd.DataFrame(columns=RESULT_COLUMNS + [score_column])

    # ---------- 对外的接口 ----------
    def is_cold(self, user_id):
        """用户没有评分，或评分过的电影都不在候选电影中。"""
        return not self.user_ratings.get(user_id)

    def is_candidate(self, movie_id):
        return movie_id in self.item_index

    def similar(self, movie_id, n=config.TOP_N):
        """与 movie_id 最相似的 n 部候选电影，不含它本身。

        movie_id 不是候选电影时返回空表，调用方提示用户降低候选门槛。
        """
        position = self.item_index.get(movie_id)
        if position is None:
            return self._empty_table("similarity")
        row = self._similarity_row(int(position))
        order = np.lexsort((self.movie_ids, -row))
        chosen = [item for item in order if row[item] > 0][: int(n)]
        table = pd.DataFrame({"movie_id": self.movie_ids[chosen], "similarity": row[chosen]})
        return self._with_movie_info(table)

    def recommend(self, user_id, n=config.TOP_N, exclude=None):
        """给用户推荐 n 部没评过分的候选电影，按得分从高到低。

        用户没有评过分的候选电影时（冷启动）返回空表，调用方改用加权评分榜。
        """
        ratings = self.user_ratings.get(user_id, {})
        if not ratings:
            return self._empty_table("score")
        exclude = ratings if exclude is None else exclude
        return self._top_table(self._scores(ratings), n, "score", exclude=exclude)

    def recommend_from_ratings(self, ratings_df, n=config.TOP_N):
        """给一位不在训练数据里的用户推荐，例如界面上"我来评分"输入的评分。

        ratings_df 的列是 movie_id、rating。其中没有候选电影的评分时返回空表。
        """
        mean = float(ratings_df["rating"].mean())
        ratings = {
            int(movie_id): float(rating) - (mean if self.centered else 0.0)
            for movie_id, rating in zip(ratings_df["movie_id"], ratings_df["rating"])
            if movie_id in self.item_index
        }
        if not ratings:
            return self._empty_table("score")
        return self._top_table(self._scores(ratings), n, "score", exclude=ratings)

    def predict_pairs(self, pairs):
        """批量预测评分。pairs 的列是 user_id、movie_id；返回原表加一列 prediction（0.5~5.0）。

        电影不是候选电影，或用户没有评过它的近邻电影时，预测值取全局平均分。
        """
        result = pairs.reset_index(drop=True).copy()
        prediction = np.full(len(result), self.global_mean)
        item_positions = result["movie_id"].map(self.item_index)
        user_positions = result["user_id"].map(self.user_index)
        mask = (item_positions.notna() & user_positions.notna()).to_numpy()
        if mask.any():
            items = item_positions[mask].to_numpy(dtype=int)
            users = user_positions[mask].to_numpy(dtype=int)
            neighbours = self.sim_k[items]  # 每行：这部电影与它的 k 个近邻的相似度
            rated = self.rated_mask[users]  # 每行：这位用户评过分的候选电影，评过分为 1
            overlap = neighbours.multiply(rated)  # 只留下用户评过分的近邻
            numerator = np.asarray(overlap.multiply(self.ratings_matrix[users]).sum(axis=1)).ravel()
            denominator = np.asarray(abs(overlap).sum(axis=1)).ravel()
            usable = denominator > 0
            base = np.array([self.user_means[user] for user in result["user_id"][mask]]) if self.centered else 0.0
            prediction[mask] = np.where(usable, base + numerator / np.where(usable, denominator, 1.0), self.global_mean)
        result["prediction"] = np.clip(prediction, 0.5, 5.0)
        return result

    def predict(self, user_id, movie_id):
        """预测某位用户给某部电影打的分。"""
        pairs = pd.DataFrame({"user_id": [user_id], "movie_id": [movie_id]})
        return float(self.predict_pairs(pairs)["prediction"].iloc[0])

    def describe(self):
        """模型的概况，界面上显示用。"""
        return {
            "候选电影数": len(self.movie_ids),
            "参与计算的用户数": len(self.user_ratings),
            "候选电影评分人数门槛": self.min_ratings,
            "预测评分用到的相似电影数 k": self.k,
            "相似度计算方式": similarity_label(self.centered),
            "训练时间": self.trained_at,
        }

    # ---------- 保存与加载 ----------
    def save(self, path=None):
        """把模型保存到文件，返回文件路径。"""
        path = Path(path) if path else model_path(self.min_ratings, self.k, self.centered)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump({"version": STATE_VERSION, "state": self.__dict__}, handle)
        return path

    @classmethod
    def load(cls, path):
        """从文件加载模型。"""
        with open(path, "rb") as handle:
            payload = pickle.load(handle)
        model = cls()
        model.__dict__.update(payload["state"])
        return model
