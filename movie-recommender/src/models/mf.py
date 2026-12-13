"""矩阵分解（成员 B）。公式见需求和开发文档 5.2.3 节。

    p(u, i) = μ + b(u) + b(i) + p(u) · q(i)
    L = Σ (r(u, i) − p(u, i))² + λ * ( b(u)² + b(i)² + |p(u)|² + |q(i)|² )

求解方法：梯度下降。对一条评分，把 L 对各个参数求导（导数里的系数 2 并入学习率），更新规则是：
    e     = r − p(u, i)
    b(u) ← b(u) + lr * (e − λ * b(u))
    b(i) ← b(i) + lr * (e − λ * b(i))
    p(u) ← p(u) + lr * (e * q(i) − λ * p(u))
    q(i) ← q(i) + lr * (e * p(u) − λ * q(i))

逐条评分更新的随机梯度下降要用 Python 循环处理十万条评分，太慢。这里采用小批量随机梯度下降：
每批 batch_size 条评分同时更新，用 NumPy 向量化计算。同一批里的评分如果没有重复的用户和电影，
这样更新与逐条更新完全相同；有重复时，重复的参数按这一批开始时的取值计算梯度再相加。
"""
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

RESULT_COLUMNS = ["movie_id", "title", "year", "genres"]
STATE_VERSION = 1


def model_path(factors=None, epochs=None):
    """默认参数对应的模型文件路径。"""
    factors = config.MF_FACTORS if factors is None else factors
    epochs = config.MF_EPOCHS if epochs is None else epochs
    return config.MODELS_DIR / f"matrix_factorization_f{factors}_e{epochs}.pkl"


def find_latest_model():
    """MODELS_DIR 下最新保存的矩阵分解模型文件，没有时返回 None。"""
    files = sorted(config.MODELS_DIR.glob("matrix_factorization_*.pkl"), key=lambda path: path.stat().st_mtime)
    return files[-1] if files else None


class MatrixFactorization:
    """带偏置项的矩阵分解。"""

    def __init__(self):
        self.k = None
        self.lr = None
        self.reg = None
        self.epochs = None
        self.batch_size = None
        self.seed = None
        self.global_mean = np.nan
        self.user_factors = None  # 每位用户的隐向量
        self.item_factors = None  # 每部电影的隐向量
        self.user_bias = None
        self.item_bias = None
        self.user_ids = None  # user_ids[行号] 是用户编号，user_index 是反查表
        self.item_ids = None
        self.user_index = None
        self.item_index = None
        self.rating_counts = None  # 每部电影的评分人数
        self.user_rated = {}  # user_id → {评过分的 movie_id}
        self.movies = pd.DataFrame(columns=RESULT_COLUMNS)
        self.train_history = []  # [(轮数, 训练集 RMSE)]
        self.trained_at = None
        self.seconds = None

    # ---------- 训练 ----------
    def fit(
        self, train_ratings, k=None, lr=None, reg=None, epochs=None, seed=None, batch_size=None, movies=None, verbose=False
    ):
        """用训练集评分训练。train_ratings 的列是 user_id、movie_id、rating。

        k 是隐向量维数，lr 是学习率，reg 是正则系数 λ，epochs 是迭代轮数。
        movies 提供片名、年份和类型，只用于显示。
        """
        import time

        started = time.perf_counter()
        self.k = config.MF_FACTORS if k is None else int(k)
        self.lr = config.MF_LR if lr is None else float(lr)
        self.reg = config.MF_REG if reg is None else float(reg)
        self.epochs = config.MF_EPOCHS if epochs is None else int(epochs)
        self.batch_size = config.MF_BATCH_SIZE if batch_size is None else int(batch_size)
        self.seed = config.RANDOM_SEED if seed is None else int(seed)
        lr, reg = self.lr, self.reg

        users, self.user_ids = pd.factorize(train_ratings["user_id"], sort=True)
        items, self.item_ids = pd.factorize(train_ratings["movie_id"], sort=True)
        values = train_ratings["rating"].to_numpy(dtype=float)
        self.user_index = pd.Series(np.arange(len(self.user_ids)), index=self.user_ids)
        self.item_index = pd.Series(np.arange(len(self.item_ids)), index=self.item_ids)
        self.global_mean = float(values.mean())

        # 随机初始化，种子固定后每次训练的结果相同
        rng = np.random.default_rng(self.seed)
        self.user_factors = rng.normal(0, 0.1, (len(self.user_ids), self.k))
        self.item_factors = rng.normal(0, 0.1, (len(self.item_ids), self.k))
        self.user_bias = np.zeros(len(self.user_ids))
        self.item_bias = np.zeros(len(self.item_ids))

        self.train_history = []
        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(len(values))  # 每轮都打乱评分的顺序
            for start in range(0, len(order), self.batch_size):
                chosen = order[start:start + self.batch_size]
                u, i = users[chosen], items[chosen]
                user_vectors, item_vectors = self.user_factors[u], self.item_factors[i]
                error = values[chosen] - (
                    self.global_mean + self.user_bias[u] + self.item_bias[i] + np.einsum("ij,ij->i", user_vectors, item_vectors)
                )
                # np.add.at 让同一批里重复出现的用户或电影把各自的梯度累加起来
                np.add.at(self.user_factors, u, lr * (error[:, None] * item_vectors - reg * user_vectors))
                np.add.at(self.item_factors, i, lr * (error[:, None] * user_vectors - reg * item_vectors))
                np.add.at(self.user_bias, u, lr * (error - reg * self.user_bias[u]))
                np.add.at(self.item_bias, i, lr * (error - reg * self.item_bias[i]))
            if epoch == 1 or epoch % 5 == 0 or epoch == self.epochs:
                self.train_history.append((epoch, self._rmse(users, items, values)))
                if verbose:
                    print(f"第 {epoch:>3} 轮，训练集 RMSE = {self.train_history[-1][1]:.4f}")

        self.rating_counts = np.bincount(items, minlength=len(self.item_ids))
        self.user_rated = {
            int(user): set(self.item_ids[items[users == row]].tolist()) for row, user in enumerate(self.user_ids)
        }
        if movies is not None:
            self.movies = movies[movies["movie_id"].isin(self.item_ids)][RESULT_COLUMNS].reset_index(drop=True)
        self.trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.seconds = time.perf_counter() - started
        return self

    def _rmse(self, users, items, values):
        prediction = self.global_mean + self.user_bias[users] + self.item_bias[items] + np.einsum(
            "ij,ij->i", self.user_factors[users], self.item_factors[items]
        )
        return float(np.sqrt(np.mean((values - prediction) ** 2)))

    # ---------- 预测 ----------
    def _scores(self, user_position):
        """一位用户对所有电影（含非候选电影）的预测评分。"""
        return (
            self.global_mean + self.user_bias[user_position] + self.item_bias
            + self.item_factors @ self.user_factors[user_position]
        )

    def _rank(self, scores, n, min_ratings, exclude):
        """按预测评分从高到低取前 n 部候选电影。exclude 里的电影不参与。"""
        min_ratings = config.MIN_RATINGS if min_ratings is None else min_ratings
        allowed = self.rating_counts >= min_ratings  # 只有评分人数不少于门槛的候选电影进入推荐结果
        excluded = np.isin(self.item_ids, list(exclude)) if len(exclude) else np.zeros(len(scores), dtype=bool)
        candidates = np.flatnonzero(allowed & ~excluded)
        if not len(candidates):
            return self._empty_table()
        order = candidates[np.lexsort((self.item_ids[candidates], -self.rating_counts[candidates].astype(float), -scores[candidates]))]
        chosen = order[: int(n)]
        table = pd.DataFrame({"movie_id": self.item_ids[chosen], "prediction": scores[chosen]})
        return table.merge(self.movies, how="left", on="movie_id")

    @staticmethod
    def _empty_table():
        return pd.DataFrame(columns=RESULT_COLUMNS + ["prediction"])

    def predict_pairs(self, pairs):
        """批量预测评分。pairs 的列是 user_id、movie_id；返回原表加一列 prediction（0.5~5.0）。

        用户或电影不在训练数据中时，这一侧的偏置和隐向量取 0。
        """
        result = pairs.reset_index(drop=True).copy()
        prediction = np.full(len(result), self.global_mean)
        user_positions = result["user_id"].map(self.user_index)
        item_positions = result["movie_id"].map(self.item_index)
        both_known = (user_positions.notna() & item_positions.notna()).to_numpy()
        if both_known.any():
            u = user_positions[both_known].to_numpy(dtype=int)
            i = item_positions[both_known].to_numpy(dtype=int)
            prediction[both_known] += (
                self.user_bias[u] + self.item_bias[i] + np.einsum("ij,ij->i", self.user_factors[u], self.item_factors[i])
            )
        user_only = (user_positions.notna() & item_positions.isna()).to_numpy()
        if user_only.any():
            prediction[user_only] += self.user_bias[user_positions[user_only].to_numpy(dtype=int)]
        item_only = (user_positions.isna() & item_positions.notna()).to_numpy()
        if item_only.any():
            prediction[item_only] += self.item_bias[item_positions[item_only].to_numpy(dtype=int)]
        result["prediction"] = np.clip(prediction, 0.5, 5.0)
        return result

    def predict(self, user_id, movie_id):
        """预测某位用户给某部电影打的分。"""
        pairs = pd.DataFrame({"user_id": [user_id], "movie_id": [movie_id]})
        return float(self.predict_pairs(pairs)["prediction"].iloc[0])

    # ---------- 推荐 ----------
    def is_cold(self, user_id):
        """用户不在训练数据中。"""
        return user_id not in self.user_index

    def recommend(self, user_id, n=config.TOP_N, min_ratings=None, exclude=None):
        """给用户推荐 n 部没评过分的候选电影，按预测评分从高到低。

        min_ratings 是候选电影的评分人数门槛。用户不在训练数据中时返回空表。
        """
        position = self.user_index.get(user_id)
        if position is None:
            return self._empty_table()
        exclude = self.user_rated.get(user_id, set()) if exclude is None else set(exclude)
        return self._rank(self._scores(int(position)), n, min_ratings, exclude)

    def recommend_from_ratings(self, ratings_df, n=config.TOP_N, min_ratings=None):
        """给一位不在训练数据里的用户推荐，例如界面上"我来评分"输入的评分。

        电影一侧的参数保持不变，用交替最小二乘法由这位用户的评分求出他的偏置和隐向量。
        ratings_df 的列是 movie_id、rating。其中没有训练过的电影时返回空表。
        """
        known = ratings_df[ratings_df["movie_id"].isin(self.item_ids)]
        if not len(known):
            return self._empty_table()
        items = known["movie_id"].map(self.item_index).to_numpy(dtype=int)
        values = known["rating"].to_numpy(dtype=float)
        item_vectors = self.item_factors[items]
        bias, vector = 0.0, np.zeros(self.k)
        for _ in range(10):  # 交替求偏置和隐向量，各带正则项
            residual = values - self.global_mean - self.item_bias[items] - item_vectors @ vector
            bias = residual.sum() / (len(residual) * (1 + self.reg))
            residual = values - self.global_mean - bias - self.item_bias[items]
            vector = np.linalg.solve(item_vectors.T @ item_vectors + self.reg * len(residual) * np.eye(self.k), item_vectors.T @ residual)
        scores = self.global_mean + bias + self.item_bias + self.item_factors @ vector
        return self._rank(scores, n, min_ratings, set(known["movie_id"]))

    def describe(self):
        """模型的概况，界面上显示用。"""
        return {
            "训练用的电影数": len(self.item_ids),
            "训练用的用户数": len(self.user_ids),
            "隐向量维数": self.k,
            "学习率": self.lr,
            "正则系数": self.reg,
            "迭代轮数": self.epochs,
            "训练集 RMSE": self.train_history[-1][1] if self.train_history else None,
            "训练耗时（秒）": round(self.seconds, 2) if self.seconds else None,
            "训练时间": self.trained_at,
        }

    # ---------- 保存与加载 ----------
    def save(self, path=None):
        """把模型保存到文件，返回文件路径。"""
        path = Path(path) if path else model_path(self.k, self.epochs)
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
