"""基于电影类型的内容推荐（选做 S1）。"""
import numpy as np
import pandas as pd

from src import config

RESULT_COLUMNS = ["movie_id", "title", "year", "genres"]


class ContentBasedRecommender:
    """用类型向量的余弦相似度做相似电影和冷启动推荐。"""

    def __init__(self):
        self.movies = pd.DataFrame(columns=RESULT_COLUMNS)
        self.movie_ids = np.array([], dtype=int)
        self.item_index = pd.Series(dtype="int64")
        self.genre_names = []
        self.features = np.empty((0, 0), dtype=float)
        self.rating_counts = pd.Series(dtype=float)

    def fit(self, movies, ratings=None):
        self.movies = movies[RESULT_COLUMNS].drop_duplicates("movie_id").sort_values("movie_id").reset_index(drop=True)
        self.movie_ids = self.movies["movie_id"].to_numpy(dtype=int)
        self.item_index = pd.Series(np.arange(len(self.movie_ids)), index=self.movie_ids)
        self.genre_names = sorted({g for text in self.movies["genres"].fillna("") for g in str(text).split("|") if g and g != config.NO_GENRE})
        self.features = np.zeros((len(self.movies), len(self.genre_names)), dtype=float)
        genre_index = {name: i for i, name in enumerate(self.genre_names)}
        for row, text in enumerate(self.movies["genres"].fillna("")):
            for genre in str(text).split("|"):
                if genre in genre_index:
                    self.features[row, genre_index[genre]] = 1.0
        self.rating_counts = (ratings.groupby("movie_id").size().reindex(self.movie_ids, fill_value=0).astype(float)
                              if ratings is not None else pd.Series(0.0, index=self.movie_ids))
        return self

    @staticmethod
    def _empty(score_column):
        return pd.DataFrame(columns=RESULT_COLUMNS + [score_column])

    def similar(self, movie_id, n=config.TOP_N, min_ratings=0):
        position = self.item_index.get(movie_id)
        if position is None:
            return self._empty("similarity")
        vector = self.features[int(position)]
        norms = np.linalg.norm(self.features, axis=1)
        denominator = norms * np.linalg.norm(vector)
        scores = np.divide(self.features @ vector, denominator, out=np.zeros(len(self.movies)), where=denominator > 0)
        allowed = (self.rating_counts.to_numpy() >= min_ratings)
        allowed[int(position)] = False
        order = np.lexsort((self.movie_ids, -self.rating_counts.to_numpy(), -scores))
        chosen = [p for p in order if allowed[p] and scores[p] > 0][: int(n)]
        result = self.movies.iloc[chosen].copy().reset_index(drop=True)
        result.insert(1, "similarity", scores[chosen])
        return result

    def recommend_from_ratings(self, ratings_df, n=config.TOP_N, min_ratings=config.MIN_RATINGS):
        known = ratings_df[ratings_df["movie_id"].isin(self.item_index.index)]
        if known.empty:
            return self._empty("score")
        positions = known["movie_id"].map(self.item_index).to_numpy(dtype=int)
        profile = known["rating"].to_numpy(dtype=float) @ self.features[positions]
        norms = np.linalg.norm(self.features, axis=1)
        denominator = norms * np.linalg.norm(profile)
        scores = np.divide(self.features @ profile, denominator, out=np.zeros(len(self.movies)), where=denominator > 0)
        rated = set(known["movie_id"].astype(int))
        allowed = (self.rating_counts.to_numpy() >= min_ratings) & ~self.movies["movie_id"].isin(rated).to_numpy()
        order = np.lexsort((self.movie_ids, -self.rating_counts.to_numpy(), -scores))
        chosen = [p for p in order if allowed[p] and scores[p] > 0][: int(n)]
        result = self.movies.iloc[chosen].copy().reset_index(drop=True)
        result.insert(1, "score", scores[chosen])
        return result
