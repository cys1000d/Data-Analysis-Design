"""推荐算法的测试：加权评分榜、协同过滤、矩阵分解，对应测试用例 T10~T12。"""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.models import ItemCFRecommender, MatrixFactorization, PopularityRecommender


@pytest.fixture(scope="module")
def popularity(ratings, movies):
    return PopularityRecommender().fit(ratings, movies)


@pytest.fixture(scope="module")
def item_cf(ratings, movies):
    return ItemCFRecommender().fit(ratings, movies=movies)


@pytest.fixture(scope="module")
def factorization(ratings, movies):
    return MatrixFactorization().fit(ratings, epochs=10, movies=movies)


def movie_id_of(movies, title):
    return int(movies.loc[movies["title"] == title, "movie_id"].iloc[0])


# ---------- 加权评分榜（F5.1）----------
def test_weighted_rank_formula(popularity, ratings):
    m = 50
    ranked = popularity.weighted_rank(m)
    v, r, c = ranked["rating_count"], ranked["mean_rating"], ratings["rating"].mean()
    expected = v / (v + m) * r + m / (v + m) * c
    assert np.allclose(ranked["weighted_rating"], expected)
    assert ranked["weighted_rating"].is_monotonic_decreasing


@pytest.mark.parametrize("threshold", [10, 50, 100])
def test_weighted_rank_excludes_movies_with_few_ratings(popularity, threshold):
    ranked = popularity.weighted_rank(threshold)
    assert (ranked["rating_count"] >= threshold).all()  # 评分人数很少的电影不会排在前面


def test_top_n_returns_requested_count(popularity):
    assert len(popularity.top_n(10)) == 10
    assert len(popularity.top_n(3, 50)) == 3
    assert popularity.top_n(5).equals(popularity.weighted_rank(50).head(5))


# ---------- 相似电影（F5.2，T10）----------
def test_similar_movies_t10(item_cf, movies):
    toy = movie_id_of(movies, "Toy Story (1995)")
    similar = item_cf.similar(toy, 10)
    assert len(similar) == 10
    assert toy not in set(similar["movie_id"])  # 结果不含该电影本身
    assert similar["similarity"].between(0, 1).all()
    assert similar["similarity"].is_monotonic_decreasing
    assert {"title", "year", "genres", "similarity"} <= set(similar.columns)


def test_similarity_is_cosine_of_rating_vectors(item_cf, movies):
    """相似度按文档 5.2.2 节的公式计算，与直接用评分矩阵算出来的结果一致。"""
    toy = item_cf.item_index[movie_id_of(movies, "Toy Story (1995)")]
    matrix = item_cf.ratings_matrix.toarray()
    norms = np.sqrt((matrix ** 2).sum(axis=0))
    sim = matrix.T @ matrix / np.outer(norms, norms)
    np.fill_diagonal(sim, 0.0)
    assert np.allclose(item_cf._similarity_row(toy), sim[toy])


def test_similar_returns_empty_for_movies_outside_candidates(item_cf, ratings):
    rare = ratings["movie_id"].value_counts().index[-1]
    assert item_cf.is_candidate(rare) is False
    assert item_cf.similar(rare, 5).empty


# ---------- 用户 Top-N 推荐（F5.3，T11）----------
@pytest.mark.parametrize("user", [1, 42, 610])
def test_recommend_excludes_rated_movies_and_is_stable(item_cf, factorization, ratings, user):
    rated = set(ratings.loc[ratings["user_id"] == user, "movie_id"])
    for result in (item_cf.recommend(user, 10), factorization.recommend(user, 10)):
        assert len(result) == 10
        assert not rated & set(result["movie_id"])  # 结果中没有用户评过分的电影
    assert item_cf.recommend(user, 10).equals(item_cf.recommend(user, 10))  # 参数相同时重复运行结果一致
    assert factorization.recommend(user, 10).equals(factorization.recommend(user, 10))


def test_item_cf_score_follows_formula(item_cf):
    """打分 score(i) = Σ sim(i, j) * r(u, j)，与逐项计算的结果一致。"""
    matrix = item_cf.ratings_matrix.toarray()
    norms = np.sqrt((matrix ** 2).sum(axis=0))
    sim = matrix.T @ matrix / np.outer(norms, norms)
    np.fill_diagonal(sim, 0.0)
    for user in (1, 300):
        rated = item_cf.user_ratings[user]
        expected = sum(sim[:, item_cf.item_index[movie]] * value for movie, value in rated.items())
        assert np.allclose(item_cf._scores(rated), expected)


def test_recommend_only_contains_candidate_movies(item_cf, factorization, ratings):
    counts = ratings.groupby("movie_id").size()
    for user in (5, 200):
        result = item_cf.recommend(user, 20)
        assert counts[result["movie_id"]].min() >= item_cf.min_ratings
        result = factorization.recommend(user, 20)
        positions = factorization.item_index.reindex(result["movie_id"]).to_numpy()
        assert factorization.rating_counts[positions].min() >= config.MIN_RATINGS


# ---------- 冷启动（F5.5，T12）----------
def test_cold_start_user_gets_no_recommendations(ratings, movies):
    """候选门槛取 50 时，有用户评过分的电影都不在候选电影中，这时应由调用方改用加权评分榜。"""
    strict = ItemCFRecommender().fit(ratings, min_ratings=50, k=20, movies=movies)
    cold_users = [user for user in sorted(ratings["user_id"].unique()) if strict.is_cold(user)]
    assert cold_users
    assert strict.recommend(cold_users[0], 10).empty
    assert strict.recommend(999_999, 10).empty  # 没有任何评分的用户


def test_popularity_is_the_cold_start_fallback(popularity):
    result = popularity.recommend(999_999, 10)  # 没有评分的用户：返回加权评分榜
    assert result.equals(popularity.top_n(10))
    assert "weighted_rating" in result.columns


# ---------- 评分预测（F5.4）----------
def test_item_cf_prediction_is_in_range_and_uses_neighbours(item_cf, ratings):
    pairs = ratings.sample(300, random_state=config.RANDOM_SEED)[["user_id", "movie_id"]]
    prediction = item_cf.predict_pairs(pairs)
    assert list(prediction.columns) == ["user_id", "movie_id", "prediction"]
    assert prediction["prediction"].between(0.5, 5.0).all()
    assert item_cf.predict(1, 99_999_999) == pytest.approx(item_cf.global_mean)  # 不是候选电影：全局平均分
    # 手工核对一条：p(u, i) = Σ sim(i, j) * r(u, j) / Σ sim(i, j)，j 取 i 的 k 个近邻中用户评过分的
    user, movie = 1, int(item_cf.movie_ids[5])
    row = item_cf.sim_k[item_cf.item_index[movie]].toarray().ravel()
    rated = item_cf.user_ratings[user]
    overlaps = [(item_cf.item_index[m], value) for m, value in rated.items() if row[item_cf.item_index[m]] > 0]
    if overlaps:
        expected = sum(row[position] * value for position, value in overlaps) / sum(row[position] for position, _ in overlaps)
        assert item_cf.predict(user, movie) == pytest.approx(expected)


def test_matrix_factorization_prediction_is_in_range(factorization, ratings):
    pairs = ratings.sample(300, random_state=config.RANDOM_SEED)[["user_id", "movie_id"]]
    prediction = factorization.predict_pairs(pairs)
    assert prediction["prediction"].between(0.5, 5.0).all()
    assert factorization.predict(999_999, 99_999_999) == pytest.approx(factorization.global_mean)


def test_matrix_factorization_fits_better_than_global_mean(factorization, ratings):
    """训练集上，矩阵分解的预测比全局平均分更接近真实评分。"""
    pairs = ratings[["user_id", "movie_id"]]
    truth = ratings["rating"].to_numpy()
    error = truth - factorization.predict_pairs(pairs)["prediction"].to_numpy()
    baseline = truth - factorization.global_mean
    assert np.sqrt(np.mean(error ** 2)) < np.sqrt(np.mean(baseline ** 2))


def test_matrix_factorization_training_is_reproducible(ratings):
    first = MatrixFactorization().fit(ratings, epochs=5, seed=42)
    second = MatrixFactorization().fit(ratings, epochs=5, seed=42)
    assert np.allclose(first.user_factors, second.user_factors)
    assert np.allclose(first.item_factors, second.item_factors)
    other = MatrixFactorization().fit(ratings, epochs=5, seed=7)
    assert not np.allclose(first.user_factors, other.user_factors)


# ---------- 给新用户推荐（选做 S2）----------
def test_recommend_from_ratings_for_new_user(item_cf, factorization):
    given = pd.DataFrame({"movie_id": [1, 356], "rating": [5.0, 4.5]})
    for result in (item_cf.recommend_from_ratings(given, 5), factorization.recommend_from_ratings(given, 5)):
        assert len(result) == 5
        assert not {1, 356} & set(result["movie_id"])
    unknown = pd.DataFrame({"movie_id": [99_999_999], "rating": [5.0]})
    assert item_cf.recommend_from_ratings(unknown, 5).empty
    assert factorization.recommend_from_ratings(unknown, 5).empty


# ---------- 模型保存与加载（F5.6）----------
def test_save_and_load(tmp_path, ratings, movies):
    item_cf = ItemCFRecommender().fit(ratings, movies=movies)
    loaded = ItemCFRecommender.load(item_cf.save(tmp_path / "item_cf.pkl"))
    assert loaded.recommend(1, 10).equals(item_cf.recommend(1, 10))
    factorization = MatrixFactorization().fit(ratings, epochs=5, movies=movies)
    loaded = MatrixFactorization.load(factorization.save(tmp_path / "mf.pkl"))
    assert loaded.predict(1, 1) == pytest.approx(factorization.predict(1, 1))
    assert loaded.recommend(1, 10).equals(factorization.recommend(1, 10))
