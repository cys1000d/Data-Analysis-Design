"""基于类型的内容推荐（选做 S1）。"""
import pandas as pd

from src.models import ContentBasedRecommender


def test_content_similarity_excludes_source_and_is_sorted():
    movies = pd.DataFrame({
        "movie_id": [1, 2, 3, 4],
        "title": ["A", "B", "C", "D"],
        "year": [2000, 2001, 2002, 2003],
        "genres": ["Comedy|Drama", "Comedy", "Drama", "Horror"],
    })
    ratings = pd.DataFrame({"user_id": [1, 2, 3, 4], "movie_id": [1, 2, 3, 4], "rating": [5, 4, 3, 5]})
    result = ContentBasedRecommender().fit(movies, ratings).similar(1, 3)
    assert result["movie_id"].tolist() == [2, 3]
    assert 1 not in set(result["movie_id"])
    assert result["similarity"].is_monotonic_decreasing


def test_content_profile_recommendation_excludes_rated_movies_and_respects_threshold():
    movies = pd.DataFrame({
        "movie_id": [1, 2, 3, 4],
        "title": ["A", "B", "C", "D"],
        "year": [2000, 2001, 2002, 2003],
        "genres": ["Comedy", "Comedy", "Drama", "Horror"],
    })
    ratings = pd.DataFrame({"user_id": [1, 2, 3, 4, 5], "movie_id": [1, 2, 2, 3, 4], "rating": [5, 5, 4, 5, 5]})
    model = ContentBasedRecommender().fit(movies, ratings)
    result = model.recommend_from_ratings(pd.DataFrame({"movie_id": [1], "rating": [5.0]}), 5, min_ratings=2)
    assert result["movie_id"].tolist() == [2]
    assert 1 not in set(result["movie_id"])
