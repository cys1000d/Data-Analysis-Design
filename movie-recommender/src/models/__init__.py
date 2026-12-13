"""推荐、分类、聚类和评估（成员 B）。类和函数清单见需求和开发文档 7.4 节。

算法层不直接读取原始文件，数据通过 src/data/access.py 的函数取得。
所有涉及随机性的地方固定随机种子。
"""
from src.models.popularity import PopularityRecommender
from src.models.item_cf import ItemCFRecommender
from src.models.mf import MatrixFactorization
from src.models.content import ContentBasedRecommender
from src.models.classification import run_classification
from src.models.clustering import run_clustering
from src.models.evaluation import run_rating_prediction_evaluation, run_top_n_evaluation

__all__ = [
    "PopularityRecommender", "ItemCFRecommender", "MatrixFactorization", "ContentBasedRecommender",
    "run_classification", "run_clustering",
    "run_rating_prediction_evaluation", "run_top_n_evaluation",
]
