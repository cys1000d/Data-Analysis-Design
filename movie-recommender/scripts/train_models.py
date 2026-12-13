"""训练推荐模型并保存（成员 B）。

用法（在项目目录 movie-recommender/ 下运行）：
    python scripts/train_models.py

训练好的模型保存到 data/output/models/，界面启动时直接加载，不必每次重新训练。
不带参数时用 src/config.py 里的默认参数训练，与界面默认显示的模型一致。
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import access  # noqa: E402
from src.models import ItemCFRecommender, MatrixFactorization, PopularityRecommender  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="训练协同过滤和矩阵分解模型并保存")
    parser.add_argument("--min-ratings", type=int, default=config.MIN_RATINGS, help="候选电影的评分人数门槛")
    parser.add_argument("--cf-k", type=int, default=config.CF_K, help="预测评分时用到的相似电影数")
    parser.add_argument("--centered", action="store_true", help="协同过滤的相似度先去掉用户平均分")
    parser.add_argument("--factors", type=int, default=config.MF_FACTORS, help="隐向量维数")
    parser.add_argument("--epochs", type=int, default=config.MF_EPOCHS, help="矩阵分解的迭代轮数")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if not access.exists():
        print("还没有数据库 data/movie.db。请先运行 python scripts/build_database.py。")
        sys.exit(1)
    ratings, movies = access.get_ratings(), access.get_movies()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("正在训练基于物品的协同过滤模型……")
    started = time.perf_counter()
    item_cf = ItemCFRecommender().fit(ratings, args.min_ratings, args.cf_k, movies=movies, centered=args.centered)
    cf_seconds = time.perf_counter() - started
    item_cf_path = item_cf.save()

    print("正在训练矩阵分解模型……")
    factorization = MatrixFactorization().fit(ratings, k=args.factors, epochs=args.epochs, movies=movies)
    mf_path = factorization.save()

    popularity = PopularityRecommender().fit(ratings, movies)
    print(f"\n协同过滤：候选电影 {len(item_cf.movie_ids):,} 部，训练用时 {cf_seconds:.2f} 秒，保存到 {item_cf_path.name}")
    for epoch, rmse in factorization.train_history:
        print(f"矩阵分解：第 {epoch:>3} 轮，训练集 RMSE = {rmse:.4f}")
    print(f"矩阵分解：训练用时 {factorization.seconds:.2f} 秒，保存到 {mf_path.name}")
    print(f"加权评分榜的前 5 部：")
    print(popularity.top_n(5).to_string(index=False))
    print("\n完成。运行 streamlit run app.py 启动界面，界面会自动加载这些模型。")


if __name__ == "__main__":
    main()
