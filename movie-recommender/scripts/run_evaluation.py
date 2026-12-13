"""运行全部评估并保存结果（成员 B）。

用法（在项目目录 movie-recommender/ 下运行）：
    python scripts/run_evaluation.py

依次运行评分预测评估、Top-N 评估、高分电影识别、用户聚类。结果保存为：
- data/output/evaluation/*.xlsx   各项评估的结果表，可以在说明书里引用
- data/output/evaluation/*.pkl    界面"模型评估"页面启动时直接读取的结果
固定随机种子 42，连续运行两次，各项指标完全相同（运行时间除外）。
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import access  # noqa: E402
from src.models import (  # noqa: E402
    run_classification,
    run_clustering,
    run_rating_prediction_evaluation,
    run_top_n_evaluation,
)
from src.models import store  # noqa: E402


def rating_params():
    """评分预测评估的默认参数，与界面上的默认值一致。"""
    return {
        "min_ratings": config.MIN_RATINGS, "cf_k": config.CF_K, "centered": config.CF_CENTERED,
        "factors": config.MF_FACTORS, "epochs": config.MF_EPOCHS, "lr": config.MF_LR, "reg": config.MF_REG,
    }


def top_n_params():
    """Top-N 评估的默认参数。"""
    return {"n": config.TOP_N, **rating_params()}


def classification_params():
    """高分电影识别的默认参数。"""
    return {"threshold": config.HIGH_RATING_THRESHOLD, "min_votes": config.CLASS_MIN_VOTES}


def clustering_params():
    """用户聚类的默认参数。"""
    return {"k_min": config.CLUSTER_K_MIN, "k_max": config.CLUSTER_K_MAX}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not access.exists():
        print("还没有数据库 data/movie.db，或者库里没有数据。请先运行 python scripts/build_database.py。")
        sys.exit(1)
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    started_all = time.perf_counter()

    print("==== 1. 评分预测评估 ====")
    params = rating_params()
    rating = run_rating_prediction_evaluation(
        min_ratings=params["min_ratings"], cf_k=params["cf_k"], factors=params["factors"], lr=params["lr"],
        reg=params["reg"], epochs=params["epochs"], centered=params["centered"],
    )
    store.save(store.RATING_PREDICTION, params, rating.to_dict("records"))
    print(rating.to_string(index=False))
    value = rating.set_index("method")
    passed = (
        value.loc["协同过滤", "rmse"] < value.loc["全局平均分", "rmse"]
        and value.loc["矩阵分解", "rmse"] < value.loc["全局平均分", "rmse"]
    )
    print(f"协同过滤和矩阵分解的 RMSE 都低于全局平均分：{'是' if passed else '否'}（验收标准 F7.1）")

    print("\n==== 2. Top-N 推荐评估 ====")
    params = top_n_params()
    top_n = run_top_n_evaluation(
        n=params["n"], min_ratings=params["min_ratings"], cf_k=params["cf_k"], factors=params["factors"],
        lr=params["lr"], reg=params["reg"], epochs=params["epochs"], centered=params["centered"],
    )
    store.save(store.TOP_N, params, top_n.to_dict("records"))
    print(top_n.to_string(index=False))

    print("\n==== 3. 高分电影识别 ====")
    params = classification_params()
    classification = run_classification(**params)
    store.save(store.CLASSIFICATION, params, classification)
    info = classification["info"]
    print(f"样本 {info['n_samples']:,} 部，高分电影 {info['n_positive']} 部，占 {info['positive_rate']:.1%}")
    print(classification["metrics"].drop(columns=["seconds"]).to_string(index=False))

    print("\n==== 4. 用户聚类 ====")
    params = clustering_params()
    clustering = run_clustering(**params)
    store.save(store.CLUSTERING, params, clustering)
    print(f"簇数 K 取 {params['k_min']}~{params['k_max']}，轮廓系数最大的是 K = {clustering['best_k']}")
    print(clustering["metrics"].to_string(index=False))
    print(clustering["profile"].to_string(index=False))

    # 结果表另存为 Excel，写说明书时引用。按文档 10.4 节放在 data/output/evaluation/ 下
    access.export_excel(rating, "评分预测评估.xlsx", directory=config.EVALUATION_DIR)
    access.export_excel(top_n, "TopN推荐评估.xlsx", directory=config.EVALUATION_DIR)
    access.export_excel_sheets(
        {"各模型指标": classification["metrics"], "特征重要性": classification["importance"],
         "逻辑回归的系数": classification["coefficients"]},
        "高分电影识别结果.xlsx", directory=config.EVALUATION_DIR,
    )
    access.export_excel_sheets(
        {"各 K 的指标": clustering["metrics"], "用户画像": clustering["profile"],
         "用户的簇标签": clustering["labels"], "各簇类型偏好": clustering["genre_share"].reset_index()},
        "用户聚类结果.xlsx", directory=config.EVALUATION_DIR,
    )

    print(f"\n全部评估完成，用时 {time.perf_counter() - started_all:.1f} 秒。结果表保存在 {config.EVALUATION_DIR}")


if __name__ == "__main__":
    main()
