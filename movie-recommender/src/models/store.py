"""评估结果的保存与读取（成员 B）。

scripts/run_evaluation.py 运行后把评估结果存到 data/output/evaluation/，界面启动时直接读取保存的结果，
不必每次打开页面都重新训练。点击页面上的按钮时才重新计算。
"""
import pickle

from src import config

RATING_PREDICTION = "rating_prediction"
TOP_N = "top_n"
CLASSIFICATION = "classification"
CLUSTERING = "clustering"


def _path(name):
    return config.EVALUATION_DIR / f"{name}.pkl"


def save(name, params, payload):
    """保存一次评估的结果。params 是这次评估用的参数，payload 是结果。"""
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    with open(_path(name), "wb") as handle:
        pickle.dump({"params": params, "payload": payload}, handle)


def load(name, params=None):
    """读取保存的结果。没有保存过，或者文件读不出来时返回 None。

    params 传入时，只有保存时的参数与它完全相同才返回结果，否则返回 None。
    """
    path = _path(name)
    if not path.exists():
        return None
    try:
        with open(path, "rb") as handle:
            saved = pickle.load(handle)
    except Exception:
        return None
    if params is not None and saved["params"] != params:
        return None
    return saved["payload"]
