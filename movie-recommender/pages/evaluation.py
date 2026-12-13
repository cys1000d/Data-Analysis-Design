"""模型评估（成员 B）：评分预测对比、Top-N 对比、分类结果、聚类结果四个页签。

每个页签都是点击按钮才重新计算。打开页面时，如果参数与 scripts/run_evaluation.py 保存的结果一致，
就直接显示保存的结果，所以页面打开得很快。
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import config
from src.data import access
from src.models import (
    run_classification,
    run_clustering,
    run_rating_prediction_evaluation,
    run_top_n_evaluation,
)
from src.models import store
from src.ui import common
from src.viz import plotly_charts as charts

common.enter_through_app()
st.set_page_config(page_title="模型评估", page_icon="📈", layout="wide")
common.guard_database()
st.title("模型评估")
st.caption(
    "比较协同过滤和矩阵分解的评分预测误差与 Top-N 推荐效果，查看高分电影识别和用户聚类的结果。"
    "所有涉及随机性的地方随机种子都是 42，连续运行两次的结果相同（运行时间除外）。"
    "修改参数后点击按钮才重新计算。"
)

MIN_RATINGS_CHOICES = [5, 10, 20, 50]
METRIC_NAMES = {"rmse": "RMSE", "mae": "MAE", "precision": "精确率", "recall": "召回率", "coverage": "覆盖率"}


def export_result(sheets, filename, key):
    """把几个结果表写进同一个 Excel 文件并提供下载。文件同时保存在 data/output/exports/。"""
    path = access.export_excel_sheets({name: common.display_table(table) for name, table in sheets.items()}, filename)
    st.download_button("导出 Excel", data=path.read_bytes(), file_name=path.name, mime=common.XLSX_MIME, key=key)


def compare_chart(table, columns, title, y_title):
    """把宽格式的结果表转成长格式，画出按方法分组的柱状图。"""
    long = table.melt(id_vars="method", value_vars=columns, var_name="指标", value_name="数值")
    long["指标"] = long["指标"].map(METRIC_NAMES)
    long["数值"] = long["数值"].round(4)
    return charts.bar_chart(long, "method", "数值", title, "方法", y_title, color="指标", value_format=".4f", y_tick_format=".3f")


def get_result(key, params, compute, button_label, spinner_text):
    """返回要显示的结果，没有可显示的结果时返回 None。

    点击按钮时重新计算并保存；否则用本次会话里算过的结果；
    再否则读取 scripts/run_evaluation.py 保存的、参数与当前一致的结果。
    返回 {"params", "payload", "seconds", "source"}。
    """
    if st.button(button_label, type="primary", key=f"{key}_button"):
        with st.spinner(spinner_text):
            started = time.perf_counter()
            payload = compute()
            seconds = time.perf_counter() - started
        st.session_state[key] = {"params": params, "payload": payload, "seconds": seconds, "source": "本次计算"}
        store.save(key, params, payload)
    elif key in st.session_state:
        pass
    else:
        payload = store.load(key, params)
        if payload is not None:
            st.session_state[key] = {"params": params, "payload": payload, "seconds": None, "source": "保存的结果"}
    result = st.session_state.get(key)
    if result is not None and result["params"] != params:
        st.caption("下面显示的是上一次计算的结果。参数已经修改，点击按钮后按新参数重新计算。")
    return result


tab1, tab2, tab3, tab4 = st.tabs(["评分预测对比", "Top-N 对比", "分类结果", "聚类结果"])

# ---------- 评分预测对比 ----------
with tab1:
    st.markdown("**评分预测对比**：评分记录随机划分为训练集 80%、测试集 20%，比较四种方法的 RMSE 和 MAE。")
    column1, column2, column3, column4 = st.columns(4)
    min_ratings = column1.selectbox("候选电影门槛", MIN_RATINGS_CHOICES, index=MIN_RATINGS_CHOICES.index(config.MIN_RATINGS), key="ev_min_ratings")
    cf_k = column2.slider("相似电影数 k", 5, 50, config.CF_K, key="ev_cf_k")
    factors = column3.slider("隐向量维数", 5, 50, config.MF_FACTORS, 5, key="ev_factors")
    epochs = column4.slider("迭代轮数", 10, 100, config.MF_EPOCHS, 10, key="ev_epochs")
    centered = st.toggle(
        "协同过滤：相似度先去掉用户平均分", value=config.CF_CENTERED, key="ev_centered",
        help="不打开时按需求和开发文档 5.2.2 节的公式计算相似度。",
    )
    model_params = dict(min_ratings=min_ratings, cf_k=cf_k, centered=centered, factors=factors, epochs=epochs)
    params = {**model_params, "lr": config.MF_LR, "reg": config.MF_REG}
    result = get_result(
        store.RATING_PREDICTION, params,
        lambda: run_rating_prediction_evaluation(
            min_ratings=min_ratings, cf_k=cf_k, factors=factors, lr=config.MF_LR, reg=config.MF_REG,
            epochs=epochs, centered=centered,
        ).to_dict("records"),
        "重新训练并评估", "正在训练模型并评估，矩阵分解需要几秒钟……",
    )
    if result is None:
        st.info("设置好参数后点击「重新训练并评估」。")
    else:
        table = pd.DataFrame(result["payload"])
        st.success(
            (f"结果来自 run_evaluation.py 保存的数据。" if result["seconds"] is None else f"评估完成，共耗时 {result['seconds']:.1f} 秒。")
            + "表中「耗时」是各种方法训练和预测用的时间。"
        )
        left, right = st.columns([3, 2])
        with left:
            st.plotly_chart(compare_chart(table, ["rmse", "mae"], "四种方法的 RMSE 和 MAE 对比", "误差"), width="stretch")
        with right:
            st.dataframe(common.display_table(table), hide_index=True, width="stretch")
        value = table.set_index("method")
        if value.loc["协同过滤", "rmse"] < value.loc["全局平均分", "rmse"] and value.loc["矩阵分解", "rmse"] < value.loc["全局平均分", "rmse"]:
            st.success("协同过滤和矩阵分解的 RMSE 都低于始终预测全局平均分的 RMSE，满足验收标准 F7.1。")
        else:
            st.warning("有方法的 RMSE 不低于始终预测全局平均分的 RMSE，不满足验收标准 F7.1。可以调整参数后再评估。")
        st.caption(
            "RMSE 和 MAE 越小越好。全局平均分和用户平均分是不用模型的对照方法。"
            "协同过滤对不在候选电影中的评分，以及矩阵分解对训练时没见过的用户或电影，都退回用全局平均分预测。"
        )
        export_result({"评分预测评估": table}, "评分预测评估.xlsx", "export_rating_eval")

# ---------- Top-N 对比 ----------
with tab2:
    top_n = st.slider("推荐数量 N", 5, 30, config.TOP_N, key="ev_top_n")
    st.markdown(
        f"**Top-N 推荐对比**：每位用户按时间留出最后 {config.TOPN_HOLDOUT} 条评分作为测试集，"
        f"测试集中评分不低于 {config.LIKED_RATING:.1f} 的电影记为用户喜欢。比较三种方法的 Precision@N、Recall@N、Coverage@N，"
        f"精确率和召回率只统计测试集中至少有一部喜欢电影的用户。候选电影门槛和模型参数与「评分预测对比」页签相同。"
    )
    params = {"n": top_n, **model_params, "lr": config.MF_LR, "reg": config.MF_REG}
    result = get_result(
        store.TOP_N, params,
        lambda: run_top_n_evaluation(
            n=top_n, min_ratings=min_ratings, cf_k=cf_k, factors=factors, lr=config.MF_LR, reg=config.MF_REG,
            epochs=epochs, centered=centered,
        ).to_dict("records"),
        "评估 Top-N 推荐", "正在训练模型并给每一位用户生成推荐……",
    )
    if result is None:
        st.info("设置好推荐数量后点击「评估 Top-N 推荐」。")
    else:
        table = pd.DataFrame(result["payload"])
        used_n = result["params"]["n"]
        st.success(
            f"结果来自 run_evaluation.py 保存的数据。" if result["seconds"] is None
            else f"评估完成，共耗时 {result['seconds']:.1f} 秒。"
        )
        left, right = st.columns([3, 2])
        with left:
            st.plotly_chart(compare_chart(table, ["precision", "recall", "coverage"], f"三种方法的 Top-{used_n} 指标对比", "比例"), width="stretch")
        with right:
            st.dataframe(common.display_table(table), hide_index=True, width="stretch")
        st.caption(
            "Precision@N 是推荐结果中用户喜欢的电影数占 N 的比例；Recall@N 是推荐结果中喜欢的电影数占测试集中喜欢的电影数的比例；"
            "Coverage@N 是所有用户的推荐结果里出现过的不同电影数占候选电影总数的比例。"
            "精确率和召回率越高越好；覆盖率越高，说明推荐结果越不那么千篇一律。"
        )
        export_result({"Top-N 评估": table}, "TopN推荐评估.xlsx", "export_topn_eval")

# ---------- 分类结果：高分电影识别 ----------
with tab3:
    st.markdown("**高分电影识别**：平均评分不低于阈值的电影记为高分电影，用类型、上映年份、评分人数的常用对数来预测。")
    column1, column2 = st.columns(2)
    threshold = column1.slider("高分阈值（平均评分）", 3.0, 4.5, config.HIGH_RATING_THRESHOLD, 0.1, format="%.1f 分")
    min_votes = column2.slider("最少评分人数", 10, 100, config.CLASS_MIN_VOTES, 10)
    result = get_result(
        store.CLASSIFICATION, {"threshold": threshold, "min_votes": min_votes},
        lambda: run_classification(threshold=threshold, min_votes=min_votes),
        "开始评估", "正在训练三种分类模型……",
    )
    if result is None:
        st.info("设置好参数后点击「开始评估」。")
    else:
        outcome = result["payload"]
        info = outcome["info"]
        st.success(
            (f"结果来自 run_evaluation.py 保存的数据。" if result["seconds"] is None else f"评估完成，共耗时 {result['seconds']:.1f} 秒。")
            + f"样本是评分人数不少于 {info['min_votes']} 的 {info['n_samples']:,} 部电影，其中平均评分不低于 {info['threshold']:.1f} 的高分电影有 "
            f"{info['n_positive']} 部，占 {info['positive_rate']:.1%}。按标签分层抽样划分为训练集 {info['n_train']:,} 部、测试集 {info['n_test']:,} 部。"
        )
        st.dataframe(common.display_table(outcome["metrics"]), hide_index=True, width="stretch")
        columns = st.columns(3)
        for column, (name, matrix) in zip(columns, outcome["confusion"].items()):
            column.plotly_chart(charts.confusion_matrix(matrix, f"{name}的混淆矩阵"), width="stretch")
        st.plotly_chart(
            charts.roc_curves(outcome["roc"], outcome["metrics"].set_index("model")["roc_auc"].to_dict()), width="stretch"
        )
        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                charts.bar_chart(outcome["importance"].head(15), "feature", "importance", "随机森林的特征重要性（前 15 项）",
                                 "重要性", "特征", horizontal=True, value_format=".3f"),
                width="stretch",
            )
        with right:
            coefficients = outcome["coefficients"]
            strongest = pd.concat([coefficients.head(8), coefficients.tail(8)]).sort_values("coefficient")
            st.plotly_chart(
                charts.bar_chart(strongest, "feature", "coefficient", "逻辑回归的系数（绝对值最大的 16 项）",
                                 "系数（标准化之后）", "特征", horizontal=True, value_format=".2f"),
                width="stretch",
            )
        metrics = outcome["metrics"].set_index("model")
        best = metrics["f1"].idxmax()
        st.caption(
            f"高分电影只占 {info['positive_rate']:.1%}，把所有电影都判为非高分也能得到 {1 - info['positive_rate']:.1%} 的准确率，"
            f"所以准确率不能单独作为评判依据，要同时看召回率、F1 和 ROC 曲线下面积。三个模型里 F1 最高的是{best}（{metrics.loc[best, 'f1']:.3f}）。"
            f"随机森林的特征重要性中，上映年份和评分人数的作用最大，说明一部电影是否高分与它的新旧和热度关系很大。"
        )
        export_result(
            {"各模型指标": outcome["metrics"], "特征重要性": outcome["importance"], "逻辑回归的系数": outcome["coefficients"]},
            "高分电影识别结果.xlsx", "export_classification",
        )

# ---------- 聚类结果：用户分群 ----------
with tab4:
    st.markdown("**用户聚类**：用各类型的评分占比、平均评分、评分标准差、评分数的常用对数描述每位用户，标准化后用 K-Means 聚类。")
    column1, column2 = st.columns(2)
    k_min = column1.slider("簇数范围的最小值", 2, 10, config.CLUSTER_K_MIN, key="cluster_k_min")
    k_max = column2.slider("簇数范围的最大值", 2, 10, config.CLUSTER_K_MAX, key="cluster_k_max")
    if k_min > k_max:
        st.error("簇数范围的最小值不能大于最大值。请调整后再计算。")
        st.stop()
    result = get_result(
        store.CLUSTERING, {"k_min": k_min, "k_max": k_max}, lambda: run_clustering(k_min, k_max),
        "开始计算", "正在进行 K-Means 聚类……",
    )
    if result is None:
        st.info("设置好簇数范围后点击「开始计算」。")
    else:
        outcome = result["payload"]
        metrics, best_k = outcome["metrics"], outcome["best_k"]
        st.success(
            (f"结果来自 run_evaluation.py 保存的数据。" if result["seconds"] is None else f"计算完成，共耗时 {result['seconds']:.1f} 秒。")
            + f"K 取 {result['params']['k_min']}~{result['params']['k_max']}，轮廓系数最大的是 K = {best_k}"
            f"（{metrics.loc[metrics['k'] == best_k, 'silhouette'].iloc[0]:.3f}），选定 K = {best_k}。"
            f"{outcome['info']['n_users']} 位用户都有簇标签。"
        )
        left, right = st.columns(2)
        with left:
            figure = charts.line_chart(metrics, "k", "inertia", "簇内误差平方和随 K 的变化", "簇数 K", "簇内误差平方和")
            figure.add_vline(x=best_k, line_dash="dash", line_color="#E45756")
            st.plotly_chart(figure, width="stretch")
        with right:
            figure = charts.line_chart(metrics, "k", "silhouette", "轮廓系数随 K 的变化", "簇数 K", "轮廓系数", y_tick_format=".3f")
            figure.add_vline(x=best_k, line_dash="dash", line_color="#E45756")
            st.plotly_chart(figure, width="stretch")
        st.plotly_chart(
            charts.scatter_chart(outcome["pca"], "pc1", "pc2", "用户降到两维后的分布（每个点是一位用户，颜色表示所在的簇）",
                                 "第一主成分", "第二主成分", hover_name="user_id", color="cluster_name"),
            width="stretch",
        )
        st.plotly_chart(
            charts.heatmap(outcome["genre_share"], "各簇的类型偏好（簇内用户给各类型电影的评分数占他们全部评分数的比例的平均值）",
                           "类型", "簇", value_format=".3f", colorbar="平均占比"),
            width="stretch",
        )
        st.markdown("**用户画像**")
        st.dataframe(common.display_table(outcome["profile"]), hide_index=True, width="stretch")
        st.caption(
            f"两个主成分一共解释了 {sum(outcome['explained']):.1%} 的方差，散点图只反映用户之间的大致关系。"
        )
        export_result(
            {"各 K 的指标": metrics, "用户画像": outcome["profile"], "用户的簇标签": outcome["labels"],
             "各簇类型偏好": outcome["genre_share"].reset_index()},
            "用户聚类结果.xlsx", "export_clustering",
        )
