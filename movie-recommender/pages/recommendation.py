"""智能推荐（成员 B）：给用户推荐、相似电影两个页签，以及选做功能「我来评分」。

模型在界面启动时从 data/output/models/ 加载，没有模型文件时现场训练并保存。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import config
from src.data import access
from src.ui import common

common.enter_through_app()
st.set_page_config(page_title="智能推荐", page_icon="🎯", layout="wide")
common.guard_database()
st.title("智能推荐")
st.caption(
    "用基于物品的协同过滤和矩阵分解预测评分，给用户推荐没评过分的电影，或者找出与某部电影最相似的电影。"
    "参数修改后，点击按钮才会重新计算。"
)

ratings, movies = common.load_ratings(), common.load_movies()
MIN_RATINGS_CHOICES = [5, 10, 20, 50]

# ---------- 模型参数（左侧栏）----------
with st.sidebar:
    st.header("模型参数")
    min_ratings = st.selectbox(
        "候选电影的评分人数门槛", MIN_RATINGS_CHOICES, index=MIN_RATINGS_CHOICES.index(config.MIN_RATINGS),
        help="评分人数达到门槛的电影才会进入推荐结果。门槛越高，候选电影越少、越热门；门槛取 50 时，有 4 位用户评过分的电影都不在候选电影中，可以用来看冷启动的效果。",
    )
    cf_k = st.slider("预测评分用到的相似电影数 k", 5, 50, config.CF_K)
    centered = st.toggle(
        "协同过滤：相似度先去掉用户平均分", value=config.CF_CENTERED,
        help="不打开时按需求和开发文档 5.2.2 节的公式，直接用原始评分算余弦相似度，结果偏向热门电影。"
             "打开后先给每位用户的评分减去他的平均分，更看重用户比自己平均水平更喜欢的电影。",
    )
    if st.button("重新训练模型", width="stretch"):
        with st.spinner("正在重新训练模型，矩阵分解需要几秒钟……"):
            seconds = common.train_models(min_ratings, cf_k, centered)
        common.clear_cache()
        st.session_state["train_seconds"] = seconds
    st.caption(
        f"矩阵分解的参数：隐向量 {config.MF_FACTORS} 维，学习率 {config.MF_LR}，正则系数 {config.MF_REG}，"
        f"迭代 {config.MF_EPOCHS} 轮。随机种子 {config.RANDOM_SEED}，参数相同时重复训练的结果相同。"
    )

item_cf = common.load_item_cf(min_ratings, cf_k, centered)
factorization = common.load_mf(config.MF_FACTORS, config.MF_EPOCHS)
popularity = common.load_popularity()
content = common.load_content()

with st.expander("模型信息"):
    left, right = st.columns(2)
    left.markdown("**基于物品的协同过滤**")
    left.write(item_cf.describe())
    right.markdown("**矩阵分解**")
    right.write(factorization.describe())
if "train_seconds" in st.session_state:
    seconds = st.session_state["train_seconds"]
    st.success(f"重新训练完成：协同过滤 {seconds['协同过滤']:.2f} 秒，矩阵分解 {seconds['矩阵分解']:.2f} 秒，模型已保存。")

tab_user, tab_similar, tab_rate = st.tabs(["给用户推荐", "相似电影", "我来评分（选做）"])

RESULT_DROP = ["movie_id"]  # 结果表里不显示电影编号


def show_recommendations(result, key, filename, extra_score=False):
    """显示推荐结果表：片名、中文片名、年份、类型，以及预测分（或相似度）。"""
    result = access.attach_douban_info(result)
    if extra_score:
        result = result.rename(columns={"score": "推荐得分"})
    common.show_table(result, key, filename, drop=RESULT_DROP)


rating_counts = ratings["movie_id"].value_counts()


def is_cold(movie_ids):
    """需求和开发文档 5.2 节的冷启动规则：用户没有评分，或评分过的电影都不在候选电影中。

    两种算法用同一个判断：候选电影是评分人数达到门槛的电影。
    """
    counts = rating_counts.reindex(list(movie_ids)).fillna(0)
    return not (counts >= min_ratings).any()


def show_cold_start(reason, n, content_result=None):
    """冷启动时显示加权评分榜和豆瓣 Top250 榜单。"""
    st.warning(f"{reason}属于冷启动。按规则改为给出加权评分榜和豆瓣 Top250 榜单。")
    left, right = st.columns(2)
    with left:
        ranked = popularity.top_n(n, config.WEIGHTED_RANK_M).rename(columns={"weighted_rating": "prediction"})
        ranked = access.attach_douban_info(ranked)
        common.show_table(ranked, "cold_rank", None, drop=RESULT_DROP + ["rating_count"],
                          title=f"加权评分榜（门槛 m = {config.WEIGHTED_RANK_M}）")
    with right:
        douban = common.load_douban_movies().head(n)[["rank", "title", "original_title", "year", "genres", "rating", "votes"]]
        common.show_table(douban, "cold_douban", None, title="豆瓣 Top250 榜单")
    if content_result is not None and not content_result.empty:
        st.markdown("**按已评分电影的类型偏好推荐**")
        show_recommendations(content_result, "cold_content", "基于类型的冷启动推荐.xlsx", extra_score=True)


# ---------- 给用户推荐 ----------
with tab_user:
    column1, column2, column3 = st.columns([2, 3, 2])
    user_id = column1.selectbox("用户编号", sorted(ratings["user_id"].unique()), format_func=lambda user: f"用户 {user}")
    algorithm = column2.radio("推荐算法", ["协同过滤", "矩阵分解"], horizontal=True)
    top_n = column3.slider("推荐数量 N", 5, 50, config.TOP_N)
    applied = common.apply_button(
        "recommend_user", {"user_id": user_id, "algorithm": algorithm, "top_n": top_n}, label="生成推荐"
    )
    user_id, algorithm, top_n = applied["user_id"], applied["algorithm"], applied["top_n"]

    mine = (
        ratings[ratings["user_id"] == user_id].nlargest(5, "rating")[["movie_id", "rating"]]
        .merge(movies[["movie_id", "title", "year", "genres"]], on="movie_id")
        .sort_values(["rating", "title"], ascending=[False, True])
    )
    common.show_table(mine, "my_ratings", None, drop=RESULT_DROP, title=f"用户 {user_id} 评分最高的 5 部电影")

    cold = is_cold(ratings.loc[ratings["user_id"] == user_id, "movie_id"])
    if not cold:
        if algorithm == "协同过滤":
            result = item_cf.recommend(user_id, top_n)
            prediction = item_cf.predict_pairs(result[["movie_id"]].assign(user_id=user_id))[["prediction"]]
            result = pd.concat([result, prediction], axis=1)
        else:
            result = factorization.recommend(user_id, top_n, min_ratings=min_ratings)

    if cold:
        user_ratings = ratings.loc[ratings["user_id"] == user_id, ["movie_id", "rating"]]
        content_result = content.recommend_from_ratings(user_ratings, top_n, min_ratings)
        show_cold_start(f"用户 {user_id} 没有评分，或评过分的电影都不在候选电影中（评分人数都少于 {min_ratings}），", top_n, content_result)
    elif result.empty:
        st.info("没有可推荐的电影。可以把候选电影的评分人数门槛调低后再试。")
    else:
        st.markdown(f"**推荐结果**：{algorithm}从用户没评过分的候选电影中选出的前 {len(result)} 部")
        show_recommendations(result, "recommend_user", f"{algorithm}_给用户{user_id}的推荐.xlsx",
                             extra_score=algorithm == "协同过滤")
        if algorithm == "协同过滤":
            st.caption("预测分是按相似电影的评分加权的估计；推荐得分是相似度与评分乘积的和，用来排序。")
        else:
            st.caption("预测分是矩阵分解估计的用户会给这部电影打的分，限定在 0.5~5.0 之间。")

# ---------- 相似电影 ----------
with tab_similar:
    column1, column2 = st.columns([4, 1])
    keyword = column1.text_input("搜索片名", value="Toy Story", placeholder="输入片名的一部分，例如 Toy Story").strip()
    top_n_similar = column2.slider("推荐数量 N", 5, 50, config.TOP_N, key="similar_n")

    counts = ratings.groupby("movie_id").size().rename("rating_count")
    pool = movies.merge(counts, on="movie_id", how="left").sort_values("rating_count", ascending=False, ignore_index=True)
    matched = pool[pool["title"].str.contains(keyword, case=False, regex=False)] if keyword else pool.head(100)
    options = matched["title"].tolist()
    if not options:
        st.info(f"没有找到片名包含「{keyword}」的电影。请换一个关键词。")
    choice = st.selectbox("选择电影", options or ["（没有匹配的电影）"])
    applied = common.apply_button("similar", {"movie": choice, "top_n": top_n_similar}, label="查看相似电影")

    chosen = movies[movies["title"] == applied["movie"]]
    if len(chosen):
        movie_id = int(chosen["movie_id"].iloc[0])
        title, year = chosen["title"].iloc[0], chosen["year"].iloc[0]
        chinese = access.attach_douban_info(chosen[["movie_id"]])["douban_title"].iloc[0]
        year_text = f"{int(year)} 年" if pd.notna(year) else "年份不详"
        extra = f"，匹配到的豆瓣条目是《{chinese}》" if pd.notna(chinese) else ""
        st.markdown(f"**所选电影**：《{title}》，{year_text}，类型：{common.format_genres(chosen['genres'].iloc[0])}{extra}")
        result = item_cf.similar(movie_id, applied["top_n"])
        if result.empty:
            result = content.similar(movie_id, applied["top_n"], min_ratings=min_ratings)
            if result.empty:
                st.warning(f"这部电影的评分人数不足 {min_ratings}，且没有可用的类型相似电影。可以换一部电影。")
            else:
                st.markdown(f"**按类型与《{title}》最相似的 {len(result)} 部电影**")
                show_recommendations(result, "similar_content", f"与{title}相似的电影_按类型.xlsx")
                st.caption("该电影不在协同过滤候选集时，改用 MovieLens 类型向量的余弦相似度。")
        else:
            st.markdown(f"**与《{title}》最相似的 {len(result)} 部电影**")
            show_recommendations(result, "similar", f"与{title}相似的电影.xlsx")
            st.caption("相似度是余弦相似度，取值 0~1，越大越相似。结果不含这部电影本身。")

# ---------- 我来评分（选做）：给几部电影打分，当即得到推荐 ----------
with tab_rate:
    st.write(
        "给下面这些热门电影打分，系统当即给出推荐，不要求用户在数据集中。至少给 5 部打分效果较好。"
        "0.0 分表示没看过。"
    )
    pool = popularity.top_n(30, config.WEIGHTED_RANK_M).merge(movies[["movie_id", "clean_title"]], on="movie_id")
    columns = st.columns(3)
    given = {}
    for index, row in enumerate(pool.itertuples(index=False)):
        with columns[index % 3]:
            score = st.slider(
                f"{row.clean_title}（{row.year}）", 0.0, 5.0, 0.0, 0.5, key=f"rate_{row.movie_id}", format="%.1f 分"
            )
        if score > 0:
            given[int(row.movie_id)] = score

    rate_n = st.slider("推荐数量 N", 5, 30, config.TOP_N, key="rate_n")
    applied = common.apply_button("rate", {"n": rate_n, "ratings": tuple(given.items())}, label="获取推荐")
    my_ratings = pd.DataFrame(applied["ratings"], columns=["movie_id", "rating"])
    if my_ratings.empty:
        st.info("还没有打分。给电影打分后点击「获取推荐」。")
    elif is_cold(my_ratings["movie_id"]):
        mine = my_ratings.merge(movies[["movie_id", "title", "year", "genres"]], on="movie_id")
        common.show_table(mine, "my_input", None, drop=RESULT_DROP, title="你的评分")
        content_result = content.recommend_from_ratings(my_ratings, applied["n"], min_ratings)
        show_cold_start("你评分的电影都不在候选电影中，没有可用的评分，", applied["n"], content_result)
    else:
        mine = my_ratings.merge(movies[["movie_id", "title", "year", "genres"]], on="movie_id").sort_values("rating", ascending=False)
        common.show_table(mine, "my_input", None, drop=RESULT_DROP, title="你的评分")
        left, right = st.columns(2)
        with left:
            st.markdown("**协同过滤的推荐**")
            result = item_cf.recommend_from_ratings(my_ratings, applied["n"])
            show_recommendations(result, "rate_cf", "我来评分_协同过滤的推荐.xlsx", extra_score=True)
        with right:
            st.markdown("**矩阵分解的推荐**")
            result = factorization.recommend_from_ratings(my_ratings, applied["n"], min_ratings=min_ratings)
            show_recommendations(result, "rate_mf", "我来评分_矩阵分解的推荐.xlsx")


