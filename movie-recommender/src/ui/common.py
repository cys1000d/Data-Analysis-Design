"""界面共用的组件（成员 B）。

分析函数和算法函数返回的数据表用英文列名，显示到界面上时在这里换成中文列名和中文类型名。
从数据库取数的结果和训练好的模型都做了缓存，反复操作界面时不会重复计算。
"""
import math
import time

import pandas as pd
import streamlit as st

from src import config
from src.data import access
from src.models import ContentBasedRecommender, ItemCFRecommender, MatrixFactorization, PopularityRecommender
from src.models.item_cf import model_path as item_cf_path
from src.models.mf import model_path as mf_path

PAGE_SIZE = 20  # 数据表超过这个行数时分页显示
PAGE_BUTTONS_MAX = 10  # 页数不超过这个值时，页码用单选按钮显示；再多改用下拉框
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

_navigation_running = False  # 当前页面是否正由入口 app.py 的 st.navigation 运行，见 enter_through_app

# 数据表的英文列名在界面上的中文名称
COLUMN_LABELS = {
    "movie_id": "电影编号", "title": "片名", "clean_title": "片名（不含年份）", "year": "年份", "genres": "类型",
    "user_id": "用户编号", "rating": "评分", "timestamp": "评分时间",
    "douban_id": "豆瓣编号", "rank": "排名", "original_title": "原名", "alt_title": "港台译名", "director": "导演",
    "casts": "主演", "country": "国家", "genres_zh": "类型（豆瓣原文）", "votes": "评价人数", "quote": "一句话简介",
    "cover_url": "封面地址", "douban_title": "中文片名", "douban_rating": "豆瓣评分", "score": "匹配置信度",
    "match_method": "匹配方式",
    "rating_count": "评分人数", "mean_rating": "平均评分", "weighted_rating": "加权评分", "popularity": "评分人数",
    "similarity": "相似度", "prediction": "预测分", "count": "数量", "share": "占比", "genre": "类型（代码）",
    "genre_zh": "类型", "movie_count": "电影数量", "period": "年份", "name": "名称",
    "table_name": "表名", "raw_rows": "原始行数", "clean_rows": "清洗后行数", "dup_removed": "删除的重复行",
    "missing_cells": "缺失值个数", "outliers": "标记的异常值个数", "note": "说明", "item": "项目", "value": "内容",
    "step": "步骤", "status": "状态", "message": "说明", "created_at": "时间",
    "method": "方法", "rmse": "RMSE", "mae": "MAE", "seconds": "耗时（秒）", "precision": "精确率",
    "recall": "召回率", "coverage": "覆盖率", "model": "模型", "accuracy": "准确率", "f1": "F1",
    "roc_auc": "ROC 曲线下面积", "train_accuracy": "训练集准确率", "feature": "特征",
    "importance": "重要性", "coefficient": "系数", "k": "簇数 K", "inertia": "簇内误差平方和",
    "silhouette": "轮廓系数", "cluster": "簇编号", "cluster_name": "簇", "size": "人数", "rating_count_mean": "平均评分数",
    "top_genres": "评分最多的三个类型", "pc1": "第一主成分", "pc2": "第二主成分", "source": "数据源",
    "record_id": "记录编号", "field": "字段",
}


# ---------- 取数（结果缓存，更新数据后清除） ----------
@st.cache_data(show_spinner=False)
def load_ratings():
    return access.get_ratings()


@st.cache_data(show_spinner=False)
def load_movies():
    return access.get_movies()


@st.cache_data(show_spinner=False)
def load_movie_genres():
    return access.get_movie_genres()


@st.cache_data(show_spinner=False)
def load_douban_movies():
    return access.get_douban_movies()


@st.cache_data(show_spinner=False)
def load_movie_match():
    return access.get_movie_match()


@st.cache_data(show_spinner=False)
def load_genre_dict():
    return access.get_genre_dict()


@st.cache_data(show_spinner=False)
def load_overview():
    return access.get_overview()


@st.cache_data(show_spinner=False)
def load_quality_report():
    return access.get_quality_report(), access.get_quality_notes()


def clear_cache():
    """数据更新之后调用，清除取数结果和模型的缓存。"""
    st.cache_data.clear()
    st.cache_resource.clear()


def run_navigation(pages):
    """入口 app.py 调用：登记页面和中文标题，然后运行当前页面。"""
    global _navigation_running
    navigation = st.navigation(pages, position="sidebar")
    _navigation_running = True
    try:
        navigation.run()
    finally:
        _navigation_running = False


def enter_through_app():
    """每个页面脚本的第一条语句。

    页面由入口 app.py 运行时，这里什么都不做。页面被直接运行时——例如服务器刚启动，浏览器直接打开的就是
    某个子页面的网址，这时 Streamlit 按 pages/ 目录的默认方式直接运行这个脚本，不经过 app.py，左侧导航
    显示的是英文文件名——先转入入口 app.py，由它登记页面和中文标题，再运行当前页面。
    """
    if _navigation_running:
        return
    import app  # 延迟导入：app.py 也导入了本模块

    app.main()
    st.stop()  # 页面已经由 app.py 运行过了，直接运行的过程到此为止


def database_stamp():
    """数据库文件的修改时间和大小。文件被别的程序更新过（例如在命令行运行了 build_database.py）时会变化。"""
    try:
        stat = config.DB_PATH.stat()
    except OSError:  # 文件不存在
        return None
    return stat.st_mtime_ns, stat.st_size


def guard_database():
    """每个页面的开头调用：数据库不存在或没有数据时在页面上提示，并结束本页。

    界面运行期间数据库文件被别的程序更新过时，先清除缓存，这一次就读到新数据。
    """
    stamp = database_stamp()
    previous = st.session_state.get("database_stamp")
    if previous is not None and previous != stamp:
        clear_cache()
    st.session_state["database_stamp"] = stamp
    try:
        overview = load_overview()
    except access.DatabaseNotFoundError as e:
        st.warning(str(e))
        st.stop()
    if not overview["has_data"]:
        st.warning("数据库里还没有数据。请先运行 python scripts/build_database.py 完成初始化。")
        st.stop()


# ---------- 模型（界面启动时从文件加载，没有文件时现训练并保存） ----------
@st.cache_resource(show_spinner="正在训练协同过滤模型……")
def load_item_cf(min_ratings, cf_k, centered):
    path = item_cf_path(min_ratings, cf_k, centered)
    if path.exists():
        try:
            return ItemCFRecommender.load(path)
        except Exception:  # 文件损坏或版本不一致时重新训练
            pass
    model = ItemCFRecommender().fit(load_ratings(), min_ratings, cf_k, movies=load_movies(), centered=centered)
    model.save(path)
    return model


@st.cache_resource(show_spinner="正在训练矩阵分解模型……")
def load_mf(factors, epochs):
    path = mf_path(factors, epochs)
    if path.exists():
        try:
            return MatrixFactorization.load(path)
        except Exception:
            pass
    model = MatrixFactorization().fit(load_ratings(), k=factors, epochs=epochs, movies=load_movies())
    model.save(path)
    return model


@st.cache_resource(show_spinner=False)
def load_popularity():
    return PopularityRecommender().fit(load_ratings(), load_movies())


@st.cache_resource(show_spinner="正在准备类型推荐模型……")
def load_content():
    return ContentBasedRecommender().fit(load_movies(), load_ratings())


def train_models(min_ratings, cf_k, centered, factors=config.MF_FACTORS, epochs=config.MF_EPOCHS):
    """重新训练协同过滤和矩阵分解并保存。返回两种模型各自的耗时（秒）。"""
    ratings, movies = load_ratings(), load_movies()
    started = time.perf_counter()
    item_cf = ItemCFRecommender().fit(ratings, min_ratings, cf_k, movies=movies, centered=centered)
    item_cf.save()
    cf_seconds = time.perf_counter() - started
    factorization = MatrixFactorization().fit(ratings, k=factors, epochs=epochs, movies=movies)
    factorization.save()
    return {"协同过滤": cf_seconds, "矩阵分解": factorization.seconds}


# ---------- 数据表的显示与导出 ----------
def format_genres(text):
    """类型代码转成中文名称："Adventure|Animation" → "冒险 / 动画"。"""
    names = dict(zip(load_genre_dict()["genre"], load_genre_dict()["name_zh"]))
    parts = [names.get(code, "未标注" if code == config.NO_GENRE else code) for code in str(text).split("|") if code]
    return " / ".join(parts)


def display_table(df, drop=()):
    """转成界面显示用的表：英文列名换成中文，类型代码换成中文，评分时间转成年月日。"""
    out = df.drop(columns=[column for column in drop if column in df.columns]).copy()
    if "genres" in out.columns:
        out["genres"] = out["genres"].map(format_genres)
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], unit="s").dt.strftime("%Y-%m-%d")
    for column in out.columns:
        if pd.api.types.is_float_dtype(out[column]):
            out[column] = out[column].round(4)
    # 同一张表里有两列的中文名称相同时，后面的一列后面加上英文列名。列名重复会让 st.dataframe 报错。
    labels, used = [], set()
    for column in out.columns:
        label = COLUMN_LABELS.get(column, column)
        if label in used:
            label = f"{label}（{column}）"
        used.add(label)
        labels.append(label)
    return out.set_axis(labels, axis=1)


def download_excel(df, filename, key=None, label="导出 Excel"):
    """导出 Excel 的按钮。文件同时保存在 data/output/exports/ 下。"""
    path = access.export_excel(df, filename)
    st.download_button(label, data=path.read_bytes(), file_name=path.name, mime=XLSX_MIME, key=key)


def show_table(df, key, filename=None, drop=(), page_size=PAGE_SIZE, title=None):
    """显示数据表。超过 page_size 行时分页显示；给了 filename 时附带导出 Excel 的按钮。"""
    table = display_table(df, drop)
    if title:
        st.markdown(f"**{title}**（共 {len(table)} 行）")
    else:
        st.caption(f"共 {len(table)} 行")
    if len(table) > page_size:
        pages = math.ceil(len(table) / page_size)
        numbers = list(range(1, pages + 1))
        if pages <= PAGE_BUTTONS_MAX:  # 页数少时用单选按钮，一眼能看到有哪几页
            page = st.radio(
                "页码", numbers, horizontal=True, key=f"{key}_page", label_visibility="collapsed",
                format_func=lambda number: f"第 {number} 页",
            )
        else:  # 页数多时单选按钮排不下，改用下拉框
            page = st.selectbox(
                "页码", numbers, key=f"{key}_page", format_func=lambda number: f"第 {number} / {pages} 页",
            )
        start = (page - 1) * page_size
        st.dataframe(table.iloc[start:start + page_size], hide_index=True, width="stretch")
        st.caption(f"第 {page} / {pages} 页，每页 {page_size} 行")
    else:
        st.dataframe(table, hide_index=True, width="stretch")
    if filename:
        download_excel(table, filename, key=f"{key}_export")
    return table


def show_notes(df, title=None):
    """显示以文字为主的表（更新日志、质量报告的说明），每行显示成一条，长文字自动换行。

    st.dataframe 里的文字只占一行的宽度，超出的部分看不到，所以这类表改用列表显示。
    """
    table = display_table(df)
    if title:
        st.markdown(f"**{title}**（共 {len(table)} 行）")
    lines = []
    for row in table.itertuples(index=False):
        cells = [f"**{column}**：{'' if pd.isna(value) else value}" for column, value in zip(table.columns, row)]
        lines.append("- " + "　".join(cells))
    st.markdown("\n".join(lines))


def apply_button(key, values, label="应用参数并重新计算"):
    """参数改变后，点击按钮才重新计算。返回已经应用的参数（字典）。

    第一次进入页面时直接采用当前控件的值；之后只有点击按钮，才把控件的当前值记为已应用。
    """
    clicked = st.button(label, key=f"{key}_apply", type="primary")
    applied = st.session_state.get(f"{key}_applied")
    if clicked or applied is None:
        applied = dict(values)
        st.session_state[f"{key}_applied"] = applied
    elif applied != dict(values):
        st.caption("参数已经修改，点击按钮后生效。")
    return applied


def genre_options(source):
    """类型下拉框的选项，每项是 (英文代码, 显示用的文字)。source 取 "movielens" 或 "douban"。"""
    genre_dict = load_genre_dict()
    names = dict(zip(genre_dict["genre"], genre_dict["name_zh"]))
    if source == "movielens":
        codes = genre_dict.loc[genre_dict["in_movielens"] == 1, "genre"].tolist()
    else:
        codes = sorted({code for text in load_douban_movies()["genres"] for code in str(text).split("|") if code})
    return [(code, f"{names.get(code, code)}（{code}）") for code in codes]
