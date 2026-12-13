"""画图函数的测试：界面图表都有标题和坐标轴名称，说明书的图片能保存成文件、文字用中文。"""
import pytest

from src.analysis import statistics as stats
from src.viz import matplotlib_charts as mpl
from src.viz import plotly_charts as charts

# 界面图表的配置，与统计分析页面、模型评估页面里的用法一致
FIGURE_CASES = {
    "评分分布": lambda data: charts.bar_chart(data["distribution"], "rating", "count", "各评分值的数量", "评分", "评分条数"),
    "评分占比": lambda data: charts.pie_chart(data["distribution"], "rating", "count", "各评分值的占比"),
    "类型电影数量": lambda data: charts.bar_chart(data["genre"], "genre_zh", "movie_count", "各类型的电影数量", "类型", "电影数量"),
    "按年折线": lambda data: charts.bar_line_chart(data["year"], "period", "movie_count", "mean_rating", "标题", "年份", "电影数量", "平均评分"),
    "按年代": lambda data: charts.bar_chart(data["decade"], "period", "mean_rating", "每个年代的平均评分", "年代", "平均评分"),
    "豆瓣条形图": lambda data: charts.bar_chart(data["director"].head(10), "name", "count", "上榜电影最多的十位导演", "数量（部）", "导演", horizontal=True),
    "热度散点图": lambda data: charts.scatter_chart(data["scatter"], "votes", "rating", "热度与评分", "评分人数", "评分", log_x=True),
    "直方图": lambda data: charts.histogram(data["counts"], "每人评分数的分布", "评分数", "用户数", bin_size=20),
    "折线图": lambda data: charts.line_chart(data["monthly"], "month", "count", "按年月的评分数量", "年月", "评分数量", markers=False),
}


@pytest.fixture(scope="module")
def chart_data(ratings, movies, genres, douban):
    behavior = stats.user_behavior(ratings)
    return {
        "distribution": stats.rating_distribution(ratings),
        "genre": stats.genre_summary(movies, genres, ratings),
        "year": stats.year_summary(movies, ratings, "year"),
        "decade": stats.year_summary(movies, ratings, "decade"),
        "director": stats.douban_summary(douban, "director"),
        "scatter": stats.votes_rating_correlation("douban")["scatter"],
        "counts": behavior["count"]["count"],
        "monthly": behavior["monthly"],
    }


@pytest.mark.parametrize("name", sorted(FIGURE_CASES))
def test_plotly_charts_have_title_and_axis_names(name, chart_data):
    figure = FIGURE_CASES[name](chart_data)
    assert figure.layout.title.text, "图表缺少标题"
    assert len(figure.data) > 0
    if name != "评分占比":  # 饼图没有坐标轴
        assert figure.layout.xaxis.title.text, "图表缺少横轴名称"
        assert figure.layout.yaxis.title.text, "图表缺少纵轴名称"
    assert "YaHei" in figure.layout.font.family  # 中文字体


def test_plotly_heatmap_confusion_and_roc():
    import numpy as np
    import pandas as pd

    matrix = pd.DataFrame([[0.3, 0.2], [0.1, 0.5]], index=["第 1 类", "第 2 类"], columns=["动作", "喜剧"])
    heatmap = charts.heatmap(matrix, "各簇的类型偏好", "类型", "簇")
    assert heatmap.layout.title.text == "各簇的类型偏好"
    confusion = charts.confusion_matrix(np.array([[470, 29], [47, 22]]), "随机森林的混淆矩阵")
    assert confusion.data[0].z.tolist() == [[470, 29], [47, 22]]
    roc = charts.roc_curves({"逻辑回归": pd.DataFrame({"fpr": [0, 1], "tpr": [0, 1]})}, {"逻辑回归": 0.78})
    assert "AUC = 0.780" in roc.data[1].name


def test_plotly_bar_chart_hover_and_legend():
    import pandas as pd

    table = pd.DataFrame({"method": ["甲", "甲", "乙", "乙"], "指标": ["RMSE", "MAE", "RMSE", "MAE"], "数值": [1.0, 0.8, 0.9, 0.7]})
    figure = charts.bar_chart(table, "method", "数值", "对比", "方法", "误差", color="指标")
    assert [trace.name for trace in figure.data] == ["RMSE", "MAE"]  # 图例
    assert figure.data[0].hovertemplate == "%{x}<br>误差：%{y:,}<extra></extra>"  # 悬停显示分类名和数值


def test_matplotlib_saves_png_with_chinese_font(tmp_path, ratings):
    from src import config

    font = mpl.setup_font()
    if font is None:
        pytest.skip("系统里没有中文字体")
    distribution = stats.rating_distribution(ratings)
    fig, ax = mpl.new_figure()
    mpl.bar(ax, distribution, "rating", "count", "各评分值的数量", "评分", "评分条数")
    target = tmp_path / "figures"
    original = config.FIGURES_DIR
    config.FIGURES_DIR = target
    try:
        path = mpl.save(fig, "测试图片", dpi=72)
    finally:
        config.FIGURES_DIR = original
    assert path.exists() and path.suffix == ".png" and path.stat().st_size > 1000
