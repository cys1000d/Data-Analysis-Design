"""界面的自动化测试：用 Streamlit 自带的 AppTest 运行各个页面脚本，模拟输入和点击，检查页面没有报错、内容符合预期。

对应验收用例 T07~T12、T17 在界面上的操作。需要先有 data/movie.db。
"""
import math
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.data import access
from src.models import store
from src.ui import common

ROOT = Path(__file__).resolve().parents[1]
needs_database = pytest.mark.skipif(not config.DB_PATH.exists(), reason="需要先运行 scripts/build_database.py 生成数据库")
HAS_ARCHIVES = (config.DOUBAN_RAW_DIR / "top250_000.html").exists() and config.RATINGS_FILE.exists()


@pytest.fixture(autouse=True)
def navigation_mode():
    """这些测试直接运行 pages/ 下的页面脚本。界面运行时，页面由入口 app.py 运行，这里模拟这种状态。
    页面被直接运行时的处理，单独在 test_page_run_directly_is_handed_to_entry 里测试。"""
    common._navigation_running = True
    yield
    common._navigation_running = False


@needs_database
def test_page_run_directly_is_handed_to_entry(monkeypatch):
    """页面脚本被直接运行（没有经过入口 app.py）时，先交给入口处理，页面内容不会显示两遍。"""
    import app

    calls = []
    monkeypatch.setattr(app, "main", lambda: calls.append(1))
    common._navigation_running = False
    at = AppTest.from_file(str(ROOT / "pages" / "data_management.py"), default_timeout=600)
    at.run()
    assert calls == [1]  # 转入了入口
    assert not at.exception and not at.title and not at.dataframe  # 入口运行页面之前，这里什么都不显示


def assert_clean(at):
    """页面上没有任何报错。"""
    assert not at.exception, "\n".join(str(error.value) for error in at.exception)


def open_page(path):
    """运行项目根目录下的一个页面脚本。"""
    at = AppTest.from_file(str(ROOT / path), default_timeout=600)
    at.run()
    assert_clean(at)
    return at


def find(at, kind, label, index=0):
    """按显示名称取第 index 个（从 0 数）控件。同一个名称的控件可能不止一个，例如三个「推荐数量 N」。"""
    matched = [element for element in getattr(at, kind) if element.label == label]
    assert len(matched) > index, f"页面上没有第 {index + 1} 个「{label}」"
    return matched[index]


def operate(at, element, action, value):
    """对控件做一次操作（输入、选择、拖动），然后重新运行页面。"""
    getattr(element, action)(value)
    at.run()
    assert_clean(at)


def click(at, label, index=0):
    """点击按钮，然后重新运行页面。"""
    find(at, "button", label, index).click()
    at.run()
    assert_clean(at)


def table_with(at, column):
    """包含指定列的数据表。一个页面上有多个页签时，按列名找表。"""
    matches = [table.value for table in at.dataframe if column in table.value.columns]
    assert len(matches) == 1, f"页面上应有且只有一张带「{column}」列的表，实际有 {len(matches)} 张"
    return matches[0]


def labels(at, kind):
    """某一类控件的显示名称。"""
    return [element.label for element in getattr(at, kind)]


def texts(at, kind):
    """某一类文本元素的内容，去掉 Markdown 的加粗标记。"""
    return [element.value.replace("**", "") for element in getattr(at, kind)]


def rated_titles(user_id):
    """一位用户评过分的电影的片名。"""
    rated = access.get_ratings().loc[access.get_ratings()["user_id"] == user_id, "movie_id"]
    return set(access.get_movies().set_index("movie_id").loc[rated, "title"])


# ---------- 显示用的表 ----------
def test_display_table_translates_columns():
    frame = pd.DataFrame({"movie_id": [1], "genres": ["Adventure|Animation"], "timestamp": [838984050], "mean_rating": [3.14159]})
    table = common.display_table(frame)
    assert list(table.columns) == ["电影编号", "类型", "评分时间", "平均评分"]
    assert table.iloc[0].tolist() == [1, "冒险 / 动画", "1996-08-02", 3.1416]


def test_display_table_labels_are_unique():
    """换成中文列名之后不能有重名，否则界面上的表格会报错（豆瓣查询结果的两个「类型」列就是这样出错的）。"""
    table = common.display_table(pd.DataFrame(columns=["douban_id", "title", "genres", "genres_zh", "rating"]))
    assert table.columns.tolist() == ["豆瓣编号", "片名", "类型", "类型（豆瓣原文）", "评分"]
    everything = common.display_table(pd.DataFrame(columns=list(common.COLUMN_LABELS)))
    assert everything.columns.is_unique and len(everything.columns) == len(common.COLUMN_LABELS)


def test_display_table_makes_colliding_labels_distinct():
    table = common.display_table(pd.DataFrame({"note": ["甲"], "message": ["乙"], "unknown_column": ["丙"]}))
    assert table.columns.tolist() == ["说明", "说明（message）", "unknown_column"]


# ---------- 首页 ----------
@needs_database
def test_home_page():
    at = open_page("app.py")
    assert at.title[0].value == "电影数据分析与推荐系统"
    assert {card.label: card.value for card in at.metric} == {
        "用户数": "610", "电影数": "9,742", "评分数": "100,836", "豆瓣电影数": "250",
    }
    assert any("最近一次更新" in text for text in texts(at, "success"))
    assert len(at.get("plotly_chart")) == 1
    assert "全部 100,836 条评分的平均分是 3.50" in texts(at, "caption")[-1]
    guide = [re.match(r"- \*\*(.+?)\*\*", block.value).group(1) for block in at.markdown]
    assert guide == ["数据管理", "统计分析", "智能推荐", "模型评估"]


# ---------- 数据管理：T07 条件查询、F3.2 翻页 ----------
@needs_database
def test_query_movielens_movies():
    at = open_page("pages/data_management.py")
    assert any("最近一次更新" in text for text in texts(at, "success"))
    # 更新日志和质量报告的说明是长文字，用列表显示（每行一条），不会被截断
    blocks = texts(at, "markdown")
    assert [block for block in blocks if not block.startswith("- ")][:4] == [
        "最近几次更新的日志（共 8 行）", "各张表的清洗情况（共 4 行）", "各表的说明（共 4 行）", "补充说明（共 8 行）",
    ]
    log, table_notes, extra_notes = [block.split("\n") for block in blocks if block.startswith("- ")]
    assert len(log) == 8 and "步骤：更新完成　状态：成功　说明：评分 100,836 条" in log[0]
    assert len(table_notes) == 4 and table_notes[0].startswith("- 表名：rating（评分表）　说明：")
    assert len(extra_notes) == 8 and extra_notes[5].startswith("- 项目：主演字段的完整情况　内容：")
    assert "其余 91 条留空" in extra_notes[5]
    assert list(at.dataframe[0].value.columns) == [
        "表名", "原始行数", "清洗后行数", "删除的重复行", "缺失值个数", "标记的异常值个数",
    ]
    assert len(at.dataframe[1].value) == common.PAGE_SIZE  # 折叠区域里的异常值表超过 20 行，分页显示
    assert f"查看被标记的异常值（共 {len(access.get_outlier_flags())} 条）" == at.expander[0].label

    operate(at, find(at, "text_input", "片名关键词"), "input", "Toy")
    operate(at, find(at, "slider", "年份区间"), "set_value", (1990, 2000))
    operate(at, find(at, "selectbox", "类型"), "select", ("Animation", "动画（Animation）"))  # 选项的原始值是 (代码, 显示文字)
    click(at, "查询")
    assert "MovieLens 电影的查询结果（共 2 行）" in texts(at, "markdown")
    result = at.dataframe[-1].value  # 查询结果显示在页面最后
    assert result["片名"].tolist() == ["Toy Story (1995)", "Toy Story 2 (1999)"]  # 片名、年份、类型三个条件同时生效
    assert list(result.columns) == ["电影编号", "片名", "年份", "类型"]
    assert [button.label for button in at.download_button].count("导出 Excel") == 3  # 查询结果也可以导出


@needs_database
def test_query_without_result_shows_message():
    at = open_page("pages/data_management.py")
    operate(at, find(at, "text_input", "片名关键词"), "input", "没有这部电影的片名xyz")
    click(at, "查询")
    assert any("没有符合条件的电影" in text for text in texts(at, "warning"))


@needs_database
def test_query_douban_movies_with_pagination():
    at = open_page("pages/data_management.py")
    assert [box.label for box in at.selectbox] == ["页码", "类型"]  # 第一个「页码」是异常值表的翻页下拉框
    operate(at, find(at, "radio", "数据源"), "set_value", "豆瓣电影")
    assert [box.label for box in at.selectbox] == ["页码", "类型", "国家"]  # 豆瓣电影多了国家、评分区间、导演三个条件
    assert [box.label for box in at.text_input] == ["片名关键词", "导演"]
    operate(at, find(at, "selectbox", "国家"), "select", "日本")
    operate(at, find(at, "slider", "评分区间"), "set_value", (8.4, 9.7))
    click(at, "查询")

    title = next(text for text in texts(at, "markdown") if "查询结果" in text)
    count = int(re.search(r"共 (\d+) 行", title).group(1))
    assert "豆瓣电影" in title and count == 35  # 国家字段用"/"分隔，含日本的电影有 35 部
    first = table_with(at, "类型（豆瓣原文）")
    assert list(first.columns[:3]) == ["豆瓣编号", "排名", "片名"] and "封面地址" not in first.columns
    assert first["国家"].map(lambda names: "日本" in names.split("/")).all()
    assert first["评分"].between(8.4, 9.7).all()
    assert first.columns.is_unique and {"类型", "类型（豆瓣原文）"} <= set(first.columns)

    pages = math.ceil(count / common.PAGE_SIZE)
    assert pages == 2 and len(first) == common.PAGE_SIZE
    outliers_pages = math.ceil(len(access.get_outlier_flags()) / common.PAGE_SIZE)
    paging = [box for box in at.selectbox if box.label == "页码"]  # 异常值表有 60 页，页码改用下拉框
    assert len(paging) == 1 and outliers_pages == 60 and paging[0].options[-1] == f"第 {outliers_pages} / {outliers_pages} 页"
    assert find(at, "radio", "页码").options == ["第 1 页", "第 2 页"]  # 查询结果只有两页，页码用单选按钮
    operate(at, paging[0], "select", outliers_pages)  # 异常值表翻到最后一页
    flags = len(access.get_outlier_flags())
    assert len(at.dataframe[1].value) == flags - (outliers_pages - 1) * common.PAGE_SIZE
    operate(at, find(at, "radio", "页码"), "set_value", 2)
    second = table_with(at, "类型（豆瓣原文）")
    assert len(second) == count - common.PAGE_SIZE and "第 2 / 2 页，每页 20 行" in texts(at, "caption")
    assert not set(first["片名"]) & set(second["片名"])  # 两页的内容不重复


@needs_database
def test_export_quality_report():
    at = open_page("pages/data_management.py")
    assert len(at.download_button) == 2  # 更新日志、异常值标记
    click(at, "导出质量报告 Excel")
    assert len(at.download_button) == 3


@pytest.fixture
def database_copy(tmp_path, monkeypatch):
    """数据库的临时副本。把数据库路径指向它，测试里更新数据不会改动项目里的数据库。"""
    database = tmp_path / "movie.db"
    shutil.copyfile(config.DB_PATH, database)
    monkeypatch.setattr(config, "DB_PATH", database)
    common.clear_cache()
    yield database
    common.clear_cache()


@needs_database
@pytest.mark.skipif(not HAS_ARCHIVES, reason="需要 data/raw 下两个数据源的存档")
def test_update_data_from_page(database_copy):
    """点击「更新数据」：存档都在时不联网，用存档重建数据库。"""
    at = open_page("pages/data_management.py")
    before = access.get_overview()["last_update"]
    click(at, "更新数据")
    assert not texts(at, "error") and not texts(at, "warning")
    overview = access.get_overview()
    assert overview["last_update"] != before and overview["last_status"] == "成功"
    assert access.get_data_log(3)["step"].iloc[0] == "更新完成"
    assert any("最近一次更新：" + str(overview["last_update"])[:16] in text for text in texts(at, "success"))


@needs_database
def test_page_refreshes_cache_when_database_file_changes(monkeypatch):
    """界面运行期间数据库被别的程序更新过时，下一次运行页面会清除缓存，读到新数据。"""
    stamps = iter([(1, 100), (1, 100), (2, 120)])
    monkeypatch.setattr(common, "database_stamp", lambda: next(stamps, (2, 120)))
    cleared = []
    monkeypatch.setattr(common, "clear_cache", lambda: cleared.append(1))
    at = open_page("pages/data_management.py")  # 第一次运行：记下文件的状态
    at.run()
    assert cleared == []  # 文件没有变化，不清除
    at.run()
    assert cleared == [1]  # 文件变了，清除一次
    at.run()
    assert cleared == [1]  # 之后文件没有再变，不再清除


# ---------- 统计分析：T09 ----------
@needs_database
def test_statistics_page():
    at = open_page("pages/statistics.py")
    assert [tab.label for tab in at.tabs] == ["评分分布", "类型分析", "年代分析", "豆瓣 Top250 分析", "热度与评分", "用户行为"]
    assert len(at.get("plotly_chart")) >= 10
    metrics = {card.label: card.value for card in at.metric}
    assert (metrics["平均分"], metrics["中位数"], metrics["标准差"]) == ("3.50", "3.50", "1.04")
    columns = [table.value.columns.tolist() for table in at.dataframe]
    assert ["评分", "数量", "占比"] in columns and ["类型", "电影数量", "平均评分", "评分人数"] in columns
    for names in columns:  # 每张表的列名都不能重复
        assert len(names) == len(set(names))


@needs_database
def test_statistics_page_reacts_to_controls():
    at = open_page("pages/statistics.py")
    for dimension in ["主演", "国家", "类型", "年代"]:
        operate(at, find(at, "radio", "统计维度"), "set_value", dimension)
    operate(at, find(at, "radio", "数据源"), "set_value", "豆瓣 Top250（评价人数）")
    assert any("评价人数与评分的 Pearson 相关系数" in text for text in texts(at, "caption"))

    operate(at, find(at, "slider", "年份区间"), "set_value", (2000, 2010))
    assert "参数已经修改，点击按钮后生效。" in texts(at, "caption")  # 点击按钮之前不重新计算
    assert not any("当前年份区间：2000—2010 年" in text for text in texts(at, "caption"))
    click(at, "应用参数并重新计算")
    assert any("当前年份区间：2000—2010 年" in text for text in texts(at, "caption"))

    downloads = len(at.download_button)
    click(at, "导出 Excel", index=0)  # 年代分析
    assert len(at.download_button) == downloads + 1 and "下载 A3_年代分析统计.xlsx" in labels(at, "download_button")
    click(at, "导出 Excel", index=2)  # 用户行为；上一次点击过的按钮不再保持点击状态
    assert len(at.download_button) == downloads + 1 and "下载 A6_用户评分行为统计.xlsx" in labels(at, "download_button")


# ---------- 智能推荐：T10 相似电影、T11 给用户推荐、T12 冷启动 ----------
@needs_database
def test_recommend_for_user():
    at = open_page("pages/recommendation.py")
    assert [tab.label for tab in at.tabs] == ["给用户推荐", "相似电影", "我来评分（选做）"]
    user_id = 196
    operate(at, find(at, "selectbox", "用户编号"), "select", user_id)
    click(at, "生成推荐")
    assert any(text.startswith(f"用户 {user_id} 评分最高的 5 部电影") for text in texts(at, "markdown"))
    assert "推荐结果：协同过滤从用户没评过分的候选电影中选出的前 10 部" in texts(at, "markdown")
    result = table_with(at, "推荐得分")
    assert list(result.columns) == ["推荐得分", "片名", "年份", "类型", "预测分", "中文片名"] and len(result) == 10
    assert not set(result["片名"]) & rated_titles(user_id)  # 只推荐没评过分的电影
    assert result["推荐得分"].is_monotonic_decreasing and result["预测分"].between(0.5, 5.0).all()

    operate(at, find(at, "radio", "推荐算法"), "set_value", "矩阵分解")
    operate(at, find(at, "slider", "推荐数量 N"), "set_value", 15)
    click(at, "生成推荐")
    assert "推荐结果：矩阵分解从用户没评过分的候选电影中选出的前 15 部" in texts(at, "markdown")
    result = table_with(at, "预测分")
    assert len(result) == 15 and "预测分" in result.columns
    assert not set(result["片名"]) & rated_titles(user_id) and result["预测分"].between(0.5, 5.0).all()


@needs_database
def test_cold_start_user_gets_popular_lists():
    """T12：评分过的电影都不在候选集内的用户，两种算法都显示加权评分榜和豆瓣 Top250 榜。"""
    ratings = access.get_ratings()
    counts = ratings["movie_id"].value_counts()
    for threshold, expected in ((10, 0), (20, 0), (50, 4)):  # 门槛取 10 或 20 时没有这样的用户，取 50 时有 4 位
        has_candidate = (ratings["movie_id"].map(counts) >= threshold).groupby(ratings["user_id"]).any()
        assert (~has_candidate).sum() == expected
    cold_users = has_candidate.index[~has_candidate].tolist()

    at = open_page("pages/recommendation.py")
    operate(at, find(at, "selectbox", "候选电影的评分人数门槛"), "select", 50)
    user_id = int(cold_users[0])
    operate(at, find(at, "selectbox", "用户编号"), "select", user_id)
    for step in range(2):
        if step:
            operate(at, find(at, "radio", "推荐算法"), "set_value", "矩阵分解")
        click(at, "生成推荐")
        assert any(f"用户 {user_id} 没有评分，或评过分的电影都不在候选电影中" in text and "冷启动" in text
                   for text in texts(at, "warning"))
        shown = texts(at, "markdown")
        assert any(text.startswith(f"加权评分榜（门槛 m = {config.WEIGHTED_RANK_M}）") for text in shown)
        assert any(text.startswith("豆瓣 Top250 榜单") for text in shown)
        ranked, douban = table_with(at, "预测分"), table_with(at, "排名")
        assert len(ranked) == 10 and ranked["预测分"].is_monotonic_decreasing
        assert douban["排名"].tolist() == list(range(1, 11))


@needs_database
def test_similar_movies():
    at = open_page("pages/recommendation.py")
    box = find(at, "selectbox", "选择电影")
    assert box.options[0] == "Toy Story (1995)"  # 评分人数多的在前
    click(at, "查看相似电影")
    assert "与《Toy Story (1995)》最相似的 10 部电影" in texts(at, "markdown")
    result = table_with(at, "相似度")
    assert list(result.columns) == ["相似度", "片名", "年份", "类型", "中文片名"] and len(result) == 10
    assert "Toy Story (1995)" not in result["片名"].tolist()  # 结果不含这部电影本身
    assert result["相似度"].is_monotonic_decreasing and result["相似度"].between(0, 1).all()

    operate(at, find(at, "text_input", "搜索片名"), "input", "Matrix")
    operate(at, find(at, "selectbox", "选择电影"), "select", "Matrix, The (1999)")
    operate(at, find(at, "slider", "推荐数量 N", index=1), "set_value", 5)
    click(at, "查看相似电影")
    assert "与《Matrix, The (1999)》最相似的 5 部电影" in texts(at, "markdown") and len(table_with(at, "相似度")) == 5

    operate(at, find(at, "text_input", "搜索片名"), "input", "没有这部电影的片名xyz")
    assert "没有找到片名包含「没有这部电影的片名xyz」的电影。请换一个关键词。" in texts(at, "info")


@needs_database
def test_rate_movies_and_get_recommendations():
    at = open_page("pages/recommendation.py")
    def unscored():
        return [slider for slider in at.slider if slider.label.endswith("）") and slider.value == 0.0]

    assert len(unscored()) == 30  # 30 部热门电影可以打分，初始都是 0 分
    operate(at, unscored()[0], "set_value", 5.0)  # 每次操作之后页面重新运行，要重新取控件
    operate(at, unscored()[0], "set_value", 4.5)
    click(at, "获取推荐")
    assert any(text.startswith("你的评分") for text in texts(at, "markdown"))
    given, item_cf, factorization = (dataframe.value for dataframe in at.dataframe[-3:])
    assert given["评分"].tolist() == [5.0, 4.5]
    shown = texts(at, "markdown")
    assert "协同过滤的推荐" in shown and "矩阵分解的推荐" in shown
    for result in (item_cf, factorization):
        assert 1 <= len(result) <= 10 and not set(result["片名"]) & set(given["片名"])  # 不推荐已经评过分的电影


@needs_database
def test_retrain_models():
    at = open_page("pages/recommendation.py")
    click(at, "重新训练模型")
    assert any(text.startswith("重新训练完成：协同过滤") and "模型已保存" in text for text in texts(at, "success"))


# ---------- 模型评估：T13~T16 ----------
@pytest.fixture
def evaluation(monkeypatch):
    """打开模型评估页面。测试里不把结果写进 data/output/evaluation/。"""
    if not config.DB_PATH.exists():
        pytest.skip("需要先运行 scripts/build_database.py 生成数据库")
    monkeypatch.setattr(store, "save", lambda *args, **kwargs: None)
    at = open_page("pages/evaluation.py")
    if any("设置好参数后点击" in text for text in texts(at, "info")):
        pytest.skip("需要先运行 python scripts/run_evaluation.py 保存评估结果")
    return at


def test_evaluation_page_shows_saved_results(evaluation):
    at = evaluation
    assert [tab.label for tab in at.tabs] == ["评分预测对比", "Top-N 对比", "分类结果", "聚类结果"]
    saved = [text for text in texts(at, "success") if text.startswith("结果来自 run_evaluation.py 保存的数据。")]
    assert len(saved) == 4  # 四个页签都直接显示保存的结果
    assert any("满足验收标准 F7.1" in text for text in texts(at, "success"))
    assert any("277 部" in text for text in saved)  # 分类：2,269 部电影里有 277 部高分电影
    assert any("610 位用户都有簇标签" in text for text in saved)
    for dataframe in at.dataframe:  # 各张结果表的列名不能重复
        assert dataframe.value.columns.is_unique


def test_evaluation_page_recomputes(evaluation):
    at = evaluation
    operate(at, find(at, "slider", "推荐数量 N"), "set_value", 20)
    assert any("参数已经修改，点击按钮后按新参数重新计算。" in text for text in texts(at, "caption"))

    click(at, "重新训练并评估")
    assert any("评估完成，共耗时" in text for text in texts(at, "success"))
    table = at.dataframe[0].value
    assert table["方法"].tolist() == ["全局平均分", "用户平均分", "协同过滤", "矩阵分解"]
    assert any("满足验收标准 F7.1" in text for text in texts(at, "success"))

    click(at, "评估 Top-N 推荐")
    table = at.dataframe[1].value
    assert list(table.columns) == ["方法", "精确率", "召回率", "覆盖率"]
    assert table["方法"].tolist() == ["热门榜", "协同过滤", "矩阵分解"]
    assert table[["精确率", "召回率", "覆盖率"]].apply(lambda column: column.between(0, 1)).all().all()

    click(at, "开始评估")
    assert at.dataframe[2].value["模型"].tolist() == ["逻辑回归", "决策树", "随机森林"]
    click(at, "开始计算")
    assert any("轮廓系数最大的是 K = 2" in text for text in texts(at, "success"))
    assert "人数" in at.dataframe[3].value.columns and "评分最多的三个类型" in at.dataframe[3].value.columns


def test_evaluation_page_rejects_bad_cluster_range(evaluation):
    at = evaluation
    operate(at, find(at, "slider", "簇数范围的最大值"), "set_value", 2)
    operate(at, find(at, "slider", "簇数范围的最小值"), "set_value", 8)
    assert "簇数范围的最小值不能大于最大值。请调整后再计算。" in texts(at, "error")
