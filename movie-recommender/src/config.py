"""路径和默认参数。

整个项目的文件路径、爬虫参数和算法默认值都集中在这里，其他模块只读取、不修改。
"""
from pathlib import Path

# ---------- 文件路径 ----------
ROOT = Path(__file__).resolve().parents[1]  # 项目根目录 movie-recommender/
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # 原始数据存档
DOUBAN_RAW_DIR = RAW_DIR / "douban"
MOVIELENS_RAW_DIR = RAW_DIR / "movielens"
RATINGS_FILE = MOVIELENS_RAW_DIR / "ratings.csv"
MOVIES_FILE = MOVIELENS_RAW_DIR / "movies.csv"
DB_PATH = DATA_DIR / "movie.db"
OUTPUT_DIR = DATA_DIR / "output"
MODELS_DIR = OUTPUT_DIR / "models"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"
FIGURES_DIR = OUTPUT_DIR / "figures"
EXPORTS_DIR = OUTPUT_DIR / "exports"

# ---------- 豆瓣 Top250 爬虫 ----------
DOUBAN_TOP250_URL = "https://movie.douban.com/top250"
DOUBAN_PAGE_SIZE = 25  # 每页的电影数
DOUBAN_PAGE_COUNT = 10  # 页数
DOUBAN_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}
REQUEST_TIMEOUT = 10  # 单次请求超时，秒
REQUEST_INTERVAL = 2.0  # 两次请求的最短间隔，秒
RETRY_DELAYS = (5, 10, 20)  # 单页失败后的重试间隔，秒

# ---------- MovieLens small 的下载地址 ----------
MOVIELENS_FILES = {
    "ratings.csv": "https://raw.githubusercontent.com/topspinj/recommender-tutorial/master/data/ratings.csv",
    "movies.csv": "https://raw.githubusercontent.com/topspinj/recommender-tutorial/master/data/movies.csv",
}
MOVIELENS_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# ---------- 类型中英文对照表（附录 B） ----------
# (英文代码, 中文名称, MovieLens 是否有)。Film-Noir 和 IMAX 只在 MovieLens 中出现，
# 豆瓣榜单上没有对应的中文名称，这里给出通用的中文叫法，供界面显示。
GENRE_DICT = [
    ("Action", "动作", 1),
    ("Adventure", "冒险", 1),
    ("Animation", "动画", 1),
    ("Children", "儿童", 1),
    ("Comedy", "喜剧", 1),
    ("Crime", "犯罪", 1),
    ("Documentary", "纪录片", 1),
    ("Drama", "剧情", 1),
    ("Fantasy", "奇幻", 1),
    ("Horror", "恐怖", 1),
    ("Musical", "歌舞", 1),
    ("Mystery", "悬疑", 1),
    ("Romance", "爱情", 1),
    ("Sci-Fi", "科幻", 1),
    ("Thriller", "惊悚", 1),
    ("War", "战争", 1),
    ("Western", "西部", 1),
    ("Family", "家庭", 0),
    ("Biography", "传记", 0),
    ("History", "历史", 0),
    ("LGBT", "同性", 0),
    ("Music", "音乐", 0),
    ("Costume", "古装", 0),
    ("Wuxia", "武侠", 0),
    ("Erotica", "情色", 0),
    ("Disaster", "灾难", 0),
    ("Sport", "运动", 0),
    ("Film-Noir", "黑色电影", 1),
    ("IMAX", "IMAX", 1),
]
NO_GENRE = "(no genres listed)"  # MovieLens 中没有标注类型的写法

# ---------- 通用 ----------
RANDOM_SEED = 42
DEFAULT_FONT = "Microsoft YaHei"  # 图中的中文默认字体（Windows）

# ---------- 推荐算法的默认参数 ----------
MIN_RATINGS = 10  # 候选电影的评分人数门槛
CF_K = 20  # 预测评分时用到的相似电影数
CF_CENTERED = False  # 协同过滤的相似度是否先去掉用户平均分。False 是文档 5.2.2 节的公式，见 src/models/item_cf.py
TOP_N = 10  # 推荐数量
WEIGHTED_RANK_M = 50  # 加权评分榜的最少评分人数门槛

# 矩阵分解
MF_FACTORS = 20  # 隐向量维数
MF_LR = 0.01  # 学习率
MF_REG = 0.1  # 正则系数。文档最初的默认值是 0.05，在验证集上调试后改为 0.10，见需求和开发文档 5.2.3 节
MF_EPOCHS = 50  # 迭代轮数
MF_BATCH_SIZE = 64  # 每批同时更新的评分条数，见 src/models/mf.py 的说明

# ---------- 高分电影识别 ----------
HIGH_RATING_THRESHOLD = 4.0  # 平均评分不低于这个值记为高分电影
CLASS_MIN_VOTES = 10  # 进入样本的最少评分人数
CLASS_TEST_SIZE = 0.25  # 测试集比例

# ---------- 用户聚类 ----------
CLUSTER_K_MIN = 2
CLUSTER_K_MAX = 10

# ---------- 评估 ----------
RATING_TEST_SIZE = 0.2  # 评分预测评估的测试集比例
TOPN_HOLDOUT = 10  # Top-N 评估时每位用户留出的评分条数
LIKED_RATING = 4.0  # 评分不低于这个值记为"用户喜欢"
