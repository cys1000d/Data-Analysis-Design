"""pytest 的公共设置：把项目根目录加入模块搜索路径，并提供从数据库读取的数据。

数据库不存在时，依赖数据库的测试会跳过，并提示先运行 scripts/build_database.py。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import access  # noqa: E402


@pytest.fixture(scope="session")
def db_ready():
    if not access.exists():
        pytest.skip("数据库不存在或没有数据，请先运行 python scripts/build_database.py")
    return True


@pytest.fixture(scope="session")
def ratings(db_ready):
    return access.get_ratings()


@pytest.fixture(scope="session")
def movies(db_ready):
    return access.get_movies()


@pytest.fixture(scope="session")
def genres(db_ready):
    return access.get_movie_genres()


@pytest.fixture(scope="session")
def douban(db_ready):
    return access.get_douban_movies()
