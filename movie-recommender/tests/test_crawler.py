"""豆瓣爬虫的测试：解析存档网页、每页条数校验、断网时使用存档、单页失败时改用存档、重试间隔。"""
from pathlib import Path

import pytest
import requests

from src import config
from src.crawler import douban, movielens
from src.crawler import _http


class OfflineSession:
    """模拟断网：任何请求都抛出连接错误。"""

    def __init__(self):
        self.calls = 0

    def get(self, *args, **kwargs):
        self.calls += 1
        raise requests.ConnectionError("模拟断网")


def _archives_exist():
    return all(douban.archive_path(index).exists() for index in range(config.DOUBAN_PAGE_COUNT))


def _no_sleep(monkeypatch):
    monkeypatch.setattr(_http.time, "sleep", lambda seconds: None)


def test_archives_exist():
    """T01：data/raw/douban/ 下有 10 个网页文件。"""
    if not _archives_exist():
        pytest.skip("没有豆瓣存档，请先运行 python scripts/build_database.py")
    files = sorted(path.name for path in config.DOUBAN_RAW_DIR.glob("*.html"))
    assert len(files) == 10


def test_parse_archives():
    """T01：存档的 10 页共解析出 250 条记录，排名 1~250 没有重复，关键字段没有缺失。"""
    if not _archives_exist():
        pytest.skip("没有豆瓣存档")
    records = []
    for index in range(config.DOUBAN_PAGE_COUNT):
        records.extend(douban.parse_page(douban.archive_path(index).read_text(encoding="utf-8")))
    assert len(records) == config.DOUBAN_PAGE_COUNT * config.DOUBAN_PAGE_SIZE
    ranks = sorted(int(record["rank"]) for record in records)
    assert ranks == list(range(1, 251))
    assert len({record["douban_id"] for record in records}) == 250
    for record in records:
        for field in ("title", "rating", "votes", "year", "country", "genres_zh", "cover_url"):
            assert record[field], f"第 {record['rank']} 条缺少 {field}"


def test_parse_page_rejects_wrong_count():
    """每页解析后检查条数是否为 25，不是则视为失败。"""
    with pytest.raises(_http.CrawlError):
        douban.parse_page("<html><body></body></html>")


def test_crawl_uses_archive_when_offline(monkeypatch):
    """T02：断网状态下再运行，不报错，不联网，每一页都记为使用存档。"""
    if not _archives_exist():
        pytest.skip("没有豆瓣存档")
    _no_sleep(monkeypatch)
    session = OfflineSession()
    result = douban.crawl(force=False, session=session)
    assert len(result["records"]) == 250
    assert session.calls == 0
    assert all(page["status"] == "使用存档" for page in result["pages"])


def test_crawl_falls_back_to_archive_when_page_fails(monkeypatch):
    """强制重新爬取但请求失败时，停止爬取并改用存档，不再继续联网。"""
    if not _archives_exist():
        pytest.skip("没有豆瓣存档")
    _no_sleep(monkeypatch)
    session = OfflineSession()
    result = douban.crawl(force=True, session=session)
    fallback_pages = [page for page in result["pages"] if page["fallback"]]
    assert fallback_pages[0]["page"] == 1
    assert len(result["records"]) == 250
    assert session.calls == 1 + len(config.RETRY_DELAYS)  # 第 1 页请求 4 次（1 次 + 3 次重试）


def test_crawl_raises_without_archive_and_network(tmp_path, monkeypatch):
    """既没有存档又断网时，明确报错，而不是悄悄生成不完整的数据。"""
    _no_sleep(monkeypatch)
    with pytest.raises(_http.CrawlError):
        douban.crawl(force=False, raw_dir=tmp_path, session=OfflineSession())


def test_retry_delays(monkeypatch):
    """单页失败最多重试 3 次，间隔 5 秒、10 秒、20 秒。"""
    sleeps = []
    monkeypatch.setattr(_http.time, "sleep", lambda seconds: sleeps.append(seconds))
    with pytest.raises(_http.CrawlError) as info:
        _http.get_with_retries("http://example.invalid", {}, session=OfflineSession(), label="测试")
    assert sleeps == [5, 10, 20]
    assert "已重试 3 次" in str(info.value)


def test_request_headers_and_timeout(monkeypatch):
    """请求头带桌面浏览器的 User-Agent 和 Accept-Language，超时 10 秒。"""
    captured = {}

    class RecordingSession:
        def get(self, url, headers, timeout):
            captured.update(url=url, headers=headers, timeout=timeout)

            class Response:
                status_code = 200

                def raise_for_status(self):
                    return None

            return Response()

    _http.get_with_retries("http://example.invalid", config.DOUBAN_HEADERS, session=RecordingSession())
    assert captured["headers"]["Accept-Language"] == "zh-CN,zh;q=0.9"
    assert "Mozilla/5.0" in captured["headers"]["User-Agent"]
    assert captured["timeout"] == config.REQUEST_TIMEOUT
    assert config.REQUEST_INTERVAL >= 2


def test_movielens_download_skips_existing_files(tmp_path):
    """F1.4：文件已存在则跳过下载。"""
    (tmp_path / "ratings.csv").write_text("userId,movieId,rating,timestamp\n", encoding="utf-8")
    (tmp_path / "movies.csv").write_text("movieId,title,genres\n", encoding="utf-8")
    entries = movielens.download(force=False, raw_dir=tmp_path, session=OfflineSession())
    assert [entry["status"] for entry in entries] == ["使用存档", "使用存档"]


def test_movielens_download_writes_files(tmp_path):
    """下载成功后写入两个 CSV 文件，内容原样保存。"""
    class FakeSession:
        def get(self, url, headers, timeout):
            class Response:
                def __init__(self, content):
                    self.content = content

                def raise_for_status(self):
                    return None

            body = b"userId,movieId,rating,timestamp\n1,1,5.0,1\n" if url.endswith("ratings.csv") else b"movieId,title,genres\n1,A (2000),Comedy\n"
            return Response(body)

    entries = movielens.download(force=True, raw_dir=tmp_path, session=FakeSession())
    assert [entry["status"] for entry in entries] == ["成功", "成功"]
    assert (tmp_path / "ratings.csv").read_bytes().startswith(b"userId,movieId")
    assert (tmp_path / "movies.csv").exists()
