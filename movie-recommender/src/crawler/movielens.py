"""下载 MovieLens small 的两个 CSV 文件（成员 A）。"""
from pathlib import Path

import requests

from src import config
from src.crawler._http import CrawlError, get_with_retries

# 每个文件的第一行表头，用来检查下载到的内容是否完整
EXPECTED_HEADERS = {
    "ratings.csv": "userId,movieId,rating,timestamp",
    "movies.csv": "movieId,title,genres",
}


def _make_validator(name):
    def validate(resp):
        first_line = resp.content.split(b"\n", 1)[0].decode("utf-8-sig").strip()
        if first_line.replace(" ", "") != EXPECTED_HEADERS[name]:
            raise CrawlError(f"{name} 的表头不符合预期：{first_line[:80]!r}")

    return validate


def download(force=False, raw_dir=None, progress=None, session=None):
    """下载 ratings.csv 和 movies.csv。

    文件已存在且 force 为 False 时跳过下载。下载成功后先写临时文件，再改成正式文件名，
    避免中途失败留下不完整的文件。返回每个文件的状态列表。失败时抛出 CrawlError。
    """
    notify = progress or (lambda message: None)
    directory = Path(raw_dir) if raw_dir else config.MOVIELENS_RAW_DIR
    directory.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()

    entries = []
    for name, url in config.MOVIELENS_FILES.items():
        path = directory / name
        if path.exists() and not force:
            entries.append({"file": name, "status": "使用存档", "message": "文件已存在，跳过下载"})
            continue
        notify(f"正在下载 MovieLens 的 {name}……")
        resp = get_with_retries(
            url, config.MOVIELENS_HEADERS, validate=_make_validator(name), session=session, label=f"MovieLens {name}"
        )
        temp_path = directory / f"{name}.part"
        temp_path.write_bytes(resp.content)
        temp_path.replace(path)
        entries.append({"file": name, "status": "成功", "message": f"下载成功，{len(resp.content) / 1024:.0f} KB"})
    return entries
