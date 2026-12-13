"""豆瓣 Top250 爬虫（成员 A）。

爬取规则见需求和开发文档 4.1 节：
- 请求头带桌面浏览器的 User-Agent 和 Accept-Language；
- 单次请求超时 10 秒，两次请求间隔不少于 2 秒；
- 单页失败最多重试 3 次，间隔 5 秒、10 秒、20 秒；
- 每页解析后检查条数是否为 25，不是则视为失败；
- 每个页面抓到后先存入 data/raw/douban/，再次运行时存档存在就不爬取；
- 某一页最终失败时停止爬取，改用最近一次的存档。
不使用代理，不模拟登录，不绕过网站的限制。

这里只负责取到网页上的文字。年份、评价人数、国家等字段的整理规则在 src/data/cleaning.py。
"""
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from src import config
from src.crawler._http import CrawlError, get_with_retries

SUBJECT_RE = re.compile(r"subject/(\d+)")
YEAR_PART_RE = re.compile(r"^\d{4}")


def page_url(index):
    """第 index 页（从 0 开始）的地址。"""
    return f"{config.DOUBAN_TOP250_URL}?start={index * config.DOUBAN_PAGE_SIZE}"


def archive_path(index, raw_dir=None):
    """第 index 页的存档文件路径。"""
    directory = Path(raw_dir) if raw_dir else config.DOUBAN_RAW_DIR
    return directory / f"top250_{index * config.DOUBAN_PAGE_SIZE:03d}.html"


def _clean(text):
    """压缩空白，并把网页里的不换行空格换成普通空格。"""
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def _line_segments(paragraph):
    """把 <p> 里的文字按 <br/> 分成几段。"""
    segments, buffer = [], []
    for child in paragraph.children:
        if getattr(child, "name", None) == "br":
            segments.append("".join(buffer))
            buffer = []
        else:
            buffer.append(child if isinstance(child, str) else child.get_text())
    segments.append("".join(buffer))
    return [_clean(segment) for segment in segments]


def parse_item(item):
    """解析一部电影。返回字典，各字段的值都是网页上的原始文字。"""
    rank_el = item.select_one("div.pic em")
    link_el = item.select_one("div.pic a[href]")
    if rank_el is None or link_el is None:
        raise CrawlError("页面结构不符合预期：找不到排名或详情链接")
    id_match = SUBJECT_RE.search(link_el.get("href", ""))
    if not id_match:
        raise CrawlError("页面结构不符合预期：详情链接里没有条目编号")

    titles = item.select("div.hd span.title")
    other_el = item.select_one("span.other")
    if not titles:
        raise CrawlError("页面结构不符合预期：找不到片名")

    # 信息行分两段：第一段是导演和主演，第二段是"年份 / 国家 / 类型"
    # 年份可能不止一个，并且带地区后缀，如 1961(中国大陆) / 1978(中国大陆)
    paragraphs = item.select("div.bd p")
    segments = _line_segments(paragraphs[0]) if paragraphs else []
    parts = []
    if len(segments) > 1:
        parts = [part.replace("[可播放]", "").strip() for part in segments[1].split("/")]
    year_parts = [part for part in parts if YEAR_PART_RE.match(part)]
    rest = parts[parts.index(year_parts[-1]) + 1:] if year_parts else []

    rating_el = item.select_one("span.rating_num")
    votes = ""
    if rating_el is not None:
        for span in rating_el.find_next_siblings("span"):
            if "人评价" in span.get_text():
                votes = _clean(span.get_text())
                break
    quote_el = item.select_one("p.quote span")
    img_el = item.select_one("div.pic img")

    return {
        "rank": _clean(rank_el.get_text()),
        "douban_id": id_match.group(1),
        "title": _clean(titles[0].get_text()),
        "original_title": _clean(titles[1].get_text()).lstrip("/").strip() if len(titles) > 1 else "",
        "alt_title": _clean(other_el.get_text()).lstrip("/").strip() if other_el else "",
        "people": segments[0] if segments else "",
        "year": " / ".join(year_parts),
        "country": rest[0] if rest else "",
        "genres_zh": " ".join(rest[1:]),
        "rating": _clean(rating_el.get_text()) if rating_el else "",
        "votes": votes,
        "quote": _clean(quote_el.get_text()) if quote_el else "",
        "cover_url": img_el.get("src", "") if img_el else "",
    }


def parse_page(html):
    """解析一页，返回电影记录的列表。条数不是 25 时抛出 CrawlError。"""
    items = BeautifulSoup(html, "html.parser").select("div.item")
    if len(items) != config.DOUBAN_PAGE_SIZE:
        raise CrawlError(f"解析出 {len(items)} 条电影，预期 {config.DOUBAN_PAGE_SIZE} 条")
    return [parse_item(item) for item in items]


def fetch_page(index, session=None):
    """在线爬取一页，返回网页文本。"""
    resp = get_with_retries(
        page_url(index),
        config.DOUBAN_HEADERS,
        validate=lambda r: parse_page(r.text),
        session=session,
        label=f"豆瓣 Top250 第 {index + 1} 页",
    )
    return resp.text


def crawl(force=False, raw_dir=None, progress=None, session=None):
    """爬取全部 10 页。

    force 为 False 时，已有存档的页面直接读存档，不联网。
    某一页最终失败时停止爬取，这一页和后面的页面都改用存档。
    返回 {"records": 记录列表, "pages": 每页的状态}。
    """
    notify = progress or (lambda message: None)
    page_files = [archive_path(i, raw_dir) for i in range(config.DOUBAN_PAGE_COUNT)]
    page_files[0].parent.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()

    records, pages = [], []
    stopped = False  # 前面有页面最终失败，后面的页面不再联网
    last_request_end = None  # 上一次请求结束的时刻，用来保证两次请求的间隔
    for index, path in enumerate(page_files):
        page = index + 1
        entry = {"page": page, "start": index * config.DOUBAN_PAGE_SIZE, "status": "", "message": "", "fallback": False}
        use_archive = path.exists() and (stopped or not force)
        if stopped and not path.exists():
            raise CrawlError(f"第 {page} 页没有存档可用，前面的页面抓取失败后已停止爬取")
        if use_archive:
            html = path.read_text(encoding="utf-8")
            entry["status"] = "使用存档"
            entry["message"] = "前面的页面抓取失败，已停止爬取，改用存档" if stopped else "存档已存在，未联网爬取"
        else:
            if last_request_end is not None:
                wait = config.REQUEST_INTERVAL - (time.monotonic() - last_request_end)
                if wait > 0:
                    time.sleep(wait)
            notify(f"正在爬取豆瓣 Top250 第 {page}/{config.DOUBAN_PAGE_COUNT} 页……")
            try:
                html = fetch_page(index, session=session)
            except CrawlError as e:
                last_request_end = time.monotonic()
                if path.exists():
                    html = path.read_text(encoding="utf-8")
                    entry.update(status="使用存档", message=f"抓取失败，已改用存档。{e}", fallback=True)
                    stopped = True
                else:
                    raise CrawlError(f"第 {page} 页抓取失败，并且没有存档可用。{e}") from e
            else:
                last_request_end = time.monotonic()
                path.write_text(html, encoding="utf-8")
                entry.update(status="成功", message="抓取成功，解析出 25 条")
        records.extend(parse_page(html))
        pages.append(entry)

    expected = config.DOUBAN_PAGE_COUNT * config.DOUBAN_PAGE_SIZE
    ranks = [int(record["rank"]) for record in records]
    if len(records) != expected or sorted(ranks) != list(range(1, expected + 1)):
        raise CrawlError(f"共解析出 {len(records)} 条记录，排名不是完整的 1~{expected}")
    return {"records": records, "pages": pages}
