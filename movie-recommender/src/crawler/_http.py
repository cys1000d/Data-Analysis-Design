"""带重试的网页请求，豆瓣爬虫和 MovieLens 下载共用。"""
import time

import requests

from src import config


class CrawlError(Exception):
    """请求或解析失败。"""


def get_with_retries(url, headers, validate=None, session=None, label=""):
    """请求一个地址，失败后按 5 秒、10 秒、20 秒的间隔重试，最多 3 次。

    validate 传入时，用返回的响应对象做内容校验，校验不通过也按失败处理。
    成功返回 requests 的响应对象，最终失败抛出 CrawlError。
    """
    session = session or requests.Session()
    delays = (0,) + tuple(config.RETRY_DELAYS)
    last_error = None
    for attempt, delay in enumerate(delays):
        if delay:
            time.sleep(delay)
        try:
            resp = session.get(url, headers=headers, timeout=config.REQUEST_TIMEOUT)
            resp.raise_for_status()
            if validate:
                validate(resp)
            return resp
        except (requests.RequestException, CrawlError, ValueError) as e:
            last_error = f"{type(e).__name__}: {e}"
    raise CrawlError(
        f"{label or url} 请求失败，已重试 {len(config.RETRY_DELAYS)} 次。最后一次的错误：{last_error}"
    )
