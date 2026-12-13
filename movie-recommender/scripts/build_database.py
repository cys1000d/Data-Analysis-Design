"""一键初始化：采集、清洗、入库、质量报告（成员 A）。

用法（在项目目录 movie-recommender/ 下运行）：
    python scripts/build_database.py                   # 存档已存在时不联网
    python scripts/build_database.py --force-douban    # 强制重新爬取豆瓣 Top250
    python scripts/build_database.py --force-movielens # 强制重新下载 MovieLens

运行成功后生成 data/movie.db。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data.pipeline import PipelineError, run_pipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="采集数据、清洗并写入 SQLite 数据库")
    parser.add_argument("--force-douban", action="store_true", help="忽略存档，强制重新爬取豆瓣 Top250")
    parser.add_argument("--force-movielens", action="store_true", help="重新下载 MovieLens 的两个 CSV 文件")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 下通过管道输出时避免中文乱码

    print(f"数据库文件：{config.DB_PATH}")
    try:
        summary = run_pipeline(
            force_douban=args.force_douban,
            force_movielens=args.force_movielens,
            progress=lambda message: print(f"  {message}"),
        )
    except PipelineError as e:
        print(f"\n初始化失败：{e}")
        sys.exit(1)

    print("\n==== 本次运行的日志 ====")
    for row in summary["logs"].itertuples(index=False):
        print(f"[{row.status}] {row.step}：{row.message}")

    if summary["douban_pages"]:
        print("\n==== 豆瓣 Top250 各页的情况 ====")
        for page in summary["douban_pages"]:
            print(f"第 {page['page']:>2} 页  {page['status']}  {page['message']}")

    print("\n==== 数据质量报告 ====")
    print(summary["quality"].to_string(index=False))
    print()
    for row in summary["notes"].itertuples(index=False):
        print(f"{row.item}：{row.value}")
    print(f"\n完成，用时 {summary['seconds']:.1f} 秒。{summary['message']}")
    if summary["douban_status"] == "使用存档":
        print("提示：本次有页面未能联网抓取，已改用本地存档数据。")


if __name__ == "__main__":
    main()
