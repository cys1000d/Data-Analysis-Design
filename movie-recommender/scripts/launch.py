"""启动系统（两人共同负责）。双击"启动系统.bat"后调用这个脚本。

依次做三件事：检查依赖、检查数据库、启动界面。
启动逻辑用 Python 写，而不是写在 .bat 里：cmd 解析含中文的批处理文件容易出编码问题。
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MODULES = ["streamlit", "pandas", "numpy", "sklearn", "scipy", "requests", "bs4", "openpyxl", "plotly", "matplotlib"]
DB_FILE = ROOT / "data" / "movie.db"
APP_URL = "http://localhost:8501"


def say(text=""):
    """输出一行提示，并且立刻显示出来（输出被重定向时也不积压）。"""
    print(text, flush=True)


def missing_modules():
    """还没有安装的依赖。"""
    import importlib.util

    return [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]


def ensure_streamlit_credentials():
    """Streamlit 第一次运行时会要求填写邮箱。先写一个邮箱为空的配置文件，跳过这一步。"""
    folder = Path.home() / ".streamlit"
    file = folder / "credentials.toml"
    if not file.exists():
        folder.mkdir(parents=True, exist_ok=True)
        file.write_text('[general]\nemail = ""\n', encoding="utf-8")


def run(script):
    """运行项目里的一个脚本，返回退出码。"""
    return subprocess.call([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT)


def main():
    say("============================================")
    say("   电影数据分析与推荐系统")
    say("============================================")
    say()

    say("[1/3] 检查依赖……")
    missing = missing_modules()
    if not missing:
        say("      依赖齐全。")
    else:
        say("      还没有安装这些依赖：" + "、".join(missing))
        say("      正在安装，请稍候……")
        command = [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]
        if subprocess.call(command, cwd=ROOT) != 0:
            say()
            say("依赖安装失败。请检查网络连接，或手动运行：pip install -r requirements.txt")
            return 1

    say("[2/3] 检查数据库……")
    if DB_FILE.exists():
        say("      数据库已经存在。需要重新采集数据时，在界面的「数据管理」页面点击「更新数据」。")
    else:
        say("      还没有数据库 data/movie.db，现在开始初始化。")
        say("      首次运行需要联网采集数据，大约 1 分钟，请不要关闭窗口……")
        if run("build_database.py") != 0:
            say()
            say("初始化失败。请看上面的提示，或手动运行：python scripts/build_database.py")
            return 1

    say("[3/3] 启动界面……")
    ensure_streamlit_credentials()
    say(f"      启动后浏览器会自动打开 {APP_URL}。如果没有自动打开，请手动访问这个地址。")
    say("      使用期间请不要关闭这个窗口，关闭这个窗口即退出系统。")
    say()
    return subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py"], cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
