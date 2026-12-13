"""导出说明书用图（成员 B），基于 Matplotlib。

导出的图片是 PNG 格式、300 dpi，图中的文字用中文。
每个函数在传入的 ax 上画图，由 scripts/export_figures.py 负责排版和保存。
"""
import math
import warnings

import matplotlib
import numpy as np

matplotlib.use("Agg")  # 不打开窗口，直接把图存成文件
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from src import config  # noqa: E402

FONT_CANDIDATES = [
    config.DEFAULT_FONT, "Microsoft YaHei", "SimHei", "PingFang SC", "Hiragino Sans GB",
    "Noto Sans CJK SC", "Source Han Sans CN", "WenQuanYi Micro Hei", "SimSun",
]
PRIMARY = "#4C78A8"
LIGHT = "#AEC7E8"
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#9D755D", "#EECA3B"]
_font_ready = False


def setup_font():
    """设置中文字体，返回字体的名称。整个进程只需要调用一次。

    找不到中文字体时给出警告，这时图中的中文会显示成方框。
    """
    global _font_ready
    if _font_ready:
        return plt.rcParams["font.sans-serif"][0]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in FONT_CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name] + [f for f in plt.rcParams["font.sans-serif"] if f != name]
            plt.rcParams["axes.unicode_minus"] = False
            _font_ready = True
            return name
    warnings.warn("没有找到中文字体，图片里的中文会显示成方框。请安装微软雅黑、黑体或思源黑体。")
    return None


def new_figure(nrows=1, ncols=1, figsize=(8, 5), squeeze=True):
    """新建画布和子图。"""
    return plt.subplots(nrows, ncols, figsize=figsize, squeeze=squeeze)


def _title(ax, title, x_title, y_title):
    ax.set_title(title, fontsize=13, loc="left")
    ax.set_xlabel(x_title)
    ax.set_ylabel(y_title)
    ax.grid(axis="y", alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _legend(ax, show):
    if show:
        ax.legend(frameon=False)


def bar(ax, df, x, y, title, x_title, y_title, color=None, horizontal=False, value_format="{:.2f}"):
    """柱状图或条形图，用法与 plotly_charts.bar_chart 一致。

    color 传入时按这一列分组；horizontal 为 True 时画成横向的条形图，数值最大的在最上面。
    """
    if horizontal:
        df = df.sort_values([y, x], ascending=[True, True], kind="stable")
    groups = [(None, df)] if color is None else list(df.groupby(color, sort=False))
    labels = list(dict.fromkeys(df[x]))  # 横轴的取值，按出现的顺序
    width = 0.8 / len(groups)
    for index, (name, part) in enumerate(groups):
        offset = -0.4 + width / 2 + index * width
        positions = [labels.index(value) + offset for value in part[x]]
        color_hex = PALETTE[index % len(PALETTE)]
        label = str(name) if name is not None else y
        if horizontal:
            bars = ax.barh(positions, part[y], height=width * 0.92, color=color_hex, label=label)
        else:
            bars = ax.bar(positions, part[y], width=width * 0.92, color=color_hex, label=label)
        if len(labels) <= 25:
            ax.bar_label(bars, [value_format.format(value) for value in part[y]], padding=2, fontsize=8)
    ticks = range(len(labels))
    tick_labels = [str(value) for value in labels]
    if horizontal:
        ax.set_yticks(ticks, tick_labels, fontsize=9)
        ax.set_xlim(0, float(df[y].max()) * 1.18 if len(df) else 1)
        x_title, y_title = y_title, x_title
    else:
        ax.set_xticks(ticks, tick_labels, fontsize=9)
        ax.set_ylim(0, float(df[y].max()) * 1.18 if len(df) else 1)
    _title(ax, title, x_title, y_title)
    if horizontal:
        ax.grid(axis="x", alpha=0.3)
        ax.grid(axis="y", alpha=0)
    _legend(ax, color is not None)


def line(ax, df, x, y, title, x_title, y_title, color=None, markers=True):
    """折线图。color 传入时每个分组一条线。markers 为 False 时不画数据点，适合点很多的折线。"""
    groups = [(None, df)] if color is None else list(df.groupby(color, sort=False))
    for index, (name, part) in enumerate(groups):
        ax.plot(part[x], part[y], marker="o" if markers else None, markersize=4, linewidth=1.8,
                color=PALETTE[index % len(PALETTE)], label=str(name) if name is not None else y)
    _title(ax, title, x_title, y_title)
    ax.grid(axis="x", alpha=0.3)
    _legend(ax, color is not None)


def pie(ax, df, labels, values, title):
    """饼图。"""
    colors = PALETTE * ((len(df) // len(PALETTE)) + 1)
    ax.pie(df[values], labels=None, colors=colors[: len(df)], autopct="%1.1f%%", startangle=90,
           counterclock=False, pctdistance=0.75, wedgeprops=dict(edgecolor="white"))
    ax.legend(df[labels], loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9)
    ax.set_title(title, fontsize=13, loc="left")
    ax.axis("equal")


def scatter(ax, df, x, y, title, x_title, y_title, log_x=False):
    """散点图。log_x 为 True 时横轴取对数。"""
    ax.scatter(df[x], df[y], s=10, alpha=0.4, color=PRIMARY, edgecolors="none")
    if log_x:
        ax.set_xscale("log")
    _title(ax, title, x_title, y_title)
    ax.grid(axis="x", alpha=0.3)


def hist(ax, values, title, x_title, y_title="数量", bin_size=1):
    """直方图。bin_size 是每一组的宽度。"""
    values = [v for v in values if v == v]
    if not values:
        _title(ax, title, x_title, y_title)
        return
    low, high = min(values), max(values)
    start = math.floor(low / bin_size) * bin_size
    bins = [start + i * bin_size for i in range(int((high - start) / bin_size) + 2)]
    ax.hist(values, bins=bins, color=PRIMARY, edgecolor="white")
    _title(ax, title, x_title, y_title)
    ax.grid(axis="x", alpha=0.3)


def heatmap(ax, matrix, title, x_title, y_title, value_format=".2f", cmap="YlGnBu", colorbar=""):
    """热力图。matrix 是 DataFrame：行是纵轴的标签，列是横轴的标签。colorbar 是色条的名称，留空就不画色条。"""
    image = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap=cmap)
    ax.set_xticks(range(matrix.shape[1]), [str(c) for c in matrix.columns], fontsize=9)
    ax.set_yticks(range(matrix.shape[0]), [str(i) for i in matrix.index], fontsize=9)
    values = matrix.to_numpy(dtype=float)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = values[row, column]
            if value == value:
                color = "white" if value > values.min() + 0.6 * (values.max() - values.min()) else "black"
                ax.text(column, row, format(value, value_format), ha="center", va="center", fontsize=8, color=color)
    ax.set_title(title, fontsize=13, loc="left")
    ax.set_xlabel(x_title)
    ax.set_ylabel(y_title)
    if colorbar:
        ax.figure.colorbar(image, ax=ax, fraction=0.03, pad=0.02).set_label(colorbar)
    for spine in ax.spines.values():
        spine.set_visible(False)


def bar_line(ax, df, x, bar, line, title, x_title, bar_title, line_title, max_ticks=12):
    """柱状图和折线图的组合：柱子画在左轴，折线画在右轴。"""
    ax.bar(df[x], df[bar], color=LIGHT, label=bar_title)
    ax.set_title(title, fontsize=13, loc="left")
    ax.set_xlabel(x_title)
    ax.set_ylabel(bar_title)
    ax.grid(axis="y", alpha=0.3)
    ax.locator_params(axis="x", nbins=max_ticks)
    second = ax.twinx()
    ax.plot(df[x], df[line], marker="o", markersize=3, linewidth=1.5, color=PRIMARY, label=line_title)
    second.set_ylabel(line_title)
    low, high = float(df[line].min()), float(df[line].max())
    margin = max(0.05, (high - low) * 0.15)
    second.set_ylim(max(0.0, low - margin), high + margin)  # 上下限一起设，否则右轴的方向可能反过来
    for side in ("top",):
        ax.spines[side].set_visible(False)
        second.spines[side].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    second_handles, second_labels = second.get_legend_handles_labels()
    ax.legend(handles + second_handles, labels + second_labels, frameon=False, loc="upper left", fontsize=9)


def scatter_groups(ax, df, x, y, group, title, x_title, y_title):
    """散点图，按 group 列分组，每组一种颜色。"""
    for index, (name, part) in enumerate(df.groupby(group, sort=False)):
        ax.scatter(part[x], part[y], s=8, alpha=0.6, color=PALETTE[index % len(PALETTE)], label=str(name))
    _title(ax, title, x_title, y_title)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(frameon=False, fontsize=9, markerscale=2.5)


def confusion(ax, cm, title, labels=("非高分", "高分")):
    """混淆矩阵。cm 的行是实际的类别，列是预测的类别。"""
    cm = np.asarray(cm)
    ax.imshow(cm, cmap="Blues", vmin=0)
    limit = cm.max() if cm.max() else 1
    for row in range(2):
        for column in range(2):
            color = "white" if cm[row, column] > 0.6 * limit else "black"
            ax.text(column, row, str(cm[row, column]), ha="center", va="center", fontsize=14, color=color)
    ax.set_xticks([0, 1], [f"预测为{label}" for label in labels])
    ax.set_yticks([0, 1], [f"实际为{label}" for label in labels])
    ax.set_title(title, fontsize=13, loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)


def roc(ax, roc_dict, auc_dict=None, title="ROC 曲线"):
    """ROC 曲线。roc_dict 是 {模型名: DataFrame[fpr, tpr]}，auc_dict 是 {模型名: 曲线下面积}。"""
    auc_dict = auc_dict or {}
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", label="随机猜测")
    for index, (name, curve) in enumerate(roc_dict.items()):
        label = f"{name}（AUC = {auc_dict[name]:.3f}）" if name in auc_dict else name
        ax.plot(curve["fpr"], curve["tpr"], color=PALETTE[index % len(PALETTE)], linewidth=2, label=label)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    _title(ax, title, "假正率", "真正率")
    ax.legend(frameon=False, fontsize=9, loc="lower right")


def save(fig, name, dpi=300):
    """把画布保存成 PNG，返回文件路径。文件放在 data/output/figures/。"""
    directory = config.FIGURES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
