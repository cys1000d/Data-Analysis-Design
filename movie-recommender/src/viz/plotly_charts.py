"""界面里的图表（成员 B），基于 Plotly。

每个函数返回 plotly 的 Figure，界面上用 st.plotly_chart 显示。
图表都有标题、坐标轴名称和图例，鼠标悬停显示数值。
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# 浏览器里用的字体。依次尝试，Windows 上是微软雅黑，Mac 上是苹方
FONT_FAMILY = "Microsoft YaHei, PingFang SC, Hiragino Sans GB, SimHei, Noto Sans CJK SC, sans-serif"
PRIMARY = "#4C78A8"
LIGHT = "#AEC7E8"
PALETTE = px.colors.qualitative.Safe
TEMPLATE = "plotly_white"


def _layout(title, x_title, y_title, height=420, legend_title=None, x_tick_format=None, y_tick_format=None):
    return dict(
        template=TEMPLATE,
        title=dict(text=title, x=0, xanchor="left", font=dict(size=16)),
        xaxis_title=x_title,
        yaxis_title=y_title,
        font=dict(family=FONT_FAMILY, size=13),
        height=height,
        margin=dict(l=64, r=24, t=64, b=56),
        hovermode="closest",
        legend=dict(title=dict(text=legend_title)) if legend_title else dict(orientation="h", yanchor="bottom", y=1.02),
        xaxis=dict(tickformat=x_tick_format) if x_tick_format else {},
        yaxis=dict(tickformat=y_tick_format) if y_tick_format else {},
    )


def _series(df, color):
    """按 color 列拆成几个系列，返回 (名称, 子表, 颜色) 的列表。"""
    if color is None:
        return [(None, df, PRIMARY)]
    return [
        (str(name), part, PALETTE[index % len(PALETTE)])
        for index, (name, part) in enumerate(df.groupby(color, sort=False))
    ]


def _hover(part, y, value_format, hover_columns, horizontal, x_title, y_title):
    """生成悬停提示：分类名、数值，以及调用方指定的其他列。"""
    name, value = ("%{y}", "%{x}") if horizontal else ("%{x}", "%{y}")
    value_title = x_title if horizontal else y_title
    template = f"{name}<br>{value_title}：%{{x:{value_format}}}" if horizontal else f"{name}<br>{value_title}：%{{y:{value_format}}}"
    for index, (_, label, column_format) in enumerate(hover_columns):
        template += f"<br>{label}：%{{customdata[{index}]:{column_format}}}"
    return template + "<extra></extra>"


def bar_chart(
    df, x, y, title, x_title, y_title, color=None, horizontal=False, barmode="group", height=420,
    text_format=None, x_tick_format=None, y_tick_format=None, hover_columns=(), value_format=",",
):
    """柱状图或条形图。

    df[x] 是横轴，df[y] 是纵轴；color 传入时按这一列分组，每组一个系列。
    horizontal 为 True 时画成横向的条形图，数值最大的在最上面。
    hover_columns 是 [(列名, 显示名称, 格式)]，悬停时一并显示这些列。
    """
    fig = go.Figure()
    if horizontal:
        df = df.sort_values([y, x], ascending=[True, True], kind="stable")
    columns = [column for column, _, _ in hover_columns]
    for name, part, color_hex in _series(df, color):
        fig.add_trace(
            go.Bar(
                x=part[y] if horizontal else part[x],
                y=part[x] if horizontal else part[y],
                orientation="h" if horizontal else "v",
                name=name if name is not None else y,
                marker_color=color_hex,
                text=[text_format.format(value) for value in part[y]] if text_format else None,
                textposition="outside",
                textfont=dict(size=11),
                customdata=part[columns].to_numpy() if columns else None,
                hovertemplate=_hover(part, y, value_format, hover_columns, horizontal, x_title, y_title),
            )
        )
    if horizontal:
        x_title, y_title = y_title, x_title
        x_tick_format, y_tick_format = y_tick_format, x_tick_format
    layout = _layout(title, x_title, y_title, height, legend_title=color, x_tick_format=x_tick_format, y_tick_format=y_tick_format)
    fig.update_layout(**layout, barmode=barmode)
    values = pd.to_numeric(df[y], errors="coerce").dropna()
    if len(values) and values.min() >= 0:  # 给柱子顶上的数字留出位置
        top = float(values.max()) * 1.18
        fig.update_layout(xaxis=dict(range=[0, top]) if horizontal else {}, yaxis={} if horizontal else dict(range=[0, top]))
    return fig


def line_chart(df, x, y, title, x_title, y_title, color=None, markers=True, height=420, x_tick_format=None, y_tick_format=None):
    """折线图。color 传入时每个分组一条线。"""
    fig = go.Figure()
    for name, part, color_hex in _series(df, color):
        label = f"{name}：" if name is not None else ""
        fig.add_trace(
            go.Scatter(
                x=part[x], y=part[y], name=name if name is not None else y,
                mode="lines+markers" if markers else "lines",
                line=dict(width=2, color=color_hex), marker=dict(size=6, color=color_hex),
                hovertemplate="%{x}<br>" + label + f"%{{y:{y_tick_format or '.2f'}}}<extra></extra>",
            )
        )
    fig.update_layout(**_layout(title, x_title, y_title, height, legend_title=color, x_tick_format=x_tick_format, y_tick_format=y_tick_format))
    return fig


def bar_line_chart(df, x, bar, line, title, x_title, bar_title, line_title, height=460):
    """柱状图和折线图的组合：柱子是 bar 列（左轴），折线是 line 列（右轴）。"""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(x=df[x], y=df[bar], name=bar_title, marker_color=LIGHT, hovertemplate="%{x}<br>" + bar_title + "：%{y:,}<extra></extra>")
    )
    fig.add_trace(
        go.Scatter(
            x=df[x], y=df[line], name=line_title, mode="lines+markers", yaxis="y2",
            line=dict(width=2, color=PRIMARY), marker=dict(size=6, color=PRIMARY),
            hovertemplate="%{x}<br>" + line_title + "：%{y:.2f}<extra></extra>",
        )
    )
    fig.update_layout(**_layout(title, x_title, bar_title, height))
    fig.update_layout(
        yaxis2=dict(title=line_title, overlaying="y", side="right", showgrid=False),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def pie_chart(df, labels, values, title, height=480, hole=0.0):
    """饼图。各块的占比标在饼图旁边，图例放在底部。"""
    names = df[labels]
    if pd.api.types.is_float_dtype(names):  # 评分 4.0 不显示成 4
        names = names.map(lambda value: f"{value:.1f}")
    fig = go.Figure(
        go.Pie(
            labels=names, values=df[values], hole=hole, sort=False,
            textinfo="percent", textposition="outside", insidetextorientation="horizontal",
            hovertemplate="%{label}<br>%{value:,} 条（%{percent}）<extra></extra>",
            marker=dict(line=dict(color="white", width=1)),
        )
    )
    fig.update_layout(**_layout(title, "", "", height))
    # 图例放在底部：横排在顶部会压住标题
    fig.update_layout(
        margin=dict(l=24, r=24, t=64, b=80), showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5),
    )
    return fig


def scatter_chart(df, x, y, title, x_title, y_title, hover_name="title", log_x=False, height=480, color=None):
    """散点图。log_x 为 True 时横轴取对数。"""
    fig = go.Figure()
    for name, part, color_hex in _series(df, color):
        fig.add_trace(
            go.Scatter(
                x=part[x], y=part[y], name=name if name is not None else "电影",
                mode="markers", marker=dict(size=6, opacity=0.55, color=color_hex),
                customdata=part[[hover_name]].to_numpy(),
                hovertemplate="%{customdata[0]}<br>" + f"{x_title}：%{{x:,}}<br>{y_title}：%{{y:.2f}}<extra></extra>",
            )
        )
    fig.update_layout(**_layout(title, x_title, y_title, height, legend_title=color))
    if log_x:
        fig.update_xaxes(type="log")
    return fig


def histogram(values, title, x_title, y_title="数量", bin_size=1, height=420, bin_start=None, tick_format=".1f"):
    """直方图。bin_size 是每一组的宽度。"""
    values = pd.Series(values).dropna().astype(float)
    if not len(values):
        return go.Figure().update_layout(**_layout(title, x_title, y_title, height))
    start = float(np.floor(values.min() / bin_size) * bin_size) if bin_start is None else bin_start
    end = float(values.max()) + bin_size
    fig = go.Figure(
        go.Histogram(
            x=values, xbins=dict(start=start, end=end, size=bin_size), marker_color=PRIMARY,
            hovertemplate=f"%{x_title} %{{xbin_start:{tick_format}}} ~ %{{xbin_end:{tick_format}}}<br>{y_title}：%{{y}}<extra></extra>",
        )
    )
    fig.update_layout(**_layout(title, x_title, y_title, height), bargap=0.05)
    return fig


def heatmap(matrix, title, x_title, y_title, value_format=".2f", height=None, colorscale="YlGnBu", zmin=None, zmax=None, colorbar=""):
    """热力图。matrix 是 DataFrame：行是纵轴的标签，列是横轴的标签。colorbar 是色条的名称，留空就不画色条。"""
    height = height or max(320, 60 + 26 * len(matrix))
    color_options = dict(colorbar=dict(title=dict(text=colorbar), thickness=14)) if colorbar else dict(showscale=False)
    fig = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(), x=[str(c) for c in matrix.columns], y=[str(i) for i in matrix.index],
            colorscale=colorscale, zmin=zmin, zmax=zmax, **color_options,
            text=matrix.to_numpy(), texttemplate="%{text:" + value_format + "}", textfont=dict(size=11),
            hovertemplate="%{y} × %{x}<br>数值：%{z:" + value_format + "}<extra></extra>",
        )
    )
    fig.update_layout(**_layout(title, x_title, y_title, height))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top")
    return fig


def confusion_matrix(cm, title, labels=("非高分", "高分")):
    """混淆矩阵。cm 是 2×2 的矩阵，行是实际的类别，列是预测的类别。"""
    z = np.asarray(cm)
    x = [f"预测为{label}" for label in labels]
    y = [f"实际为{label}" for label in labels]
    fig = go.Figure(
        go.Heatmap(
            z=z, x=x, y=y, colorscale="Blues", showscale=False,
            text=z, texttemplate="%{text}", textfont=dict(size=16),
            hovertemplate="%{y}，%{x}<br>%{z} 部电影<extra></extra>",
        )
    )
    fig.update_layout(**_layout(title, "预测的类别", "实际的类别", 340))
    fig.update_yaxes(autorange="reversed")
    fig.update_traces(xgap=3, ygap=3)
    return fig


def roc_curves(roc_dict, auc_dict=None, title="三种模型的 ROC 曲线", height=460):
    """ROC 曲线。roc_dict 是 {模型名: DataFrame[fpr, tpr]}，auc_dict 是 {模型名: 曲线下面积}。"""
    auc_dict = auc_dict or {}
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], name="随机猜测", mode="lines", line=dict(dash="dash", color="#999"),
                   hoverinfo="skip")
    )
    for index, (name, curve) in enumerate(roc_dict.items()):
        label = f"{name}（AUC = {auc_dict[name]:.3f}）" if name in auc_dict else name
        fig.add_trace(
            go.Scatter(
                x=curve["fpr"], y=curve["tpr"], name=label, mode="lines",
                line=dict(width=2, color=PALETTE[index % len(PALETTE)]),
                hovertemplate="假正率 %{x:.3f}<br>真正率 %{y:.3f}<extra>" + name + "</extra>",
            )
        )
    fig.update_layout(**_layout(title, "假正率", "真正率", height))
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1.01])
    return fig

