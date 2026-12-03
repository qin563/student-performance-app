"""数据可视化模块。

所有图表都封装成函数，返回 matplotlib 的 Figure 对象，
既可以保存为图片（论文/报告用），也可以直接被 Streamlit 页面调用显示。
"""

import io
import os
import tempfile

# matplotlib 需要一个可写的配置目录，某些环境下用户主目录不可写
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import data_processing as dp

# ---------------------------------------------------------------- 全局样式
# 说明：先把 seaborn 主题应用好，再设置字体，否则 rcParams 会被主题覆盖。
# 另外不能把字体写死成某一个（例如 PingFang SC）：部署到 Linux 服务器时没有这个字体，
# matplotlib 找不到就不会回退，图表里的中文会变成方块。
# 这里根据当前环境“实际装了哪些中文字体”动态选择，macOS 用苹方，服务器用文泉驿。
from matplotlib import font_manager as _font_manager

_FONT_CANDIDATES = [
    "PingFang SC", "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS",
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans SC",
    "Source Han Sans SC", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",
]
_installed_fonts = {f.name for f in _font_manager.fontManager.ttflist}
_CHINESE_FONTS = [name for name in _FONT_CANDIDATES if name in _installed_fonts]

sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = _CHINESE_FONTS + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

PRIMARY = "#2E6FBA"
SECONDARY = "#E8833A"
ACCENT = "#4C9A8F"
GRADE_PALETTE = sns.color_palette("YlGnBu", 8)
GROUP_PALETTE = ["#C0504D", "#F2B134", "#4C9A8F", "#2E6FBA"]

# 图表里用的简短字段名（太长会挤在一起）
SHORT_NAMES = {
    "17": "每周学习时长", "18": "非专业阅读", "19": "专业阅读", "20": "研讨会",
    "21": "项目影响", "22": "出勤", "23": "备考形式", "24": "复习节奏",
    "25": "记笔记", "26": "听讲", "27": "课堂讨论", "28": "翻转课堂",
    "29": "上学期绩点", "30": "预期绩点",
}


def short_feature_name(onehot_name: str) -> str:
    """把 "17_4" 这种独热编码特征名转成中文短语，用于决策树绘图。"""
    code, _, value = str(onehot_name).partition("_")
    name = SHORT_NAMES.get(code, dp.FEATURE_INFO.get(code, {}).get("name", code))
    if not value:
        return name
    label = dp.FEATURE_INFO.get(code, {}).get("options", {}).get(int(value), value)
    return f"{name}={label}"


def _save(fig, path):
    """保存图片（可选），并返回 Figure。"""
    if path:
        fig.savefig(path, bbox_inches="tight", dpi=150)
    return fig


# ---------------------------------------------------------------- 数据概览
def fig_grade_distribution(df: pd.DataFrame, path=None):
    """8 个成绩等级的样本数量分布（条形图 + 数量标注）。"""
    counts = df["GRADE"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bars = ax.bar(
        [dp.GRADE_NAMES[i] for i in counts.index], counts.values,
        color=GRADE_PALETTE, edgecolor="white",
    )
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.3, str(value),
                ha="center", fontsize=10)
    ax.set_title("各成绩等级的样本数量（共 145 条）")
    ax.set_xlabel("期末成绩等级（GRADE）")
    ax.set_ylabel("样本数量")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def fig_target_distribution(df: pd.DataFrame, mode: str = "8", path=None):
    """按预测粒度展示目标分布：8 个等级或 4 个档位。"""
    if mode == "8":
        return fig_grade_distribution(df, path)
    counts = dp.make_target(df, mode).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(dp.GRADE_GROUP_NAMES, counts.values,
                  color=GROUP_PALETTE, edgecolor="white")
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.4, str(value),
                ha="center", fontsize=10)
    ax.set_title("4 档合并后的样本分布")
    ax.set_ylabel("样本数量")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def fig_behavior_distribution(df: pd.DataFrame, column: str, path=None):
    """单个学习行为字段的取值分布。"""
    info = dp.FEATURE_INFO[column]
    counts = df[column].value_counts().sort_index()
    labels = [str(info["options"][int(v)]) for v in counts.index]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar([f"{v}\n{l}" for v, l in zip(counts.index, labels)],
                  counts.values, color=PRIMARY, alpha=0.85, edgecolor="white")
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.5, str(value),
                ha="center", fontsize=9)
    ax.set_title(f"{info['name']}的取值分布")
    ax.set_ylabel("样本数量")
    ax.set_ylim(0, counts.max() * 1.2)
    return _save(fig, path)


# ---------------------------------------------------------------- 行为与成绩
def fig_behavior_vs_grade(df: pd.DataFrame, column: str, path=None):
    """学习行为不同取值下的平均成绩等级（越低越好还是越高越好一目了然）。"""
    info = dp.FEATURE_INFO[column]
    grouped = df.groupby(column)["GRADE"].agg(["mean", "count"])
    labels = [str(info["options"][int(v)]) for v in grouped.index]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.bar(labels, grouped["mean"], color=ACCENT, edgecolor="white")
    for bar, mean, count in zip(bars, grouped["mean"], grouped["count"]):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + 0.08,
                f"{mean:.2f}\n(n={count})", ha="center", fontsize=8.5)
    ax.axhline(df["GRADE"].mean(), color=SECONDARY, linestyle="--", linewidth=1.2,
               label=f"整体均值 {df['GRADE'].mean():.2f}")
    ax.set_title(f"{info['name']} 与平均成绩等级的关系")
    ax.set_ylabel("平均成绩等级（0=Fail，7=AA）")
    ax.set_ylim(0, 8)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def fig_behavior_overview(df: pd.DataFrame, columns=None, path=None):
    """8 个学习行为特征与平均成绩等级的总览图（2×4 小图）。"""
    columns = columns or dp.BEHAVIOR_FEATURES
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    overall = df["GRADE"].mean()
    for ax, column in zip(axes.ravel(), columns):
        info = dp.FEATURE_INFO[column]
        grouped = df.groupby(column)["GRADE"].agg(["mean", "count"])
        labels = [f"{info['options'][int(v)]}\n(n={int(c)})"
                  for v, c in zip(grouped.index, grouped["count"])]
        ax.bar(labels, grouped["mean"], color=ACCENT, edgecolor="white")
        ax.axhline(overall, color=SECONDARY, linestyle="--", linewidth=1)
        ax.set_title(f"{SHORT_NAMES.get(column, info['name'])}", fontsize=12)
        ax.set_ylim(0, 8)
        ax.tick_params(axis="x", labelsize=7.5, rotation=20)
    fig.suptitle("各学习行为取值下的平均成绩等级（虚线为整体均值）", fontsize=13)
    fig.tight_layout()
    return _save(fig, path)


def fig_correlation_heatmap(df: pd.DataFrame, columns=None, path=None):
    """学习行为字段与成绩等级之间的 Spearman 相关系数热力图。"""
    columns = columns or dp.BEHAVIOR_FEATURES
    data = df[columns + ["GRADE"]].copy()
    data = data.rename(columns={"GRADE": "成绩等级"})
    data.columns = [
        "成绩等级" if c == "成绩等级" else SHORT_NAMES.get(c, c) for c in data.columns
    ]
    corr = data.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, linewidths=0.6, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("学习行为与成绩等级的 Spearman 相关系数")
    return _save(fig, path)


def fig_category_impact(df: pd.DataFrame, path=None):
    """各学习行为与成绩的相关系数排序（横向条形图），突出关键因素。"""
    columns = dp.BEHAVIOR_FEATURES
    corr = df[columns + ["GRADE"]].corr(method="spearman")["GRADE"].drop("GRADE")
    corr = corr.sort_values()
    labels = [SHORT_NAMES.get(c, dp.FEATURE_INFO[c]["name"]) for c in corr.index]
    colors = [PRIMARY if v >= 0 else "#C0504D" for v in corr.values]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.barh(labels, corr.values, color=colors, alpha=0.9)
    for bar, value in zip(bars, corr.values):
        ax.text(value + (0.01 if value >= 0 else -0.01), bar.get_y() + bar.get_height() / 2,
                f"{value:+.3f}", va="center",
                ha="left" if value >= 0 else "right", fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Spearman 相关系数")
    ax.set_title("学习行为与成绩等级的关联强度排序")
    ax.set_xlim(min(corr.min() * 1.4, -0.1), max(corr.max() * 1.4, 0.1))
    return _save(fig, path)


# ---------------------------------------------------------------- 模型评估
def fig_confusion_matrix(cm, labels, path=None, title="混淆矩阵"):
    """绘制混淆矩阵，并标注数量。"""
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.6, square=True,
                annot_kws={"fontsize": 9})
    ax.set_xlabel("预测等级")
    ax.set_ylabel("真实等级")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    return _save(fig, path)


def fig_model_comparison(model_results: dict, labels=None, path=None):
    """各候选模型的交叉验证准确率与测试集准确率对比。"""
    names = list(model_results.keys())
    cv_scores = [model_results[n]["cv_accuracy"] for n in names]
    test_scores = [model_results[n]["test_metrics"]["accuracy"] for n in names]
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.2))
    b1 = ax.bar(x - width / 2, cv_scores, width, label="交叉验证准确率（5 折 × 3 次）",
                color=PRIMARY, alpha=0.9)
    b2 = ax.bar(x + width / 2, test_scores, width, label="测试集准确率",
                color=SECONDARY, alpha=0.9)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{bar.get_height():.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("准确率")
    ax.set_ylim(0, 1)
    ax.set_title("不同模型的准确率对比")
    ax.legend(fontsize=9)
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def fig_metric_overview(metrics: dict, path=None):
    """单个最优模型的各项指标（准确率、宏平均精确率/召回率/F1、相邻一档准确率）。"""
    names = ["准确率", "宏平均精确率", "宏平均召回率", "宏平均F1", "相邻一档准确率"]
    values = [metrics["accuracy"], metrics["precision_macro"],
              metrics["recall_macro"], metrics["f1_macro"],
              metrics["tolerance_accuracy"]]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(names, values, color=[PRIMARY, ACCENT, ACCENT, ACCENT, SECONDARY])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2%}",
                ha="center", fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("得分")
    ax.set_title("最优模型的评价指标")
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def fig_feature_importance(importance: dict, top_n: int = 10, path=None,
                           title="决策树特征重要性"):
    """特征重要性（已汇总回原始字段）。"""
    if not importance:
        return None
    items = list(importance.items())[:top_n][::-1]
    names = [SHORT_NAMES.get(code, dp.FEATURE_INFO.get(code, {}).get("name", code))
             for code, _ in items]
    values = [value for _, value in items]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    bars = ax.barh(names, values, color=PRIMARY, alpha=0.9)
    for bar, value in zip(bars, values):
        ax.text(value + max(values) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{value:.1%}", va="center", fontsize=9)
    ax.set_xlabel("重要性占比")
    ax.set_title(title)
    ax.set_xlim(0, max(values) * 1.18)
    return _save(fig, path)


def fig_decision_tree(tree_artifact: dict, max_depth: int = 3,
                      class_names=None, path=None, title=None,
                      figsize=(14, 7.5), fontsize=8):
    """绘制决策树结构（默认只展示前 3 层，避免节点过于密集）。"""
    from sklearn.tree import plot_tree

    # 优先使用决策树分类器对象（sklearn 的 plot_tree 需要 estimator）
    tree = tree_artifact.get("estimator") or tree_artifact.get("tree_object")
    feature_names = [short_feature_name(n) for n in tree_artifact["feature_names"]]
    class_names = class_names or [str(c) for c in tree_artifact["classes"]]
    fig, ax = plt.subplots(figsize=figsize)
    plot_tree(
        tree, feature_names=feature_names, class_names=class_names,
        filled=True, rounded=True, fontsize=fontsize, max_depth=max_depth, ax=ax,
        impurity=False, proportion=True,
    )
    ax.set_title(title or f"决策树结构（前 {max_depth} 层）", fontsize=14)
    fig.tight_layout()
    return _save(fig, path)


def tree_png_bytes(tree_artifact: dict, max_depth: int = 3,
                   class_names=None, title=None,
                   figsize=(14, 7.5), fontsize=8) -> bytes:
    """把决策树渲染成 PNG 字节流。

    st.pyplot 直接显示 figure 时，边缘的叶节点容易被裁掉，
    因此先按 tight 边界保存为图片，再交给 st.image 显示。
    """
    fig = fig_decision_tree(tree_artifact, max_depth=max_depth,
                            class_names=class_names, title=title,
                            figsize=figsize, fontsize=fontsize)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    return buffer.getvalue()


def fig_prediction_probability(classes, probabilities, path=None):
    """单次预测的类别概率分布。"""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    order = np.argsort(probabilities)[::-1]
    labels = [str(classes[i]) for i in order]
    values = [float(probabilities[i]) for i in order]
    bars = ax.bar(labels, values, color=PRIMARY, alpha=0.9)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.1%}",
                ha="center", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("预测概率")
    ax.set_title("各成绩等级的预测概率")
    return _save(fig, path)


def fig_grade_trend_by_hours(df: pd.DataFrame, path=None):
    """按每周学习时长分组的等级构成（堆叠百分比图）。"""
    table = pd.crosstab(df["17"], df["GRADE"], normalize="index")
    counts = df["17"].value_counts().sort_index()
    labels = [f"{dp.FEATURE_INFO['17']['options'][int(v)]}\n(n={int(counts[v])})"
              for v in table.index]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bottom = np.zeros(len(table))
    for grade in table.columns:
        ax.bar(labels, table[grade].values, bottom=bottom,
               label=dp.GRADE_NAMES[int(grade)], color=GRADE_PALETTE[int(grade)])
        bottom += table[grade].values
    ax.set_ylabel("占比")
    ax.set_title("不同每周学习时长下的成绩等级构成")
    ax.legend(title="等级", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    ax.tick_params(axis="x", rotation=12)
    return _save(fig, path)


if __name__ == "__main__":
    output = dp.BASE_DIR / "figures"
    output.mkdir(exist_ok=True)
    df = dp.load_data()
    fig_grade_distribution(df, output / "grade_distribution.png")
    fig_target_distribution(df, "4", output / "target_group4.png")
    fig_behavior_overview(df, path=output / "behavior_overview.png")
    fig_correlation_heatmap(df, path=output / "correlation_heatmap.png")
    fig_category_impact(df, output / "category_impact.png")
    fig_grade_trend_by_hours(df, output / "grade_trend_by_hours.png")
    print("图表已保存到：", output)
