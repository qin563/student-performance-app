"""大学生学习表现智能分析系统 —— Streamlit 网页应用入口。

运行方式：
    streamlit run main.py

页面结构：
    首页        项目简介、核心指标与功能导航
    数据概览    数据集基本信息、成绩分布、字段说明
    学习行为分析 单项行为分析、整体对比、相关性、特征重要性
    成绩预测    输入学习行为，调用保存的模型预测成绩等级
    模型评估    多模型对比、混淆矩阵、分类报告、决策树结构
"""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import export_text

import data_processing as dp
import visualization as viz

# ---------------------------------------------------------------- 页面配置
st.set_page_config(
    page_title="大学生学习表现智能分析系统",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_PATH = dp.MODEL_DIR / "models.pkl"
METRICS_PATH = dp.MODEL_DIR / "metrics.json"

CUSTOM_CSS = """
<style>
    .main-title {
        font-size: 34px; font-weight: 700; color: #1B3A5C;
        letter-spacing: 1px; margin-bottom: 4px;
    }
    .sub-title { font-size: 16px; color: #5A6B7B; margin-bottom: 22px; }
    .hero {
        background: linear-gradient(120deg, #EAF2FB 0%, #F4F9F5 100%);
        border: 1px solid #D8E6F3; border-radius: 14px;
        padding: 22px 26px; margin-bottom: 18px;
    }
    .card {
        background: #FFFFFF; border: 1px solid #E3EAF2; border-radius: 12px;
        padding: 16px 18px; height: 100%;
        box-shadow: 0 2px 6px rgba(27, 58, 92, 0.05);
    }
    .card h4 { margin: 0 0 6px 0; color: #2E6FBA; font-size: 16px; }
    .card p { margin: 0; color: #55636F; font-size: 13.5px; line-height: 1.6; }
    .result-box {
        background: linear-gradient(135deg, #2E6FBA 0%, #4C9A8F 100%);
        color: white; border-radius: 14px; padding: 22px 26px;
    }
    .result-box .label { font-size: 14px; opacity: 0.9; }
    .result-box .value { font-size: 40px; font-weight: 700; margin: 4px 0; }
    .result-box .note { font-size: 13.5px; opacity: 0.92; }
    .step {
        border-left: 4px solid #2E6FBA; padding: 6px 0 6px 14px;
        margin-bottom: 10px; color: #44525F; font-size: 14px;
    }
    .step b { color: #1B3A5C; }
    footer {visibility: hidden;}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- 数据加载
@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    return dp.load_data()


@st.cache_resource(show_spinner=False)
def load_models():
    if not MODELS_PATH.exists():
        return None
    return joblib.load(MODELS_PATH)


@st.cache_data(show_spinner=False)
def load_metrics():
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


df = load_dataset()
models = load_models()
metrics = load_metrics()
config_key = "full_4"
config_metrics = metrics["configs"][config_key] if metrics else None

CONFIG_LABELS = {
    f"{feature}_{mode}": f"{dp.FEATURE_SETS[feature]['name']} ｜ "
    f"{'8 等级' if mode == '8' else '4 档'}"
    for feature in dp.FEATURE_SETS
    for mode in ("8", "4")
}


# ---------------------------------------------------------------- 侧边栏
def sidebar():
    st.sidebar.markdown("## 🎓 学习表现分析系统")
    st.sidebar.caption("基于决策树的成绩等级预测与学习行为分析")
    page = st.sidebar.radio(
        "功能导航",
        ["首页", "数据概览", "学习行为分析", "成绩预测", "模型评估"],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.markdown("#### 分析配置")
    feature_key = st.sidebar.selectbox(
        "特征方案", list(dp.FEATURE_SETS), index=2,
        format_func=lambda k: dp.FEATURE_SETS[k]["name"],
        help="学习行为特征更贴近“学习习惯分析”的主题；增加学业基础特征可提升预测效果。",
    )
    mode = st.sidebar.radio(
        "预测粒度", ["8", "4"], index=1, horizontal=True,
        format_func=lambda m: "8 个等级" if m == "8" else "4 档合并",
        help="145 条样本分成 8 类时每类只有 8 到 35 条，4 档合并后类别更均衡。",
    )
    st.sidebar.info(dp.GRADE_GROUP_DESC[mode])
    return page, f"{feature_key}_{mode}"


# ---------------------------------------------------------------- 首页
def page_home():
    best = metrics["configs"]["full_4"]["best_metrics"] if metrics else None
    st.markdown('<div class="main-title">大学生学习表现智能分析系统</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">用机器学习读懂学习行为：从数据洞察到成绩等级预测</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
        本系统以 UCI「Higher Education Students Performance Evaluation」数据集为基础，
        围绕 <b>145 名大学生</b> 的学习行为（学习时长、出勤、笔记、听讲、讨论等）开展数据分析与建模，
        使用 <b>决策树</b> 等机器学习算法预测学生的期末成绩等级，
        并通过交互式网页把数据探索、行为分析、成绩预测和模型评估整合在同一个界面中。
        </div>
        """,
        unsafe_allow_html=True,
    )

    columns = st.columns(4)
    cards = [
        ("145", "学生样本"),
        ("30", "原始特征字段"),
        ("8 / 4", "预测等级数 / 合并档位"),
        (f"{best['accuracy']:.1%}" if best else "—", "默认模型准确率"),
    ]
    for column, (value, label) in zip(columns, cards):
        column.metric(label, value)

    st.markdown("### 系统功能")
    cols = st.columns(4)
    features = [
        ("📊 数据概览", "查看样本规模、字段含义、成绩等级分布与各行为的取值情况。"),
        ("🔍 学习行为分析", "分析学习时长、出勤、笔记等行为与成绩的关联，输出特征重要性。"),
        ("🎯 成绩等级预测", "在左侧选择特征方案与预测粒度，输入学习行为即可得到预测结果与概率。"),
        ("📈 模型评估", "对比 5 种模型，查看混淆矩阵、分类报告和决策树结构。"),
    ]
    for column, (title, text) in zip(cols, features):
        column.markdown(
            f'<div class="card"><h4>{title}</h4><p>{text}</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### 系统流程")
    steps = [
        ("① 数据准备", "读取 UCI 数据集，核对 30 个字段的编号、中文含义与编码规则，检查缺失值。"),
        ("② 特征与目标", "提供学习行为特征（8 个）、学习行为加学业基础（10 个）、全部特征（30 个）三种方案；目标变量为成绩等级 GRADE，并支持 8 等级与 4 档两种粒度。"),
        ("③ 模型训练", "对 5 种模型做网格搜索与重复 5 折交叉验证，用“准确率与宏平均 F1 的综合得分”选择最优模型。"),
        ("④ 评估与解释", "在独立测试集上计算准确率、宏平均精确率/召回率/F1、相邻一档准确率与混淆矩阵，并输出决策树结构与特征重要性。"),
        ("⑤ 系统应用", "把数据、模型与图表封装成 Streamlit 交互界面，支持实时预测。"),
    ]
    left, right = st.columns([3, 2])
    with left:
        for title, text in steps:
            st.markdown(f'<div class="step"><b>{title}</b>　{text}</div>',
                        unsafe_allow_html=True)
    with right:
        st.markdown(
            """
            <div class="card">
            <h4>数据集来源</h4>
            <p>Yilmaz, N. &amp; Şekeroğlu, B. (2019). <i>Higher Education Students
            Performance Evaluation</i>. UCI Machine Learning Repository.<br>
            DOI: 10.24432/C51G82（CC BY 4.0）</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            """
            <div class="card">
            <h4>使用提示</h4>
            <p>在左侧「分析配置」中切换特征方案和预测粒度，
            各页面展示的指标与模型会同步变化。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------- 数据概览
def page_data():
    st.markdown('<div class="main-title">数据概览</div>', unsafe_allow_html=True)

    missing = int(df.isna().sum().sum())
    columns = st.columns(4)
    columns[0].metric("样本数量", f"{df.shape[0]} 条")
    columns[1].metric("字段数量", f"{df.shape[1]} 列")
    columns[2].metric("缺失值", f"{missing} 个")
    columns[3].metric(
        "成绩等级", "8 类",
        help="编码 0 到 7，依次对应 Fail、DD、DC、CC、CB、BB、BA、AA",
    )

    tab1, tab2, tab3 = st.tabs(["📋 原始数据", "📖 字段说明", "📊 分布统计"])

    with tab1:
        st.caption("数据文件：data/student_performance.csv，第 1 列为学号，第 2 至 31 列为编号 1 到 30 的字段，最后一列为成绩等级。")
        st.dataframe(df, width="stretch", height=420)
        st.download_button(
            "下载数据集（CSV）",
            df.to_csv(index=False).encode("utf-8-sig"),
            file_name="student_performance.csv",
            mime="text/csv",
        )

    with tab2:
        st.caption("字段中文名称与编码含义均依据 UCI 官方变量说明核对，编号与 CSV 列名一一对应。")
        table = dp.feature_table()
        st.dataframe(table, width="stretch", height=460)
        st.markdown(
            "- **个人情况**：年龄、性别、高中类型、奖学金、兼职、文体活动、恋爱、收入、交通、住宿  \n"
            "- **家庭情况**：父母学历、兄弟姐妹数量、父母婚姻状况、父母职业  \n"
            "- **学习行为**：每周学习时长、专业阅读、研讨会、项目影响、出勤、备考方式、笔记、听讲、讨论、翻转课堂  \n"
            "- **学业基础**：上学期累计绩点、预期毕业绩点  \n"
            "- **目标变量**：`GRADE`，0=Fail，1=DD，2=DC，3=CC，4=CB，5=BB，6=BA，7=AA"
        )

    with tab3:
        left, right = st.columns(2)
        with left:
            st.pyplot(viz.fig_grade_distribution(df))
            st.caption("等级分布不均衡：DD 最多（35 人），Fail 最少（8 人）。")
        with right:
            st.pyplot(viz.fig_target_distribution(df, "4"))
            st.caption("合并为 4 档后各类样本量更接近，模型更容易学习。")

        st.markdown("#### 数值型字段描述统计")
        st.dataframe(
            df[dp.ALL_FEATURES + ["GRADE"]].describe().T.round(2),
            width="stretch",
        )


# ---------------------------------------------------------------- 学习行为分析
def page_behavior(key):
    st.markdown('<div class="main-title">学习行为分析</div>', unsafe_allow_html=True)
    st.caption("分析对象为 8 个与学习过程直接相关的字段。数值越大并不一定越好，需结合字段含义解读。")

    column = st.selectbox(
        "选择要分析的字段",
        dp.BEHAVIOR_FEATURES,
        format_func=lambda c: f"{c} - {dp.FEATURE_INFO[c]['name']}",
    )
    left, right = st.columns(2)
    with left:
        st.pyplot(viz.fig_behavior_distribution(df, column))
    with right:
        st.pyplot(viz.fig_behavior_vs_grade(df, column))

    mean_grade = df.groupby(column)["GRADE"].mean()
    best_value = mean_grade.idxmax()
    worst_value = mean_grade.idxmin()
    info = dp.FEATURE_INFO[column]
    st.info(
        f"**{info['name']}** 中，平均成绩等级最高的取值为「{info['options'][int(best_value)]}"
        f"」（平均 {mean_grade.max():.2f} 级），最低的是「{info['options'][int(worst_value)]}"
        f"」（平均 {mean_grade.min():.2f} 级），相差 {mean_grade.max() - mean_grade.min():.2f} 个等级。"
    )

    st.divider()
    st.markdown("#### 全部学习行为与成绩等级总览")
    st.pyplot(viz.fig_behavior_overview(df))

    left, right = st.columns(2)
    with left:
        st.pyplot(viz.fig_correlation_heatmap(df))
    with right:
        st.pyplot(viz.fig_category_impact(df))
        st.caption("相关系数为正表示该行为取值越大、成绩等级越高；绝对值越大关联越强。部分字段编码方向相反（如出勤 1=总是、3=从不），需结合取值含义解读符号。")

    st.pyplot(viz.fig_grade_trend_by_hours(df))

    st.divider()
    st.markdown("#### 模型视角：哪些行为最影响预测")
    if metrics:
        importance = metrics["configs"]["behavior_4"]["tree"]["feature_importance"]
        st.pyplot(viz.fig_feature_importance(
            importance, title="8 个学习行为特征的决策树重要性"
        ))
        st.caption(
            "以 8 个学习行为特征训练决策树（max_depth=4）后，"
            "各字段带来的不纯度下降占比汇总到原始字段。"
        )
    else:
        st.warning("尚未找到模型文件，请先运行 `python train_model.py`。")


# ---------------------------------------------------------------- 成绩预测
def widget_for(column):
    """生成一个字段的输入控件，选项为数据集中出现过的取值。"""
    info = dp.FEATURE_INFO[column]
    values = sorted(int(v) for v in df[column].unique())
    default = int(df[column].mode()[0])
    extra = {}
    # 若 session_state 中已经有值（例如点击了“随机载入”），就不要再传默认值
    if f"input_{column}" not in st.session_state:
        extra["index"] = values.index(default)
    return st.selectbox(
        info["name"],
        values,
        format_func=lambda v: f"{v}　{info['options'][int(v)]}",
        key=f"input_{column}",
        help=f"字段编号 {column}",
        **extra,
    )


def page_predict(key):
    st.markdown('<div class="main-title">成绩等级预测</div>', unsafe_allow_html=True)
    st.caption(
        f"当前模型：{CONFIG_LABELS[key]}；输入下面的学习情况，系统会给出预测结果与各类别概率。"
    )
    if not models:
        st.error("未找到模型文件，请先在项目目录运行：`python train_model.py`")
        return

    artifact = models[key]
    columns = artifact["columns"]
    groups = {}
    for column in columns:
        groups.setdefault(dp.FEATURE_INFO[column]["group"], []).append(column)

    _, head_right = st.columns([3, 2])
    with head_right:
        if st.button("🎲 随机载入一条真实样本", width="stretch"):
            row = df.sample(1).iloc[0]
            for column in columns:
                st.session_state[f"input_{column}"] = int(row[column])
            st.rerun()

    with st.form("predict_form"):
        for group, group_columns in groups.items():
            expander = st.expander(f"{group}（{len(group_columns)} 项）",
                                   expanded=group in ("学习行为", "学业基础"))
            with expander:
                pairs = st.columns(2)
                for index, column in enumerate(group_columns):
                    with pairs[index % 2]:
                        widget_for(column)
        submitted = st.form_submit_button("开始预测", type="primary", width="stretch")

    if not submitted:
        st.info("填写左侧各字段后点击「开始预测」。默认值取自数据集中出现最多的取值。")
        return

    row = {column: st.session_state[f"input_{column}"] for column in columns}
    X = pd.DataFrame([row])[columns]
    pipeline = artifact["pipeline"]
    prediction = int(pipeline.predict(X)[0])
    probabilities = pipeline.predict_proba(X)[0]
    classes = [int(c) for c in pipeline.classes_]
    order = np.argsort(probabilities)[::-1]

    mode = artifact["target_mode"]
    label = dp.target_names(mode)[classes.index(prediction)]
    if mode == "4":
        grade_hint = {
            "不及格": "成绩低于及格线，需要重点关注。",
            "及格": "成绩处于中等水平，仍有提升空间。",
            "良好": "成绩较好，保持当前学习状态。",
            "优秀": "成绩优秀，学习习惯值得保持。",
        }[label]
        display = label
    else:
        grade_hint = f"对应字母等级 {dp.GRADE_NAMES[prediction]}。"
        display = f"{dp.GRADE_NAMES[prediction]}（{prediction}）"

    left, right = st.columns([2, 3])
    with left:
        confidence = float(probabilities[classes.index(prediction)])
        st.markdown(
            f"""
            <div class="result-box">
                <div class="label">预测成绩等级</div>
                <div class="value">{display}</div>
                <div class="note">置信度 {confidence:.1%}　|　{grade_hint}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        if len(order) > 1:
            second = classes[order[1]]
            st.warning(
                f"次高概率类别为「{dp.target_names(mode)[second]}」"
                f"（{probabilities[order[1]]:.1%}），说明该样本处于类别边界附近，预测结果仅供学习情况参考。"
            )
    with right:
        names = [str(dp.target_names(mode)[c]) for c in classes]
        st.pyplot(viz.fig_prediction_probability(names, probabilities))

    st.markdown("#### 判断依据")
    importance = metrics["configs"][key].get("feature_importance", {})
    top_features = list(importance)[:3]
    if top_features:
        st.markdown(
            "当前模型最看重的三个因素是："
            + "、".join(
                f"**{dp.FEATURE_INFO[c]['name']}**（重要性 {importance[c]:.1%}）"
                for c in top_features
            )
            + "。"
        )
        table = pd.DataFrame(
            {
                "因素": [dp.FEATURE_INFO[c]["name"] for c in top_features],
                "你的取值": [dp.FEATURE_INFO[c]["options"][int(row[c])] for c in top_features],
                "重要性": [f"{importance[c]:.1%}" for c in top_features],
            }
        )
        st.dataframe(table, width="stretch", hide_index=True)
    st.caption(
        "说明：模型基于 145 条历史样本训练，预测结果反映的是统计规律，不能替代对个人学习情况的完整评价。"
    )


# ---------------------------------------------------------------- 模型评估
def page_evaluation(key):
    st.markdown('<div class="main-title">模型评估</div>', unsafe_allow_html=True)
    if not metrics:
        st.error("未找到评估结果，请先运行 `python train_model.py`。")
        return
    info = metrics["configs"][key]
    best = info["best_metrics"]
    st.caption(
        f"当前配置：{CONFIG_LABELS[key]}；划分方式：训练集 {info['split']['train_size']} 条 / "
        f"测试集 {info['split']['test_size']} 条（分层抽样，random_state=42）。"
    )

    cols = st.columns(5)
    cols[0].metric("最优模型", info["best_model"])
    cols[1].metric("交叉验证综合得分", f"{info['best_cv_score']:.3f}")
    cols[2].metric("测试集准确率", f"{best['accuracy']:.1%}")
    cols[3].metric("测试集宏F1", f"{best['f1_macro']:.3f}")
    cols[4].metric("相邻一档准确率", f"{best['tolerance_accuracy']:.1%}")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 模型对比", "🧩 混淆矩阵与分类报告", "🌳 决策树与特征重要性", "📌 全部配置汇总"]
    )

    with tab1:
        rows = []
        for name, result in info["model_results"].items():
            rows.append({
                "模型": name,
                "交叉验证综合得分": result["cv_combined"],
                "交叉验证准确率": result["cv_accuracy"],
                "交叉验证宏F1": result["cv_f1_macro"],
                "测试集准确率": result["test_metrics"]["accuracy"],
                "宏平均精确率": result["test_metrics"]["precision_macro"],
                "宏平均召回率": result["test_metrics"]["recall_macro"],
                "宏平均F1": result["test_metrics"]["f1_macro"],
                "相邻一档准确率": result["test_metrics"]["tolerance_accuracy"],
            })
        table = pd.DataFrame(rows).sort_values("交叉验证综合得分", ascending=False)
        score_columns = [c for c in table.columns if c != "模型"]
        styled = table.style.format({c: "{:.3f}" for c in score_columns}).highlight_max(
            subset=["交叉验证综合得分", "测试集准确率", "宏平均F1"], color="#D8EAF7"
        )
        st.dataframe(styled, width="stretch", hide_index=True)
        st.pyplot(viz.fig_model_comparison(info["model_results"]))
        st.caption(
            "选型依据为“综合得分 =（准确率 + 宏平均 F1）/ 2”，在训练集上做重复 5 折交叉验证（重复 3 次）；"
            "测试集只在最后评估一次，避免用测试集挑选模型。"
        )
        st.markdown(f"**最优模型参数**：`{info['best_params']}`")

    with tab2:
        labels = info["labels"]
        left, right = st.columns([3, 2])
        with left:
            st.pyplot(viz.fig_confusion_matrix(best["confusion_matrix"], labels,
                                               title="混淆矩阵（测试集）"))
        with right:
            st.pyplot(viz.fig_metric_overview(best))

        report = best["report"]
        rows = []
        for index, name in enumerate(labels):
            row = report.get(str(index)) or report.get(index)
            if row:
                rows.append({
                    "类别": name,
                    "精确率": round(row["precision"], 3),
                    "召回率": round(row["recall"], 3),
                    "F1": round(row["f1-score"], 3),
                    "样本数": int(row["support"]),
                })
        st.markdown("#### 分类报告")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(
            "宏平均把每个类别同等看待，能够反映模型在少数类上的表现；"
            "准确率则更容易被多数类主导，所以两个指标要一起看。"
        )

    with tab3:
        artifact = models[key] if models else None
        if artifact:
            col_a, col_b, col_c = st.columns([3, 3, 2])
            with col_a:
                tree_key = st.selectbox(
                    "决策树所用特征方案",
                    list(models),
                    index=list(models).index(key),
                    format_func=lambda k: CONFIG_LABELS[k],
                )
            with col_b:
                tree_depth = st.slider("展示层数", 2, 4, 2,
                                       help="层数越多分支越细，建议先看 2 层把握主要逻辑。")
            with col_c:
                st.caption("图中灰色 [...] 表示该分支还有下层节点未展开。")

            tree_artifact = models[tree_key]
            tree_image = {
                "estimator": tree_artifact["tree_estimator"],
                "feature_names": tree_artifact["tree"]["feature_names"],
                "classes": tree_artifact["tree_classes"],
            }
            st.image(
                viz.tree_png_bytes(
                    tree_image, max_depth=tree_depth,
                    class_names=dp.target_names(tree_artifact["target_mode"]),
                    title=f"决策树结构（前 {tree_depth} 层，{CONFIG_LABELS[tree_key]}）",
                    figsize=(11.5, 6.4), fontsize=9,
                ),
                width="stretch",
            )
            st.caption(
                f"该决策树固定 max_depth={tree_artifact['tree']['max_depth']}、"
                f"min_samples_leaf={tree_artifact['tree']['min_samples_leaf']}，"
                f"测试集准确率 {tree_artifact['tree']['test_accuracy']:.1%}；"
                "节点内 samples 为样本占比，value 为各类别比例，颜色越深表示该节点越纯。"
            )

            rules = export_text(
                tree_artifact["tree_estimator"],
                feature_names=[viz.short_feature_name(n)
                               for n in tree_artifact["tree"]["feature_names"]],
                max_depth=2, decimals=0,
            )
            with st.expander("查看决策规则文本（前 2 层）"):
                st.code(rules, language="text")

            st.divider()
            importance = info.get("feature_importance") or {}
            if importance:
                left, right = st.columns([3, 2])
                with left:
                    st.pyplot(viz.fig_feature_importance(
                        importance, title="当前配置最优模型的特征重要性"
                    ))
                with right:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"字段": dp.FEATURE_INFO[c]["name"], "重要性": f"{v:.1%}"}
                                for c, v in list(importance.items())[:10]
                            ]
                        ),
                        width="stretch", hide_index=True,
                    )
            else:
                st.info(
                    f"当前最优模型是「{info['best_model']}」，它不提供基于不纯度的特征重要性。"
                    "可以切换到随机森林或决策树配置查看特征重要性。"
                )
        else:
            st.warning("未找到模型文件，请先运行 `python train_model.py`。")

    with tab4:
        rows = []
        for config, item in metrics["configs"].items():
            feature_set, mode = config.split("_")
            rows.append({
                "特征方案": dp.FEATURE_SETS[feature_set]["name"],
                "预测粒度": "8 等级" if mode == "8" else "4 档",
                "最优模型": item["best_model"],
                "交叉验证综合得分": item["best_cv_score"],
                "测试集准确率": item["best_metrics"]["accuracy"],
                "宏平均F1": item["best_metrics"]["f1_macro"],
                "相邻一档准确率": item["best_metrics"]["tolerance_accuracy"],
            })
        table = pd.DataFrame(rows)
        score_columns = [c for c in table.columns
                         if c not in ("特征方案", "预测粒度", "最优模型")]
        st.dataframe(
            table.style.format({c: "{:.3f}" for c in score_columns}),
            width="stretch", hide_index=True,
        )
        st.markdown(
            """
            **结果解读**

            1. **预测粒度的影响最大**：8 个等级时每类平均只有 18 条样本，
               最优配置的测试集准确率也只有 17.2%；合并为 4 档后，默认配置的准确率达到 65.5%。
               原因是相邻字母等级（如 BB 与 BA）本身界限模糊，样本又太少，模型只能学到粗粒度规律。
            2. **特征方案影响明显**：同样预测 4 档时，只用 8 个学习行为特征准确率为 37.9%，
               加入上学期绩点与预期绩点后提高到 55.2%，再使用全部 30 个特征达到 65.5%。
               说明学习行为确实携带成绩信号，但“以往学业表现”是更强的预测依据。
            3. **相邻一档准确率更高**：默认配置允许相差一档时准确率为 93.1%，
               8 等级配置也有 34% 至 45%，说明模型难以精确命中原等级，但能把成绩定位在合理区间。
            4. **样本量限制了评估稳定性**：测试集只有 29 条，单个样本的差异就会让准确率变化 3 到 4 个百分点，
               因此表中同时给出重复 5 折交叉验证的结果，避免只凭一次划分下结论。
            """
        )


# ---------------------------------------------------------------- 主流程
def main():
    page, key = sidebar()
    if not metrics or not models:
        st.warning(
            "检测到模型文件缺失。请先在项目目录执行 `python train_model.py` 生成模型与评估结果，"
            "然后刷新本页面。"
        )

    if page == "首页":
        page_home()
    elif page == "数据概览":
        page_data()
    elif page == "学习行为分析":
        page_behavior(key)
    elif page == "成绩预测":
        page_predict(key)
    elif page == "模型评估":
        page_evaluation(key)

if __name__ == "__main__":
    main()
