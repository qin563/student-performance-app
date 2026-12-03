"""模型训练、对比与评估模块。

功能：
1. 针对“3 种特征方案 × 2 种预测粒度”共 6 种配置，
   分别训练并调参 5 种分类模型（决策树、随机森林、逻辑回归、K 近邻、梯度提升）；
2. 以训练集 5 折交叉验证准确率选择最优模型与超参数，再在测试集上做一次性评估；
3. 输出准确率、宏平均精确率/召回率/F1、加权 F1、允许相邻一档误差的准确率、
   混淆矩阵和分类报告；
4. 单独保存一棵“决策树”模型，用于页面上的决策树结构图和特征重要性展示；
5. 把全部模型与指标保存到 model/ 目录，网页界面直接读取，无需重复训练。

运行方式：python train_model.py
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import data_processing as dp

warnings.filterwarnings("ignore")

MODEL_DIR = dp.MODEL_DIR
MODELS_PATH = MODEL_DIR / "models.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"

# 6 种配置：特征方案 × 预测粒度
CONFIGS = [
    ("behavior", "8"),
    ("behavior", "4"),
    ("extended", "8"),
    ("extended", "4"),
    ("full", "8"),
    ("full", "4"),
]

CV_FOLDS = 5
CV_REPEATS = 3          # 重复 3 次 5 折交叉验证，降低小样本带来的评估波动
SELECTION_SCORE = "combined"   # 兼顾准确率与宏平均 F1，避免模型只会预测多数类
RANDOM_STATE = 42


def combined_score(y_true, y_pred) -> float:
    """综合得分 = 准确率与宏平均 F1 的平均值。

    只用准确率时，模型容易退化为“全部预测为多数类”；
    只用宏平均 F1 时，又会牺牲整体准确率。两者各占一半，
    可以在小样本、类别不均衡的情况下取得折中。
    """
    return 0.5 * accuracy_score(y_true, y_pred) + 0.5 * f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )


COMBINED_SCORER = make_scorer(combined_score)


def build_candidates(feature_count: int) -> dict:
    """构造候选模型与对应的超参数搜索空间。

    所有模型都放在 Pipeline 中：先做独热编码，再送入分类器，
    这样用户在界面上可以直接输入原始编码值。
    """
    def encoder():
        return OneHotEncoder(handle_unknown="ignore")

    return {
        "决策树": (
            Pipeline([
                ("encoder", encoder()),
                ("classifier", DecisionTreeClassifier(
                    random_state=RANDOM_STATE, class_weight="balanced"
                )),
            ]),
            {
                "classifier__criterion": ["gini", "entropy"],
                "classifier__max_depth": [2, 3, 4, 5, 6, None],
                "classifier__min_samples_leaf": [1, 2, 3, 5],
            },
        ),
        "随机森林": (
            Pipeline([
                ("encoder", encoder()),
                ("classifier", RandomForestClassifier(
                    n_estimators=300, random_state=RANDOM_STATE,
                    n_jobs=-1,
                )),
            ]),
            {
                "classifier__max_depth": [3, 4, 5, 6, None],
                "classifier__min_samples_leaf": [1, 2, 3],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "逻辑回归": (
            Pipeline([
                ("encoder", encoder()),
                ("scaler", StandardScaler(with_mean=False)),
                ("classifier", LogisticRegression(
                    max_iter=3000, random_state=RANDOM_STATE
                )),
            ]),
            {
                "classifier__C": [0.05, 0.1, 0.5, 1, 5],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "K近邻": (
            Pipeline([
                ("encoder", encoder()),
                ("scaler", StandardScaler(with_mean=False)),
                ("classifier", KNeighborsClassifier()),
            ]),
            {
                "classifier__n_neighbors": [3, 5, 7, 9, 11],
                "classifier__weights": ["uniform", "distance"],
            },
        ),
        "梯度提升": (
            Pipeline([
                ("encoder", encoder()),
                ("classifier", GradientBoostingClassifier(
                    random_state=RANDOM_STATE
                )),
            ]),
            {
                "classifier__n_estimators": [50, 100, 200],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_depth": [2, 3],
            },
        ),
    }


def evaluate(y_true, y_pred, labels: list[int]) -> dict:
    """计算模型评价指标。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    # 允许相邻一个等级的误差：对成绩等级这种“有序类别”更有实际意义
    tolerance_accuracy = float(np.mean(np.abs(y_pred - y_true) <= 1))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(
            y_true, y_pred, average="macro", labels=labels, zero_division=0
        )), 4),
        "recall_macro": round(float(recall_score(
            y_true, y_pred, average="macro", labels=labels, zero_division=0
        )), 4),
        "f1_macro": round(float(f1_score(
            y_true, y_pred, average="macro", labels=labels, zero_division=0
        )), 4),
        "f1_weighted": round(float(f1_score(
            y_true, y_pred, average="weighted", labels=labels, zero_division=0
        )), 4),
        "tolerance_accuracy": round(tolerance_accuracy, 4),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).tolist(),
        "report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
    }


def original_feature_importance(pipeline: Pipeline, columns: list[str]) -> dict:
    """把独热编码后的特征重要性汇总回原始字段。

    OneHotEncoder 之后特征名形如 "17_4"，汇总时按 "17" 归组求和，
    这样图表展示的是“哪个原始字段更重要”。
    """
    classifier = pipeline.named_steps["classifier"]
    if not hasattr(classifier, "feature_importances_"):
        return {}
    encoder = pipeline.named_steps["encoder"]
    names = encoder.get_feature_names_out(columns)
    importance = {}
    for name, value in zip(names, classifier.feature_importances_):
        source = str(name).split("_")[0]
        importance[source] = importance.get(source, 0.0) + float(value)
    total = sum(importance.values()) or 1.0
    return {
        key: round(value / total, 4)
        for key, value in sorted(
            importance.items(), key=lambda item: item[1], reverse=True
        )
    }


def train_one_config(df: pd.DataFrame, feature_set: str, target_mode: str) -> dict:
    """训练并评估一种配置下的全部候选模型。"""
    X_train, X_test, y_train, y_test, columns = dp.split_data(
        df, feature_set=feature_set, target_mode=target_mode
    )
    labels = list(range(len(dp.target_names(target_mode))))
    cv = RepeatedStratifiedKFold(
        n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE
    )

    results = {}
    best_name, best_score, best_pipeline, best_params = None, -1.0, None, None

    for name, (pipeline, grid) in build_candidates(len(columns)).items():
        # 同时记录交叉验证的准确率与宏平均 F1，以宏平均 F1 作为选型依据
        search = GridSearchCV(
            pipeline, grid, cv=cv, n_jobs=-1,
            scoring={
                "combined": COMBINED_SCORER,
                "accuracy": "accuracy",
                "f1_macro": "f1_macro",
            },
            refit=SELECTION_SCORE,
        )
        search.fit(X_train, y_train)
        prediction = search.predict(X_test)
        metrics = evaluate(y_test, prediction, labels)
        index = search.best_index_          # 交叉验证中表现最好的那组超参数
        cv_f1 = float(search.cv_results_["mean_test_f1_macro"][index])
        cv_accuracy = float(search.cv_results_["mean_test_accuracy"][index])
        cv_combined = float(search.cv_results_["mean_test_combined"][index])
        results[name] = {
            "cv_combined": round(cv_combined, 4),
            "cv_f1_macro": round(cv_f1, 4),
            "cv_accuracy": round(cv_accuracy, 4),
            "best_params": search.best_params_,
            "test_metrics": metrics,
        }
        print(
            f"    {name:<4s} 综合得分={cv_combined:.3f}  交叉验证准确率={cv_accuracy:.3f}  "
            f"交叉验证宏F1={cv_f1:.3f}  "
            f"测试集准确率={metrics['accuracy']:.3f}  "
            f"测试集宏F1={metrics['f1_macro']:.3f}"
        )
        if cv_combined > best_score:
            best_name, best_score = name, cv_combined
            best_pipeline, best_params = search.best_estimator_, search.best_params_

    # 额外训练一棵固定结构的决策树，专门用于结构图与特征重要性展示
    tree_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ("classifier", DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=2,
            random_state=RANDOM_STATE, class_weight="balanced",
        )),
    ]).fit(X_train, y_train)
    tree_accuracy = float(accuracy_score(y_test, tree_pipeline.predict(X_test)))

    return {
        "feature_set": feature_set,
        "target_mode": target_mode,
        "columns": columns,
        "labels": dp.target_names(target_mode),
        "best_model": best_name,
        "best_cv_score": round(best_score, 4),
        "cv_accuracy": results[best_name]["cv_accuracy"],
        "best_params": best_params,
        "best_metrics": results[best_name]["test_metrics"],
        "model_results": results,
        "split": {
            "train_size": int(len(y_train)),
            "test_size": int(len(y_test)),
            "train_distribution": {int(k): int(v) for k, v in
                                   y_train.value_counts().sort_index().items()},
            "test_distribution": {int(k): int(v) for k, v in
                                  y_test.value_counts().sort_index().items()},
        },
        "feature_importance": original_feature_importance(best_pipeline, columns),
        "tree": {
            "pipeline": tree_pipeline,
            "estimator": tree_pipeline.named_steps["classifier"],
            "test_accuracy": round(tree_accuracy, 4),
            "max_depth": 4,
            "min_samples_leaf": 2,
            "feature_names": tree_pipeline.named_steps["encoder"].get_feature_names_out(
                columns
            ).tolist(),
            "tree_": tree_pipeline.named_steps["classifier"].tree_,
            "classes": tree_pipeline.named_steps["classifier"].classes_.tolist(),
            "feature_importance": original_feature_importance(tree_pipeline, columns),
        },
        "pipeline": best_pipeline,
    }


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    started = time.time()

    df = dp.load_data()
    print(f"数据集：{df.shape[0]} 条记录，{df.shape[1]} 列")
    print(f"目标变量：GRADE，8 个等级分布：{df['GRADE'].value_counts().sort_index().to_dict()}\n")

    artifacts = {}
    summary = {
        "dataset": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "grade_distribution": {
                int(k): int(v) for k, v in
                df["GRADE"].value_counts().sort_index().items()
            },
            "grade_names": dp.GRADE_NAMES,
        },
        "feature_sets": {
            key: {"name": value["name"], "columns": value["columns"]}
            for key, value in dp.FEATURE_SETS.items()
        },
        "configs": {},
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    for feature_set, target_mode in CONFIGS:
        key = f"{feature_set}_{target_mode}"
        print(f"[{key}] 特征={dp.FEATURE_SETS[feature_set]['name']}，"
              f"预测粒度={dp.GRADE_GROUP_DESC[target_mode]}")
        result = train_one_config(df, feature_set, target_mode)
        best = result["best_model"]
        test_acc = result["best_metrics"]["accuracy"]
        print(f"  → 最优模型：{best}（交叉验证综合得分 {result['best_cv_score']:.3f}，"
              f"测试集准确率 {test_acc:.3f}，测试集宏F1 {result['best_metrics']['f1_macro']:.3f}）\n")

        artifacts[key] = {
            "pipeline": result["pipeline"],
            "tree": {k: v for k, v in result["tree"].items() if k != "tree_"},
            "tree_estimator": result["tree"]["estimator"],
            "tree_object": result["tree"]["tree_"],
            "tree_classes": result["tree"]["classes"],
            "columns": result["columns"],
            "feature_set": feature_set,
            "target_mode": target_mode,
            "best_model": best,
        }
        summary["configs"][key] = {
            key: value for key, value in result.items()
            if key not in {"pipeline", "tree"}
        }
        summary["configs"][key]["tree"] = {
            "test_accuracy": result["tree"]["test_accuracy"],
            "max_depth": result["tree"]["max_depth"],
            "min_samples_leaf": result["tree"]["min_samples_leaf"],
            "feature_importance": result["tree"]["feature_importance"],
        }

    joblib.dump(artifacts, MODELS_PATH)
    METRICS_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 60)
    print(f"全部模型已保存：{MODELS_PATH}")
    print(f"评估指标已保存：{METRICS_PATH}")
    print(f"耗时：{time.time() - started:.1f} 秒")

    print("\n各配置最优模型汇总：")
    rows = [
        {
            "特征方案": dp.FEATURE_SETS[cfg["feature_set"]]["name"],
            "预测粒度": dp.GRADE_GROUP_DESC[cfg["target_mode"]].split("（")[0],
            "最优模型": cfg["best_model"],
            "交叉验证综合得分": cfg["best_cv_score"],
            "测试集准确率": cfg["best_metrics"]["accuracy"],
            "宏平均F1": cfg["best_metrics"]["f1_macro"],
            "相邻一档准确率": cfg["best_metrics"]["tolerance_accuracy"],
        }
        for cfg in summary["configs"].values()
    ]
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
