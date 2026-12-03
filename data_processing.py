"""数据读取、字段说明与数据集划分模块。

本模块集中管理：
1. 数据集路径与原始数据的读取；
2. 30 个原始字段的中文名称、编码含义（依据 UCI 官方变量说明核对）；
3. 特征方案（学习行为特征 / 扩展特征 / 全部特征）；
4. 目标变量 GRADE 的两种表示方式（8 个原始等级、4 档合并等级）；
5. 分层抽样划分训练集与测试集。

所有其他模块（训练、可视化、网页界面）都从这里获取字段定义，
保证特征顺序和中文标签在所有地方完全一致。
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- 路径定义
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_performance.csv"
MODEL_DIR = BASE_DIR / "model"

# ---------------------------------------------------------------- 目标变量
# UCI 数据集将期末成绩编码为 0~7，对应土耳其高校的字母等级
GRADE_NAMES = ["Fail", "DD", "DC", "CC", "CB", "BB", "BA", "AA"]
GRADE_NAMES_CN = [
    "不及格 (Fail)",
    "DD",
    "DC",
    "CC",
    "CB",
    "BB",
    "BA",
    "AA",
]

# 4 档合并方案：把相邻的 8 个字母等级合并为 4 个粗粒度档位，
# 用于解决“类别多、每类样本少”导致模型难以区分相邻等级的问题
GRADE_GROUP_EDGES = [-1, 0, 3, 5, 7]
GRADE_GROUP_LABELS = [0, 1, 2, 3]
GRADE_GROUP_NAMES = ["不及格", "及格", "良好", "优秀"]
GRADE_GROUP_DESC = {
    "8": "8 个原始等级（Fail、DD、DC、CC、CB、BB、BA、AA）",
    "4": "4 档合并等级（不及格=0，及格=1-3，良好=4-5，优秀=6-7）",
}

# ---------------------------------------------------------------- 字段说明
# 编号与 CSV 中的列名一致（CSV 第 1 列是学号，第 2~31 列是编号 1~30 的字段）
# 每个字段包含：中文名称、所属类别、取值含义、是否适合作为学习行为特征
FEATURE_INFO = {
    "1": {"name": "年龄", "group": "个人情况",
          "options": {1: "18-21 岁", 2: "22-25 岁", 3: "26 岁以上"}},
    "2": {"name": "性别", "group": "个人情况",
          "options": {1: "女", 2: "男"}},
    "3": {"name": "高中类型", "group": "个人情况",
          "options": {1: "私立", 2: "公立", 3: "其他"}},
    "4": {"name": "奖学金类型", "group": "个人情况",
          "options": {1: "无", 2: "25%", 3: "50%", 4: "75%", 5: "全额"}},
    "5": {"name": "是否兼职", "group": "个人情况",
          "options": {1: "是", 2: "否"}},
    "6": {"name": "是否参加文体活动", "group": "个人情况",
          "options": {1: "是", 2: "否"}},
    "7": {"name": "是否恋爱", "group": "个人情况",
          "options": {1: "是", 2: "否"}},
    "8": {"name": "月收入", "group": "个人情况",
          "options": {1: "135-200 美元", 2: "201-270 美元", 3: "271-340 美元",
                      4: "341-410 美元", 5: "410 美元以上"}},
    "9": {"name": "上学交通方式", "group": "个人情况",
          "options": {1: "公交", 2: "私家车/出租车", 3: "自行车", 4: "其他"}},
    "10": {"name": "住宿类型", "group": "个人情况",
           "options": {1: "租房", 2: "宿舍", 3: "与家人同住", 4: "其他"}},
    "11": {"name": "母亲学历", "group": "家庭情况",
           "options": {1: "小学", 2: "初中", 3: "高中", 4: "本科", 5: "硕士", 6: "博士"}},
    "12": {"name": "父亲学历", "group": "家庭情况",
           "options": {1: "小学", 2: "初中", 3: "高中", 4: "本科", 5: "硕士", 6: "博士"}},
    "13": {"name": "兄弟姐妹数量", "group": "家庭情况",
           "options": {1: "1 个", 2: "2 个", 3: "3 个", 4: "4 个", 5: "5 个及以上"}},
    "14": {"name": "父母婚姻状况", "group": "家庭情况",
           "options": {1: "已婚", 2: "离异", 3: "一方或双方去世"}},
    "15": {"name": "母亲职业", "group": "家庭情况",
           "options": {1: "退休", 2: "家庭主妇", 3: "政府职员", 4: "私企员工",
                       5: "自由职业", 6: "其他"}},
    "16": {"name": "父亲职业", "group": "家庭情况",
           "options": {1: "退休", 2: "政府职员", 3: "私企员工", 4: "自由职业", 5: "其他"}},
    "17": {"name": "每周学习时长", "group": "学习行为",
           "options": {1: "几乎不学", 2: "5 小时以下", 3: "6-10 小时",
                       4: "11-20 小时", 5: "20 小时以上"}},
    "18": {"name": "非专业读物阅读频率", "group": "学习行为",
           "options": {1: "从不", 2: "偶尔", 3: "经常"}},
    "19": {"name": "专业书籍/期刊阅读频率", "group": "学习行为",
           "options": {1: "从不", 2: "偶尔", 3: "经常"}},
    "20": {"name": "是否参加院系研讨会", "group": "学习行为",
           "options": {1: "是", 2: "否"}},
    "21": {"name": "项目/活动对成绩的影响", "group": "学习行为",
           "options": {1: "积极", 2: "消极", 3: "中性"}},
    "22": {"name": "上课出勤情况", "group": "学习行为",
           "options": {1: "总是出勤", 2: "有时出勤", 3: "从不出勤"}},
    "23": {"name": "期中备考方式（自习形式）", "group": "学习行为",
           "options": {1: "独自复习", 2: "与同学一起", 3: "不适用"}},
    "24": {"name": "期中备考方式（复习节奏）", "group": "学习行为",
           "options": {1: "考前突击", 2: "学期中规律复习", 3: "从不复习"}},
    "25": {"name": "课堂记笔记习惯", "group": "学习行为",
           "options": {1: "从不记", 2: "有时记", 3: "总是记"}},
    "26": {"name": "课堂听讲情况", "group": "学习行为",
           "options": {1: "从不听讲", 2: "有时听讲", 3: "总是听讲"}},
    "27": {"name": "课堂讨论的促进作用", "group": "学习行为",
           "options": {1: "从不", 2: "有时", 3: "总是"}},
    "28": {"name": "对翻转课堂的评价", "group": "学习行为",
           "options": {1: "没用", 2: "有用", 3: "未参与"}},
    "29": {"name": "上学期累计绩点", "group": "学业基础",
           "options": {1: "2.00 以下", 2: "2.00-2.49", 3: "2.50-2.99",
                       4: "3.00-3.49", 5: "3.49 以上"}},
    "30": {"name": "预期毕业累计绩点", "group": "学业基础",
           "options": {1: "2.00 以下", 2: "2.00-2.49", 3: "2.50-2.99",
                       4: "3.00-3.49", 5: "3.49 以上"}},
}

# 训练模型只用编号 1~30 的字段（学号、课程编号不参与建模）
ALL_FEATURES = [str(i) for i in range(1, 31)]

# 8 个核心学习行为特征：与学习过程直接相关，是本系统分析的重点
BEHAVIOR_FEATURES = ["17", "19", "22", "24", "25", "26", "27", "21"]

# 扩展特征：学习行为 + 学业基础（上学期绩点、预期绩点）
EXTENDED_FEATURES = BEHAVIOR_FEATURES + ["29", "30"]

FEATURE_SETS = {
    "behavior": {
        "name": "学习行为特征（8 个）",
        "columns": BEHAVIOR_FEATURES,
        "desc": "每周学习时长、专业阅读、出勤、备考、笔记、听讲、讨论、活动影响",
    },
    "extended": {
        "name": "学习行为 + 学业基础（10 个）",
        "columns": EXTENDED_FEATURES,
        "desc": "在 8 个学习行为特征基础上，加入上学期绩点和预期毕业绩点",
    },
    "full": {
        "name": "全部特征（30 个）",
        "columns": ALL_FEATURES,
        "desc": "包含个人情况、家庭情况、学习行为与学业基础的全部字段",
    },
}

# 默认使用“全部特征 + 4 档合并”：在交叉验证中综合得分最高，适合作为系统默认模型
DEFAULT_FEATURE_SET = "full"
DEFAULT_TARGET_MODE = "4"


# ---------------------------------------------------------------- 数据读取
def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """读取 CSV 数据集，并把数字字段统一转换为整型。"""
    df = pd.read_csv(path, encoding="utf-8-sig")
    for column in ALL_FEATURES + ["GRADE"]:
        df[column] = df[column].astype(int)
    return df


def make_target(df: pd.DataFrame, mode: str = DEFAULT_TARGET_MODE) -> pd.Series:
    """根据预测粒度生成目标变量。

    mode="8"：保留原始的 8 个成绩等级；
    mode="4"：合并为 4 档（不及格 / 及格 / 良好 / 优秀）。
    """
    if mode == "8":
        return df["GRADE"].astype(int)
    if mode == "4":
        target = pd.cut(
            df["GRADE"],
            bins=GRADE_GROUP_EDGES,
            labels=GRADE_GROUP_LABELS,
        )
        return target.astype(int)
    raise ValueError("预测粒度只能是 '8' 或 '4'")


def split_data(
    df: pd.DataFrame,
    feature_set: str = DEFAULT_FEATURE_SET,
    target_mode: str = DEFAULT_TARGET_MODE,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """按 8:2 分层抽样划分训练集和测试集。

    返回 (X_train, X_test, y_train, y_test, feature_columns)。
    """
    columns = FEATURE_SETS[feature_set]["columns"]
    X = df[columns]
    y = make_target(df, target_mode)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, columns


def target_names(mode: str = DEFAULT_TARGET_MODE) -> list[str]:
    """返回目标类别的中文名称列表。"""
    if mode == "8":
        return GRADE_NAMES
    if mode == "4":
        return GRADE_GROUP_NAMES
    raise ValueError("预测粒度只能是 '8' 或 '4'")


def target_names_cn(mode: str = DEFAULT_TARGET_MODE) -> list[str]:
    """返回目标类别的带中文说明的名称列表（用于图表坐标轴）。"""
    if mode == "8":
        return GRADE_NAMES_CN
    if mode == "4":
        return GRADE_GROUP_NAMES
    raise ValueError("预测粒度只能是 '8' 或 '4'")


def value_label(column: str, value: int) -> str:
    """把字段编码值翻译成中文含义，例如 17:4 -> '11-20 小时'。"""
    options = FEATURE_INFO.get(column, {}).get("options", {})
    return options.get(int(value), str(value))


def feature_table() -> pd.DataFrame:
    """生成字段说明表，供网页界面展示。"""
    rows = [
        {
            "字段编号": code,
            "字段名称": info["name"],
            "所属类别": info["group"],
            "取值含义": "；".join(
                f"{key}: {label}" for key, label in info["options"].items()
            ),
        }
        for code, info in FEATURE_INFO.items()
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = load_data()
    print("数据集规模：", data.shape)
    print("字段列表：", data.columns.tolist())
    for key, item in FEATURE_SETS.items():
        print(f"{item['name']}：{item['columns']}")

    X_train, X_test, y_train, y_test, columns = split_data(data)
    print("\n训练集：", X_train.shape, "测试集：", X_test.shape)
    print("训练集等级分布：\n", y_train.value_counts().sort_index())
    print("测试集等级分布：\n", y_test.value_counts().sort_index())
