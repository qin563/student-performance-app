# 大学生学习表现智能分析系统（部署用最小运行集）

本目录只包含部署到 Streamlit Community Cloud 所需的文件，报告、PPT、讲稿、截图均未包含。

## 文件说明

- `main.py`：Streamlit 应用入口（5 个页面）
- `data_processing.py`、`visualization.py`：数据处理与图表
- `train_model.py`：训练脚本（服务器上不需要运行，模型已随包提供）
- `data/student_performance.csv`：数据集
- `model/models.pkl`、`model/metrics.json`：已训练好的模型与指标
- `requirements.txt`：Python 依赖
- `packages.txt`：系统依赖（中文字体，缺少会导致图表中文变方块）
- `.streamlit/config.toml`：主题与服务器配置

## 本地运行

```bash
pip install -r requirements.txt
streamlit run main.py
```

## 部署到 Streamlit Community Cloud

1. 把本目录内容推到 GitHub 仓库（根目录就是这些文件）。
2. 打开 https://share.streamlit.io ，用 GitHub 登录。
3. New app → 选择仓库、分支 `main`、主文件路径 `main.py`。
4. Advanced settings 里把 Python 版本选为 3.12。
5. Deploy，等待 2~5 分钟。

## 注意

- `packages.txt` 里的 `fonts-wqy-microhei` 不能删，否则图表中文会显示成方块。
- 免费版内存 1GB、长时间无人访问会自动休眠，重新访问时需等待唤醒。
- 部署后的链接是公开的；如需限制访问，需自行在反向代理层加鉴权。
