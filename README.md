# OCR 识别系统

[![CI](https://github.com/sky666svip-beep/ocr_learning/actions/workflows/ci.yml/badge.svg)](https://github.com/sky666svip-beep/ocr_learning/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F5C5C.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B.svg)](app.py)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](api/server.py)

本项目基于 Python、Streamlit、FastAPI、RapidOCR (PP-OCRv4 ONNX)、PyTorch、PyMuPDF 与 SQLite 实现，包含通用中英文图片/PDF 识别工作台、REST API 接口、离线批量命令行工具，以及 V1–V5 OCR 算法实验页面。

## 系统架构

![系统分层架构图](docs/images/system_architecture.png)

## 界面与功能说明

### 1. 识别工作台 (`pages/ocr_workbench.py`)

![识别工作台与检测框可视化](docs/images/ocr_workbench.png)

- 支持单张/多张图片（PNG、JPG、JPEG、BMP、WEBP）与 PDF 文档（可设 DPI 与页码范围）识别。
- 自动评估首图分辨率、拉普拉斯清晰度、亮度、暗底状态与光照不均。
- 提供暗底自动反色、形态学去阴影、霍夫倾斜校正、中值滤波、CLAHE 对比度增强、非锐化掩模锐化、Otsu 二值化及百分比 ROI 区域裁剪。
- 支持检测框叠加显示、置信度阈值过滤、版面同行重排与多列表格行还原。
- 内置 4 套结构化字段抽取规则：通用键值对与实体、发票/财务单据、身份证（含 GB 11643-1999 校验位验证）、车牌与物流运单。
- 支持导出 TXT、JSON、Markdown、带 UTF-8 BOM 的 CSV 及结构化 JSON。

### 2. 多模型横向评测 (`pages/model_benchmark.py`)

![多模型横向评测配置界面](docs/images/model_benchmark.png)

![6 类退化场景基准评测准确率矩阵](docs/images/benchmark_suite_heatmap.png)

- 单图对比：在同一输入图上对比 RapidOCR 与本地 V1–V5 模型，输出识别文本、检测框数、置信度、耗时，并支持输入参考真值计算 `1 - CER` 字符准确率。
- 批量场景套件：在 6 类固定退化样本（纯数字、日期编号、倾斜畸变、高斯噪点、光照阴影、暗底中英混合）上统计平均准确率、完全匹配率及 P50/P95 延迟，并输出场景与引擎准确率矩阵。

### 3. 历史记录管理 (`pages/history_manager.py`)
- 使用本地 SQLite (`data/ocr_history.db`) 存储识别记录与压缩缩略图。
- 支持按关键词、引擎与来源类型检索，支持查看详情、人工修改并保存校对文本、单条或批量导出，以及引擎调用次数与耗时趋势统计。

### 4. REST API 与命令行工具
- `api/server.py`：基于 FastAPI 提供 `/health`、`/api/v1/engines`、`/api/v1/ocr/image`、`/api/v1/ocr/pdf`、`/api/v1/benchmark` 与 `/api/v1/history` 接口。
- `cli.py`：支持对单张图片、PDF 或目录执行离线批量识别、自动预处理、结构化抽取与多格式导出。

### 5. 算法演进实验 (`pages/v1_traditional.py` ~ `pages/v5_vit_ocr.py`)

![算法演进实验室 V4 多行切分与 CTC-Attention 双分支对齐](docs/images/v4_lab_alignment.png)

- V1：传统投影切分 + SimpleDigitCNN 单字符分类
- V2：CRNN + CTC 序列识别
- V3：Seq2Seq + Bahdanau Attention
- V4：CNN + Transformer Encoder + CTC/Attention 联合训练（可选 STN）
- V5：微型 ViT-OCR 与 HuggingFace TrOCR 推理

## 目录结构

```text
ocr_learning/
├── .github/
│   ├── workflows/ci.yml        # GitHub Actions 自动化 pytest 工作流
│   ├── ISSUE_TEMPLATE/         # Bug 报告与功能建议模板
│   └── PULL_REQUEST_TEMPLATE.md
├── .streamlit/config.toml      # Streamlit 主题与导航配置
├── app.py                      # Streamlit 入口与侧边栏路由
├── cli.py                      # 离线批量识别命令行工具
├── requirements.txt            # Python 依赖清单
├── packages.txt                # Streamlit Cloud 系统级依赖（OpenCV 无头库与中文字体）
├── LICENSE                     # MIT 开源协议
├── CONTRIBUTING.md             # 贡献指南
├── api/
│   └── server.py               # FastAPI 接口服务
├── core/
│   ├── schemas.py              # OCRBox / OCRResult 数据结构与 CER 计算
│   ├── engines.py              # RapidOCR、V1–V5 与 TrOCR 统一推理适配层
│   ├── postprocessor.py        # 版面同行重排、表格还原与结构化字段抽取
│   ├── benchmark_suite.py      # 6 类退化场景批量基准评测
│   ├── pdf_processor.py        # PyMuPDF PDF 逐页渲染
│   ├── exporter.py             # TXT / JSON / Markdown / CSV / 结构化 JSON 导出
│   └── history_store.py        # SQLite 历史存储、检索、校对与聚合统计
├── pages/                      # Streamlit 页面模块（系统页 + V1–V5 实验页）
├── models/                     # V1–V5 PyTorch 网络定义与权重文件
├── utils/
│   ├── image_processing.py     # 图像质量评估、预处理、ROI 裁剪、跨平台字体与框绘制
│   ├── ui_theme.py             # Web 界面 CSS 样式与排版组件
│   └── data_generator.py       # 实验训练用合成数据生成器
├── tests/                      # pytest 自动化测试用例
├── docs/
│   ├── images/                 # README 界面截图、架构图与基准评测图
│   └── *.md                    # 架构设计及迭代记录
└── train_*.py                  # V1–V5 训练脚本
```

## 安装与运行

安装依赖：

```bash
pip install -r requirements.txt
```

启动 Web 界面：

```bash
streamlit run app.py
```

启动 REST API 服务（接口文档位于 `http://127.0.0.1:8000/docs`）：

```bash
uvicorn api.server:app --host 127.0.0.1 --port 8000
```

使用命令行工具：

```bash
# 查看可用引擎
python cli.py --list-engines

# 对目录内图片与 PDF 执行识别并导出结构化 JSON
python cli.py -i ./samples -e rapidocr -f structured_json --extract invoice --auto-enhance -o out.json
```

运行测试：

```bash
python -m pytest -v
```

## 在线部署（Streamlit Community Cloud）

本项目已完成 Linux 无头环境与中文字体适配，可直接部署至 [Streamlit Community Cloud](https://share.streamlit.io/)：

1. 登录 Streamlit Community Cloud 并点击 **New app**，关联本 GitHub 仓库与 `main` 分支。
2. 将主入口文件（Main file path）设为 `app.py`，推荐 Python 版本选择 `3.11`。
3. 平台会自动读取根目录的 `packages.txt`（安装 `libgl1`、`libglib2.0-0` 解决无头 OpenCV 依赖，安装 `fonts-wqy-zenhei`、`fonts-dejavu-core` 保障中英文样张与图表渲染）以及 `requirements.txt`。
4. 部署完成后默认开箱启用 **RapidOCR (PP-OCRv4 ONNX)** 通用中英文识别工作台、批量场景基准评测与历史管理；V1–V5 自研实验模型可在对应实验页侧边栏直接发起在线训练，或将本地训练权重按需托管。

## 相关文档

- [OCR 系统架构与迭代记录](docs/ocr_system_architecture_review.md)
- [V1 传统切分架构记录](docs/v1_traditional_architecture_review.md)
- [V2 CRNN + CTC 架构记录](docs/v2_crnn_ctc_architecture_review.md)
- [V3 Seq2Seq + Attention 架构记录](docs/v3_seq2seq_attn_architecture_review.md)
- [V4 Transformer 联合架构记录](docs/v4_transformer_joint_architecture_review.md)
- [V5 ViT-OCR 架构记录](docs/v5_vit_ocr_architecture_review.md)
- [V1–V5 鲁棒性改进记录](docs/v1_v5_robustness_architecture_review.md)

## 参与贡献与开源协议

- 欢迎通过 Issue 反馈问题或提交 Pull Request，详见 [贡献指南](CONTRIBUTING.md)。
- 本项目基于 [MIT License](LICENSE) 开源。
