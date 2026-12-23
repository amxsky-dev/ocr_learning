# 架构演进复盘：从教学沙箱到实用智能 OCR 识别系统

## 1. 升级背景与第一性原理剖析

在完成 V1–V5 五代 OCR 核心算法（传统投影切分+CNN、CRNN+CTC、Seq2Seq+Attention、CNN+Transformer+STN、ViT/TrOCR）的构建后，项目已具备极佳的算法教学深度，但在真实应用落地时仍面临四个结构性鸿沟：

1. **词表与场景受限**：V1–V5 本地模型均在在线合成的小词表（纯数字或 15 字符日期/编号）上训练，无法直接识别真实文档中的数千常用中文汉字、英文与复杂多行排版。
2. **缺少完整系统闭环**：缺少真实 OCR 业务必需的“批量图片/PDF 输入 → 预处理与 ROI 裁剪 → 文本检测与识别 → 置信度过滤与人工校对 → 多格式导出 → 历史持久化检索”闭环。
3. **推理与 UI 紧耦合**：旧版各页面直接内联模型加载、前向传播与解码代码，导致不同架构之间无法同图横向对比，也难以编写自动化单测。
4. **跨代接口漂移缺陷**：Phase 10 将 `unified_enhance_image()` 返回值升级为 `dict` 后，V2/V3/V5 页面未同步适配，存在运行时类型异常。

本次升级确立了 **“实用 OCR 识别系统 + 算法演进实验室”双轨架构**：主入口服务真实场景的通用中英文与 PDF 识别，同时完整保留并修复 V1–V5 实验室，并通过**多模型横向对比评测台**把工业级引擎与自研演进模型有机串联起来。

---

## 2. 核心分层设计与技术选型权衡

### 2.1 解耦 `core/` 服务层（UI 与算法边界清晰）

新增纯 Python 服务层 `core/`，不依赖任何 Streamlit 状态，保证全部核心能力均可被 `pytest` 独立验证，未来亦可零成本复用于 FastAPI 或 CLI：

| 模块 | 职责 | 关键设计决策 |
| :--- | :--- | :--- |
| `core/schemas.py` | `OCRBox` / `OCRResult` 统一数据结构与 CER 计算 | `filter_by_confidence()` 基于已推理结果做纯内存过滤，UI 拖动置信度阈值滑块零延迟且不重复推理 |
| `core/engines.py` | 统一推理适配层（RapidOCR + V1–V5 + TrOCR） | 通过单例缓存 `_ENGINE_CACHE` 避免重复加载 ONNX/PyTorch 权重；对 V4/V5 自动从权重键名反推 Transformer 层数，杜绝形状失配报错；实验室重训练后主动调用 `clear_engine_cache()` 刷新 |
| `core/pdf_processor.py` | 基于 PyMuPDF (`fitz`) 的 PDF 逐页渲染 | 零 Poppler 外部二进制依赖，支持 72–300 DPI 控制与 1-based 页码闭区间切片 |
| `core/exporter.py` | TXT / JSON / Markdown 多格式导出 | JSON 完整保留四点多边形坐标与逐框置信度；Markdown 自动生成汇总指标表与正文代码块 |
| `core/history_store.py` | 本地 SQLite (`data/ocr_history.db`) 持久化 | 仅保存等比压缩至 `<=480px` 的 JPEG Base64 缩略图与结构化框 JSON，避免批量 PDF 识别导致数据库膨胀 |

### 2.2 关键选型取舍

1. **通用中英文主引擎：RapidOCR (`rapidocr-onnxruntime`)**
   - 内置 PP-OCRv4 检测 + 方向分类 + 识别 ONNX 模型，依赖极简（复用已有 `onnxruntime`），避免了 PaddlePaddle 与 PyTorch 混合环境常见的 DLL/CUDA 冲突，开箱即可精准识别中英文与复杂多行文档。
2. **自定义 ROI 裁剪：Streamlit 原生双端滑块 + 实时红框压暗预览**
   - 相比第三方前端拖拽插件（如 `streamlit-cropper`），零额外前端组件依赖，在 Streamlit 1.55+ 下零样式兼容风险，符合 KISS 原则。
3. **隐藏 Streamlit 原生 `pages/` 侧边栏导航**
   - 通过 `.streamlit/config.toml` 设置 `showSidebarNavigation = false`，避免 Streamlit 自动把模块函数型 `pages/*.py` 暴露为空白二级页，所有路由统一由 `app.py` 双轨分发器掌控。

---

## 3. 历史隐患修复

- 修复 `pages/v2_crnn_ctc.py`、`pages/v3_seq2seq_attn.py`、`pages/v5_vit_ocr.py` 调用 `unified_enhance_image()` 未提取 `["image"]` 导致的 `TypeError`。
- 在 V1–V5 侧边栏重训练完成回调中同步清理 `core.engines` 推理缓存，保证新训练权重在“工作台”与“评测台”即时生效。
- 修复 `README.md` 底部失效文档链接并补齐 `requirements.txt` 与 `.gitignore` 运行期数据隔离规则。

---

## 4. 三轮系统迭代演进复盘（Phase 13–15）

在完成双轨基座（Phase 12）之后，项目继续完成了三轮聚焦真实业务痛点的深度迭代：

### 第 1 轮迭代：智能版面同行重排与结构化信息抽取 (`core/postprocessor.py`, `core/exporter.py`)
- **解决痛点**：原始检测框直接 `\n` 拼接会导致同行左右栏被拆散；纯文本结果难以直接对接财务、政务与物流系统。
- **核心落地**：
  - 实现基于纵坐标聚类与垂直交并比的 `reconstruct_layout_lines()` 与二维表格还原 `extract_table_rows()`；
  - 实现 4 套场景抽取模板（`auto` / `invoice` / `id_card` / `logistics`），包含国标 GB 11643-1999 18 位身份证校验位算法，并修复了内嵌时间字符串（如 `12:30`）被误识别为 KV 对的边界缺陷；
  - 新增带 UTF-8 BOM 的 Excel 兼容 `export_csv()` 与 `export_structured_json()`，升级工作台支持 5 格式一键导出。

### 第 2 轮迭代：图像质量自动诊断、高级文档增强与 FastAPI REST 服务 (`utils/image_processing.py`, `api/server.py`)
- **解决痛点**：真实拍照文档常受暗色背景、纸面阴影与失焦模糊困扰；原有系统仅支持 Web 人工操作，无法被外部脚本与业务系统集成。
- **核心落地**：
  - 新增 `assess_image_quality()`（拉普拉斯清晰度、亮度、对比度、暗底与阴影不均自动预警）、形态学背景除法去阴影 `remove_document_shadow()`、暗底自动反色 `auto_invert_if_dark()`、非锐化掩模锐化 `sharpen_image()` 以及超大图像 `max_side=3200` 内存保护；
  - 新增解耦式 FastAPI 服务 `api/server.py`（`/health`、`/api/v1/engines`、`/api/v1/ocr/image`、`/api/v1/ocr/pdf`、`/api/v1/benchmark`、`/api/v1/history`），全部复用 `core/` 层零重复代码。

### 第 3 轮迭代：6 大退化场景批量基准套件、历史校对看板与离线 CLI (`core/benchmark_suite.py`, `core/history_store.py`, `cli.py`)
- **解决痛点**：单图评测存在偶然性；历史记录缺少人工校对回写与用量洞察；大批量本地文件夹离线处理缺乏命令行入口。
- **核心落地**：
  - 新增 `core/benchmark_suite.py`，确定性生成 6 大退化挑战样本（干净数字、日期编号、7.5° 倾斜、高斯噪点、阴影文档、暗底中英混合），量化统计平均字符准确率、完全匹配率、P50/P95 延迟，并在评测页渲染 **场景 × 引擎热力图**；
  - 扩展 `HistoryStore` 增加 `update_record_text()` 人工校对保存与 `get_analytics()` 聚合统计，升级历史页新增性能分析看板与批量导出；
  - 新增离线批量工具 `cli.py`，支持混合文件夹/PDF/自动增强/结构化抽取/落库与 5 格式导出；
  - 完成全库代码与资源审计，顺带修复了旧版 `pages/v1_traditional.py` 与 `pages/v2_crnn_ctc.py` 遗漏 `plt.close(fig)` 的内存泄漏隐患。

---

## 5. 验证体系

构建了覆盖 5 个测试文件的完整 `pytest` 自动化防线：
- `tests/test_core_pipeline.py`：核心服务层、RapidOCR 中英文、PDF 与 V1–V5 本地权重推理（8 项）
- `tests/test_iteration1_postprocessor.py`：版面同行重排、身份证国标校验、4 模板抽取与 CSV/结构化导出（4 项）
- `tests/test_iteration2_quality_and_api.py`：质量诊断、去阴影、暗底反色与 FastAPI 全链路接口/错误码验证（2 项）
- `tests/test_iteration3_cli_and_suite.py`：6 场景批量套件、历史校对与聚合统计、混合文件夹 CLI 批量执行（3 项）
- `tests/test_ui_smoke.py`：基于 `streamlit.testing.v1.AppTest` 覆盖工作台演示识别、单图评测运行、历史页与 V1–V5 全部实验页无异常渲染（3 项）
