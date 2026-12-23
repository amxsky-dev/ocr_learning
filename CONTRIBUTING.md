# 贡献指南

感谢你对 **OCR 识别系统** 的关注与贡献。为保证仓库整洁与持续集成稳定，提交改动前请遵循以下约定。

## 开发环境准备

```bash
git clone https://github.com/sky666svip-beep/ocr_learning.git
cd ocr_learning
pip install -r requirements.txt
```

## 目录边界约定

- `core/`：纯 Python 核心识别、后处理、PDF 渲染、导出与 SQLite 历史存储层，不依赖 Streamlit UI。
- `api/`：FastAPI REST 接口层，直接复用 `core/` 能力。
- `pages/` 与 `app.py`：Streamlit Web 展示层；保持界面克制简洁，不在界面代码与 `README.md` 中使用 Emoji 图标。
- `tests/`：`pytest` 自动化测试套件，覆盖核心服务、API、CLI 与无头 UI 冒烟测试。

## 本地验证

提交 PR 前请至少在本地运行全量测试：

```bash
python -m pytest -v
```

## 分支与提交规范

1. 从 `main` 分支切出特性或修复分支（如 `feat/table-export`、`fix/pdf-dpi`）。
2. 提交信息建议采用 Conventional Commits 风格，例如：
   - `feat: 新增发票抬头结构化抽取字段`
   - `fix: 修复 Linux 无头环境字体回退异常`
   - `docs: 补充 Streamlit Cloud 部署说明`
   - `ci: 配置 GitHub Actions 自动测试工作流`
3. 禁止提交本地模型权重文件（`*.pth`）、运行期数据库（`data/*.db`）与缓存目录（已在 `.gitignore` 屏蔽）。
4. 推送分支并提交 Pull Request，确保 GitHub Actions CI 检查全部通过。
