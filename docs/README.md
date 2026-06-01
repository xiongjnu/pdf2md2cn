# PDF2MD — PDF 自动转双语 HTML 流水线

## 概述

将专业 PDF 书籍（含大量公式和图表）自动化转为可分享的双语 HTML 页面。

**处理流程**：PDF → MinerU(含公式 MD) → AI 翻译(中文) → 双语 HTML

## 系统要求

- macOS（Apple Silicon M4 实测通过）
- Python 3.10+
- 内存 16GB+（推荐 32GB+）
- Ollama 服务（运行翻译模型，如 qwen3:30b）

## 安装

### 1. 创建虚拟环境

```bash
cd pdf2md
python3 -m venv .venv
source .venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 安装 MinerU（Mac M4 注意事项）

MinerU 在 Apple Silicon 上可以运行，但需注意 ARM 兼容性：

```bash
pip install -U "mineru[core]"
```

验证 MPS 加速可用：

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
# 应输出 True
```

模型权重首次运行时自动下载（约 5GB），请保持网络畅通。

### 4. 启动 Ollama

```bash
ollama pull qwen3:30b
```

## 使用

### 启动 Streamlit UI

```bash
cd pdf2md
source .venv/bin/activate
streamlit run app/streamlit_app.py
```

### 自动化流水线

1. 将 PDF 放入 `data/watch/` 目录
2. 在 Streamlit 界面点击「启动引擎」
3. 自动完成：PDF → MD → 翻译 → HTML
4. 在 `data/output/` 获取结果

### 结果目录

```
data/output/
├── .pipeline_state.json       # 处理状态
├── book_chapter1/
│   ├── chapter1.md
│   ├── chapter1_qwen3_zh.md
│   ├── chapter1.html
│   └── chapter1_qwen3_zh.html
```

## 常见问题

**MinerU 安装失败（sgl-kernel 错误）**

用 `pip install "mineru[core]"` 而非 `mineru[full]`。

**首次运行很慢**

初次需下载模型权重（~5GB）。

**Ollama 连接失败**

确认服务已启动：`curl http://localhost:11434/api/tags`

**公式检查**

运行 `python tools/check_errors.py data/output/` 检测公式错误。
