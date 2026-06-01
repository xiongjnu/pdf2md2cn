# PDF2MD

PDF 自动转双语 HTML 流水线。

## 工作目录

所有命令在 `/Users/xj/projectxjai/claude/code/pdf2md/` 下执行。

## 启动

```bash
source .venv/bin/activate
streamlit run app/streamlit_app.py
```

服务默认运行在 http://localhost:8502

## 项目约定

- `data/watch/` — 放入 PDF 触发自动流水线
- `data/output/` — 输出目录，按子目录结构镜像
- `pipeline/` — 三个处理步骤：convert → translate → html_render
- 翻译模型 qwen3:30b，context window 8192
- 状态通过 `data/output/.pipeline_state.json` 持久化，不依赖文件名

## 依赖要求

| 组件 | 说明 | 检查命令 |
|------|------|----------|
| Python 3.10+ | 主环境 | `python3 --version` |
| MinerU | PDF 转 Markdown | `which mineru` |
| Ollama 或外部 API | 翻译模型服务 | `curl http://localhost:11434` |

**模型支持两种方式：**
- **本地 Ollama**: 需安装 [Ollama](https://ollama.com) 并下载模型（如 `qwen3:30b`）
- **外部 API**: 支持 OpenAI 兼容格式（如 DeepSeek、OpenAI 等）

**环境变量配置（推荐用于生产环境）：**
```bash
# 外部 API（避免在 UI 中输入密钥）
export PDF2MD_API_KEY="your-api-key"
export PDF2MD_API_BASE="https://api.deepseek.com/v1"
export PDF2MD_API_MODEL="deepseek-chat"

# MinerU 路径（如不在 PATH 中）
export MINERU_PATH="/path/to/mineru"
```

## 目录结构

```
pdf2md/
├── app/
│   └── streamlit_app.py      # Streamlit UI + 流水线引擎
├── pipeline/
│   ├── __init__.py
│   ├── convert.py            # PDF → MD (MinerU 封装)
│   ├── translate.py          # MD → 中文 (Ollama API)
│   └── html_render.py        # MD → HTML (含 MathJax)
├── data/
│   ├── watch/                # 监控目录（放入 PDF 触发处理）
│   └── output/               # 输出目录
├── assets/
│   └── acousticwords.md      # 电声学术语表
└── CLAUDE.md                 # 本文档
```

## 已知问题

1. **MathJax CDN 依赖** ([html_render.py:36](pipeline/html_render.py#L36))
   - 使用 `cdn.jsdelivr.net` 加载
   - 离线环境无法渲染公式

## 故障排除

| 问题 | 原因 | 解决 |
|------|------|------|
| "找不到 mineru 命令" | MinerU 未安装或不在 PATH | `pip install mineru` 或 `export MINERU_PATH=/path/to/mineru` |
| "Ollama 连接失败" | Ollama 服务未启动 | `ollama serve` 或改用外部 API |
| 本地跑不动大模型 | 显存/内存不足 | 切换到外部 API（DeepSeek 等）|
| 翻译质量差 | 术语表未加载或模型问题 | 检查 `assets/acousticwords.md` 是否存在 |
| HTML 公式不显示 | 网络问题导致 CDN 加载失败 | 检查网络或改用本地 MathJax |
| 流水线卡住 | checkpoint 文件损坏 | 删除 `data/output/.checkpoint` 文件 |

## UI 功能

### 侧边栏配置
- **流水线阶段开关** - 可独立启用/禁用 convert/translate/html 三个阶段
- **翻译模型来源** - 切换本地 Ollama 或外部 API（OpenAI 格式）
- **连接测试** - 一键测试 Ollama 或外部 API 连通性
- **高级配置** - MinerU 路径、Ollama 地址自定义

### 文件管理（Tab 1）
- **卡片式展示** - 按目录分组显示待处理和已完成文件
- **批量模式** - 多选文件进行批量删除、重新处理、导出 ZIP
- **单个操作** - 删除文件、下载结果、排除/包含处理

### 术语表编辑器（Tab 4）
- 内置 Markdown 编辑器直接修改 `assets/acousticwords.md`
- 实时保存，无需重启服务

### 实时反馈
- **进度条** - 翻译阶段显示当前段数和进度
- **声音通知** - 任务完成时播放提示音和浏览器通知
- **日志面板** - 实时显示处理日志

## 改进建议

- [x] ~~MinerU 路径改为环境变量或自动探测~~ (已完成)
- [x] ~~Ollama 地址支持配置~~ (已完成)
- [x] ~~支持外部 API（DeepSeek/OpenAI）~~ (已完成)
- [x] ~~实时进度条~~ (已完成)
- [x] ~~文件卡片式管理~~ (已完成)
- [x] ~~批量操作~~ (已完成)
- [x] ~~文件夹导入预览~~ (已完成)
- [x] ~~术语表编辑器~~ (已完成)
- [x] ~~声音通知~~ (已完成)
- [ ] 预览面板 - 原文/译文对照预览
- [ ] MathJax 改为本地依赖或离线降级方案
- [ ] 添加健康检查端点
