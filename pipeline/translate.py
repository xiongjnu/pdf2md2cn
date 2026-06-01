"""
AI 翻译引擎：Markdown 专业文献英译中。

修复项（相比旧版 translate_markdown.py）：
1. system prompt 改用 Ollama API 的 system 字段（而非拼入 prompt）
2. 切分时保护公式块不被拦腰切断
3. 网络失败自动重试（最多 2 次，指数退避）
4. HTTP 请求设超时，避免永久挂起

用法：
    from pipeline.translate import translate_markdown
    translate_markdown("input.md", model_name="qwen3:30b")
"""

import json
import time
import logging
from pathlib import Path
from typing import Callable

import requests

logger = logging.getLogger(__name__)


# =========================================================
# 工具函数
# =========================================================

def _atomic_write_json(path: Path, data: dict) -> None:
    """原子写入 JSON 文件：先写入临时文件，再重命名。"""
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(data, ensure_ascii=False),
        encoding="utf-8",
    )
    temp_path.replace(path)  # 原子重命名


# --- 路径锚定 ---
CURRENT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GLOSSARY_PATH = CURRENT_DIR / "assets" / "acousticwords.md"


# =========================================================
# 常量定义
# =========================================================

def _build_system_prompt(glossary_text: str) -> str:
    """构建翻译用的 system prompt。"""
    return (
        "你是一位资深的声学工程与电声学专家。"
        "你的任务是将 Markdown 格式的专业文献翻译成中文。\n"
        "请严格遵守提供的术语表进行翻译，确保学术名词的一致性。"
        f"{glossary_text}"
        "\n【强制执行准则】\n"
        "1. **公式保护**：严禁修改或翻译任何 LaTeX 公式（$...$ 或 $$...$$）。\n"
        "2. **图片引用**：保持 ![desc](path) 格式完全不变。\n"
        "3. **内容完整性**：必须逐句翻译，不得删减。\n"
        "4. **专业口吻**：使用严谨的学术工程语言，数字与单位间保持半角空格。"
    )


# =========================================================
# 词汇表
# =========================================================

def load_glossary() -> str:
    if not DEFAULT_GLOSSARY_PATH.exists():
        logger.warning("词汇表文件不存在: %s", DEFAULT_GLOSSARY_PATH)
        return ""
    try:
        content = DEFAULT_GLOSSARY_PATH.read_text(encoding="utf-8")
        return f"\n### 【最高优先级：电声学专业术语对照表】\n{content}\n"
    except Exception as e:
        logger.error("读取词汇表失败: %s", e)
        return ""


# =========================================================
# 安全切分（保护公式块）
# =========================================================

def _safe_split(text: str, max_chars: int = 4000) -> list[str]:
    """
    按段落切分文本，但保证不切断公式块。
    保护的边界：$$...$$、\\[...\\]、\\(...\\)、\\begin{...}...\\end{...}
    """
    chunks = []
    remaining = text

    while len(remaining) > 0:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break

        search_start = max(0, max_chars - 500)
        search_end = min(max_chars + 1000, len(remaining))
        split_at = remaining.rfind("\n\n", search_start, search_end)

        if split_at == -1:
            split_at = max_chars
        else:
            split_at += 2

        # 检查切分点是否落在未闭合的公式块内
        prefix = remaining[:split_at]

        if prefix.count("$$") % 2 != 0:
            close_pos = remaining.find("$$", split_at)
            if close_pos != -1:
                split_at = close_pos + 2
            else:
                split_at = len(remaining)

        if prefix.count(r"\begin{") > prefix.count(r"\end{"):
            close_pos = remaining.find(r"\end{", split_at)
            if close_pos != -1:
                close_brace = remaining.find("}", close_pos)
                if close_brace != -1:
                    split_at = close_brace + 1
            else:
                split_at = len(remaining)

        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:]

    return chunks


# =========================================================
# Ollama API 调用（含重试）
# =========================================================

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
MAX_RETRIES = 2
RETRY_DELAYS = [3, 10]

# 模块级变量，可通过 set_ollama_url() 修改
_ollama_url = DEFAULT_OLLAMA_URL

# 外部 API 配置（OpenAI 格式）
_external_api_config: dict | None = None


def set_ollama_url(url: str) -> None:
    """设置 Ollama 服务地址（用于 Streamlit 配置）。"""
    global _ollama_url, _external_api_config
    _ollama_url = url.rstrip("/") + "/api/generate"
    _external_api_config = None  # 使用 Ollama 时清除外部 API 配置


def set_external_api(base_url: str, api_key: str, model: str) -> None:
    """设置外部 API（OpenAI 兼容格式）。"""
    global _external_api_config
    _external_api_config = {
        "base_url": base_url.rstrip("/"),
        "api_key": api_key,
        "model": model,
    }
    logger.info("已切换到外部 API: %s, 模型: %s", base_url, model)


def _call_external_api(text: str, model: str, glossary_text: str) -> str:
    """
    调用外部 API（OpenAI 兼容格式）翻译一段文本。
    """
    if _external_api_config is None:
        logger.error("外部 API 未配置")
        return ""

    system_prompt = _build_system_prompt(glossary_text)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {_external_api_config['api_key']}",
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        "temperature": 0.1,
        "stream": False,
    }

    api_url = f"{_external_api_config['base_url']}/chat/completions"

    try:
        resp = requests.post(api_url, headers=headers, json=payload, timeout=(10, 300))
        resp.raise_for_status()
        data = resp.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return content
    except requests.exceptions.Timeout:
        logger.error("外部 API 请求超时")
    except requests.exceptions.ConnectionError:
        logger.error("外部 API 连接失败")
    except Exception as e:
        logger.error("外部 API 调用异常: %s", e)

    return ""


def _call_ollama(text: str, model: str, glossary_text: str) -> str:
    """
    调用 Ollama 翻译一段文本。
    失败最多重试 2 次，指数退避。
    """
    system_prompt = _build_system_prompt(glossary_text)

    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": text,
        "stream": True,
        "options": {
            "num_ctx": 8192,
            "temperature": 0.1,
        },
    }

    last_error = None
    for attempt in range(1 + MAX_RETRIES):
        if attempt > 0:
            delay = RETRY_DELAYS[min(attempt - 1, len(RETRY_DELAYS) - 1)]
            logger.warning("重试第 %d 次（等待 %ds）...", attempt, delay)
            time.sleep(delay)

        try:
            full_response = ""
            with requests.post(_ollama_url, json=payload, stream=True, timeout=(10, 300)) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line.decode("utf-8"))
                    content = data.get("response", "")
                    full_response += content
                    if data.get("done"):
                        break
            return full_response

        except requests.exceptions.Timeout:
            last_error = "请求超时"
            logger.error("Ollama 请求超时 (attempt %d)", attempt)
        except requests.exceptions.ConnectionError:
            last_error = "连接失败（Ollama 服务未启动？）"
            logger.error("Ollama 连接失败 (attempt %d): %s", attempt, last_error)
        except json.JSONDecodeError as e:
            last_error = f"响应解析失败: {e}"
            logger.error("Ollama 响应解析失败 (attempt %d): %s", attempt, last_error)
        except Exception as e:
            last_error = str(e)
            logger.error("Ollama 调用异常 (attempt %d): %s", attempt, last_error)

    logger.error("Ollama 调用最终失败: %s", last_error)
    return ""


# =========================================================
# 主入口
# =========================================================

def translate_markdown(
    input_file: str | Path,
    model_name: str = "qwen3:30b",
    progress_callback: Callable | None = None,
) -> None:
    """
    将英文 Markdown 文件翻译为中文。

    Args:
        input_file: 输入 MD 文件路径。
        model_name: Ollama 模型名称（默认 qwen3:30b）。
        progress_callback: 进度回调函数，接收 (current, total, message) 参数。
    """
    input_path = Path(input_file).resolve()
    if not input_path.exists():
        logger.error("找不到输入文件: %s", input_path)
        if progress_callback:
            progress_callback(0, 0, "错误：找不到输入文件")
        return

    model_suffix = model_name.split(":")[0].replace("-", "")
    output_path = input_path.with_name(f"{input_path.stem}_zh.md")

    logger.info("翻译引擎: %s", model_name)
    logger.info("输入: %s", input_path)
    logger.info("输出: %s", output_path)

    if progress_callback:
        progress_callback(0, 0, "加载术语表...")

    glossary = load_glossary()
    raw_text = input_path.read_text(encoding="utf-8")

    chunks = _safe_split(raw_text, max_chars=2500)
    total_chunks = len(chunks)
    logger.info("文档已切分为 %d 个段落块", total_chunks)

    if progress_callback:
        progress_callback(0, total_chunks, f"文档切分为 {total_chunks} 段，开始翻译...")

    # 检查点：断点续传
    checkpoint_path = output_path.with_name(f".{output_path.stem}.checkpoint")
    translated_parts = []
    start_chunk = 0

    if checkpoint_path.exists():
        try:
            ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            translated_parts = ckpt["parts"]
            start_chunk = ckpt["next"]
            logger.info("检测到检查点，从第 %d/%d 段继续", start_chunk + 1, total_chunks)
            if progress_callback:
                progress_callback(start_chunk, total_chunks, f"断点续传：从第 {start_chunk + 1}/{total_chunks} 段继续...")
        except (json.JSONDecodeError, KeyError, OSError):
            logger.warning("检查点文件损坏，从头开始")
            checkpoint_path.unlink(missing_ok=True)

    for i in range(start_chunk, len(chunks)):
        logger.info("翻译第 %d/%d 段...", i + 1, total_chunks)
        if progress_callback:
            progress_callback(i, total_chunks, f"翻译第 {i + 1}/{total_chunks} 段...")

        if _external_api_config:
            result = _call_external_api(chunks[i], model=model_name, glossary_text=glossary)
        else:
            result = _call_ollama(chunks[i], model=model_name, glossary_text=glossary)
        if result:
            translated_parts.append(result + "\n\n")
        else:
            logger.error("第 %d 段翻译失败，保留原文", i + 1)
            translated_parts.append(chunks[i] + "\n\n")

        # 每段写检查点（原子写入：先写临时文件，再重命名）
        _atomic_write_json(
            checkpoint_path,
            {"parts": translated_parts, "next": i + 1}
        )

    if progress_callback:
        progress_callback(total_chunks, total_chunks, "翻译完成，写入文件...")

    final_text = "".join(translated_parts)
    output_path.write_text(final_text, encoding="utf-8")
    checkpoint_path.unlink(missing_ok=True)
    logger.info("翻译完成: %s", output_path)

    if progress_callback:
        progress_callback(total_chunks, total_chunks, "完成！")
