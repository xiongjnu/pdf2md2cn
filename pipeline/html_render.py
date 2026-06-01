"""
Markdown → 双语 HTML 渲染。

从旧项目 md_to_html.py 迁移，逻辑不变。

用法：
    from pipeline.html_render import convert_bilingual_pair
    convert_bilingual_pair("chapter_qwen3_zh.md")
"""

import logging
from pathlib import Path

import markdown

logger = logging.getLogger(__name__)


def _build_html(body: str, title: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script>
        window.MathJax = {{
            tex: {{
                inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
                displayMath: [['$$', '$$']],
                processEscapes: true
            }},
            options: {{ ignoreHtmlClass: 'tex2jax_ignore', processHtmlClass: 'tex2jax_process' }}
        }};
    </script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <style>
        body {{ font-family: "Helvetica Neue", Helvetica, Arial, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
               line-height: 1.8; max-width: 900px; margin: 40px auto; padding: 20px; color: #333; background-color: #fff; }}
        .toc {{ background: #f8f9fa; border: 1px solid #e9ecef; border-radius: 8px; margin-bottom: 30px; padding: 20px; }}
        .toc ul {{ list-style-type: none; padding-left: 20px; }}
        h1, h2 {{ color: #0056b3; border-bottom: 2px solid #eee; padding-bottom: 10px; margin-top: 2em; }}
        h3 {{ color: #333; margin-top: 1.5em; }}
        img {{ max-width: 100%; height: auto; display: block; margin: 30px auto; border-radius: 4px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); }}
        .MathJax {{ font-size: 1.1em !important; }}
        blockquote {{ border-left: 5px solid #007bff; padding: 10px 20px; background: #f0f7ff; color: #555; margin: 20px 0; }}
        code {{ background: #f4f4f4; padding: 2px 5px; border-radius: 4px; font-family: Consolas, Monaco, monospace; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #dee2e6; padding: 12px; text-align: left; }}
        th {{ background-color: #f8f9fa; }}
        .markdown-body {{ background: white; padding: 45px; border: 1px solid #ddd; border-radius: 8px; }}
    </style>
</head>
<body>
    <div class="markdown-body">
        {body}
    </div>
</body>
</html>"""


def convert_md_to_html(md_path: str | Path) -> Path | None:
    """
    将单个 MD 文件转为 HTML。
    """
    path = Path(md_path).resolve()
    if not path.exists():
        logger.error("找不到文件: %s", path)
        return None

    text = path.read_text(encoding="utf-8")
    extensions = ["extra", "codehilite", "toc", "tables"]
    html_body = markdown.markdown(text, extensions=extensions)

    full_html = _build_html(html_body, title=path.stem)

    output = path.with_suffix(".html")
    output.write_text(full_html, encoding="utf-8")
    logger.info("HTML 生成成功: %s", output)
    return output


def convert_bilingual_pair(zh_md_path: str | Path) -> bool:
    """
    根据译文 MD 文件，生成译文 HTML 和原文 HTML。

    Args:
        zh_md_path: 译文 MD 文件路径（包含 _zh 标记）。

    Returns:
        成功返回 True，否则 False。
    """
    zh_path = Path(zh_md_path).resolve()
    if not zh_path.exists():
        logger.error("找不到译文文件: %s", zh_path)
        return False

    # 1. 转换译文
    convert_md_to_html(zh_path)

    # 2. 在同目录下查找原文 MD（不含 _zh 标记的 .md 文件）
    parent = zh_path.parent
    for f in parent.glob("*.md"):
        if "_zh" not in f.name and f.name != zh_path.name:
            convert_md_to_html(f)
            logger.info("双语 HTML 对齐完成: %s", parent.name)
            return True

    logger.warning("在 %s 下未找到原文 MD 文件", parent)
    return False
