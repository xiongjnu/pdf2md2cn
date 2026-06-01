"""
MinerU CLI 封装：PDF → Markdown 转换

用法：
    from pipeline.convert import convert_pdf_to_md
    md_path = convert_pdf_to_md("/path/to/file.pdf", "/path/to/output")
"""

import os
import shutil
import subprocess
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _find_mineru() -> str | None:
    """自动探测 mineru 可执行文件路径。"""
    # 1. 优先检查环境变量
    env_path = os.environ.get("MINERU_PATH")
    if env_path and Path(env_path).is_file():
        return env_path

    # 2. 在 PATH 中搜索
    for path_dir in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(path_dir) / "mineru"
        if candidate.is_file():
            return str(candidate)
        # Windows 下可能是 .exe
        candidate_exe = Path(path_dir) / "mineru.exe"
        if candidate_exe.is_file():
            return str(candidate_exe)

    return None


MINERU_CMD = _find_mineru()


def _cleanup_aux_files(md_path: Path) -> None:
    """
    清理 MinerU 产生的辅助文件，只保留 .md 和 images/。
    辅助文件包括：_origin.pdf、_layout.pdf、*.json。
    """
    backend_dir = md_path.parent  # 如 hybrid_auto/
    if not backend_dir.is_dir():
        return

    for item in backend_dir.iterdir():
        # 保留 .md/.html 文件和 images/ 目录
        if item.suffix in (".md", ".html"):
            continue
        if item.name == "images" and item.is_dir():
            continue

        if item.is_file():
            item.unlink()
            logger.debug("清理辅助文件: %s", item.name)
        elif item.is_dir():
            shutil.rmtree(item)
            logger.debug("清理辅助目录: %s", item.name)


def _flatten_backend_dir(pdf_dir: Path) -> None:
    """
    将 MinerU 的后端子目录（如 hybrid_auto/）内容提升一层。
    例如：pdf_dir/hybrid_auto/xxx.md → pdf_dir/xxx.md
    """
    for sub in pdf_dir.iterdir():
        if not sub.is_dir():
            continue
        has_md = any(f.suffix == ".md" for f in sub.rglob("*.md"))
        if not has_md:
            continue
        for item in sub.iterdir():
            dest = pdf_dir / item.name
            if item.is_dir():
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.move(str(item), str(dest))
            else:
                item.rename(dest)
        shutil.rmtree(sub)
        logger.debug("已扁平化后端目录: %s", sub.name)


def convert_pdf_to_md(pdf_path: str | Path, output_dir: str | Path) -> Path | None:
    """
    调用 MinerU CLI 将 PDF 转换为 Markdown。

    Args:
        pdf_path: 输入 PDF 文件路径。
        output_dir: 输出目录（MinerU 会在其下按 PDF 名建子目录）。

    Returns:
        生成的 MD 文件路径，失败返回 None。
    """
    pdf = Path(pdf_path).resolve()
    out = Path(output_dir).resolve()

    if not pdf.is_file():
        logger.error("PDF 文件不存在: %s", pdf)
        return None

    if MINERU_CMD is None:
        logger.error(
            "找不到 mineru 命令。请确保 MinerU 已安装，或设置 MINERU_PATH 环境变量。"
            "安装: pip install mineru | 环境变量: export MINERU_PATH=/path/to/mineru"
        )
        return None

    out.mkdir(parents=True, exist_ok=True)

    cmd = [MINERU_CMD, "-p", str(pdf), "-o", str(out)]

    logger.info("MinerU 开始转换: %s", pdf.name)
    logger.debug("执行命令: %s", " ".join(cmd))

    # 设置环境变量：使用 HuggingFace 镜像站（国内网络需要）
    env = os.environ.copy()
    env["HF_ENDPOINT"] = "https://hf-mirror.com"

    try:
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        logger.error("找不到 mineru 命令: %s", MINERU_CMD)
        return None

    if result.returncode != 0:
        logger.error("MinerU 转换失败 (%s):\n%s", pdf.name, result.stderr)
        return None

    # MinerU 的输出结构: output_dir/pdf_stem/xxx.md
    pdf_stem = pdf.stem

    # 优先精准匹配: output_dir/pdf_stem/pdf_stem.md
    exact = out / pdf_stem / f"{pdf_stem}.md"
    if exact.is_file():
        md_path = exact
    else:
        possible_mds = list((out / pdf_stem).rglob("*.md"))
        if not possible_mds:
            logger.warning("MinerU 返回成功但未找到 MD 文件: %s", pdf.name)
            return None
        md_path = possible_mds[0]

    # 清理辅助文件：只保留 .md 和 images/
    _cleanup_aux_files(md_path)

    # 扁平化后端子目录（去掉 hybrid_auto/ 这层）
    pdf_dir = md_path.parent
    _flatten_backend_dir(pdf_dir)
    # 扁平化后 md_path 可能变了（移到了上一层）
    moved = out / pdf_stem / md_path.name
    if moved.is_file():
        md_path = moved

    logger.info("转换成功: %s → %s", pdf.name, md_path)
    return md_path
