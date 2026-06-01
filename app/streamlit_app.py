"""
Streamlit UI + 自动流水线引擎。

放入 data/watch/ 的 PDF 将自动经历：
    PDF → MinerU(MD) → AI 翻译(中文) → 双语 HTML

用法：
    streamlit run app/streamlit_app.py
"""

import json
import logging
import os
import shutil
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.convert import convert_pdf_to_md
from pipeline.translate import translate_markdown, set_ollama_url, set_external_api
from pipeline.html_render import convert_bilingual_pair

# --- 路径配置 ---
BASE_DIR = Path(__file__).resolve().parent.parent
WATCH_DIR = BASE_DIR / "data" / "watch"
OUTPUT_DIR = BASE_DIR / "data" / "output"
STATE_FILE = OUTPUT_DIR / ".pipeline_state.json"

for d in [WATCH_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("pipeline")


# =========================================================
# 流水线状态管理（重启不丢失）
# =========================================================

def _load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _mark_done(pdf_name: str, stage: str) -> None:
    state = _load_state()
    if pdf_name not in state:
        state[pdf_name] = {}
    state[pdf_name][stage] = datetime.now().isoformat()
    _save_state(state)


def _is_done(pdf_name: str, stage: str) -> bool:
    state = _load_state()
    return state.get(pdf_name, {}).get(stage) is not None


def _enabled_stages() -> list[str]:
    """获取当前启用的流水线阶段列表。"""
    stages = []
    if st.session_state.get("enable_convert", True):
        stages.append("convert")
    if st.session_state.get("enable_translate", True):
        stages.append("translate")
    if st.session_state.get("enable_html", True):
        stages.append("html")
    return stages


def _is_fully_done(pdf_name: str) -> bool:
    state = _load_state()
    entry = state.get(pdf_name, {})
    stages = _enabled_stages()
    return all(k in entry for k in stages)


def _needs_processing_in_enabled_stages(pdf_name: str) -> bool:
    """判断文件在当前启用的阶段中是否需要处理。

    如果只启用 convert：只显示没有 convert 的文件
    如果只启用 translate：只显示已 convert 但未 translate 的文件
    如果只启用 html：只显示已 translate 但未 html 的文件
    多个阶段组合时，只要任一阶段需要处理就显示
    """
    state = _load_state()
    entry = state.get(pdf_name, {})
    enabled = _enabled_stages()

    if not enabled:
        return True  # 如果没有启用任何阶段，显示所有文件

    # 检查每个启用阶段，看是否需要处理
    for stage in enabled:
        if stage not in entry:
            return True  # 该阶段未完成，需要处理
    return False


def _get_pending_pdfs() -> list[Path]:
    """获取待处理的 PDF。优先处理选中的文件，没有选中则处理全部待处理文件。"""
    pdfs = sorted(WATCH_DIR.rglob("*.pdf"))

    # 如果有选中的文件，优先处理选中的（且未完成的）
    selected = st.session_state.get("batch_selected", set())
    if selected:
        selected_pending = [p for p in pdfs if p.name in selected and not _is_fully_done(p.name)]
        if selected_pending:
            return selected_pending

    # 没有选中或选中的都已完成，处理全部待处理文件
    pending = [p for p in pdfs if not _is_fully_done(p.name)]
    return pending


# =========================================================
# 日志 UI
# =========================================================

def _init_session_state():
    if "logs" not in st.session_state:
        st.session_state.logs = []
    if "enable_convert" not in st.session_state:
        st.session_state.enable_convert = True
    if "enable_translate" not in st.session_state:
        st.session_state.enable_translate = True
    if "enable_html" not in st.session_state:
        st.session_state.enable_html = True
    if "ollama_url" not in st.session_state:
        st.session_state.ollama_url = "http://localhost:11434"
    if "mineru_path" not in st.session_state:
        st.session_state.mineru_path = ""
    if "api_base" not in st.session_state:
        st.session_state.api_base = os.environ.get("PDF2MD_API_BASE", "https://api.deepseek.com/v1")
    # 安全：API Key 从环境变量读取，不存储在 session state
    api_key_env = os.environ.get("PDF2MD_API_KEY", "")
    if "api_key_input" not in st.session_state:
        st.session_state.api_key_input = api_key_env
    if "api_model" not in st.session_state:
        st.session_state.api_model = os.environ.get("PDF2MD_API_MODEL", "deepseek-chat")
    if "model_source" not in st.session_state:
        st.session_state.model_source = "本地 Ollama"
    if "export_zip_path" not in st.session_state:
        st.session_state.export_zip_path = None

    # 应用高级配置
    if st.session_state.get("model_source") == "外部 API (OpenAI 格式)":
        api_key = st.session_state.get("api_key_input", "")
        if st.session_state.get("api_base") and api_key:
            set_external_api(
                st.session_state.api_base,
                api_key,
                st.session_state.api_model,
            )
    elif st.session_state.get("ollama_url"):
        set_ollama_url(st.session_state.ollama_url)

    if st.session_state.get("mineru_path"):
        os.environ["MINERU_PATH"] = st.session_state.mineru_path


def add_log(msg: str):
    t = datetime.now().strftime("%H:%M:%S")
    st.session_state.logs.append(f"[{t}] {msg}")
    if len(st.session_state.logs) > 200:
        st.session_state.logs.pop(0)


# =========================================================
# 流水线核心
# =========================================================

def _process_single_pdf(pdf_path: Path, model_name: str, progress_container=None) -> bool:
    pdf_name = pdf_path.name

    # 按监控目录的子目录结构组织输出
    try:
        rel_dir = pdf_path.parent.relative_to(WATCH_DIR)
        pdf_output_dir = OUTPUT_DIR / rel_dir
    except ValueError:
        pdf_output_dir = OUTPUT_DIR
    pdf_output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: PDF → MD (MinerU)
    if st.session_state.get("enable_convert", True):
        if not _is_done(pdf_name, "convert"):
            # 失败次数检查：连续失败 MAX_FAILS 次则跳过
            state = _load_state()
            fails = state.get(pdf_name, {}).get("convert_failures", 0)
            MAX_FAILS = 3
            if fails >= MAX_FAILS:
                add_log(f"跳过 {pdf_name}（已失败 {fails} 次）")
                _mark_done(pdf_name, "convert")
                return False

            add_log(f"开始转换: {pdf_name}")
            if progress_container:
                progress_container.info(f"📄 {pdf_name}: 转换 PDF → Markdown...")
            md_path = convert_pdf_to_md(pdf_path, pdf_output_dir)
            if md_path is None:
                add_log(f"转换失败: {pdf_name}")
                state = _load_state()
                if pdf_name not in state:
                    state[pdf_name] = {}
                state[pdf_name]["convert_failures"] = state[pdf_name].get("convert_failures", 0) + 1
                _save_state(state)
                return False
            _mark_done(pdf_name, "convert")
            add_log(f"转换成功: {md_path.name}")
        else:
            add_log(f"跳过转换（已完成）: {pdf_name}")
    else:
        add_log("转换已关闭（跳过）")

    # Step 2: MD → 翻译
    if st.session_state.get("enable_translate", True):
        if not _is_done(pdf_name, "translate"):
            # 从目录找原文 MD（排除 _zh 文件）
            md_files = list(OUTPUT_DIR.rglob(f"{pdf_path.stem}*.md"))
            md_files = [f for f in md_files if "_zh" not in f.name]

            if not md_files:
                add_log(f"找不到转换后的 MD 文件: {pdf_name}")
                return False

            md_path = md_files[0]
            add_log(f"开始翻译: {md_path.name}")

            # 创建进度回调
            progress_bar = None
            progress_text = None
            if progress_container:
                progress_text = progress_container.empty()
                progress_bar = progress_container.progress(0)

            def update_progress(current, total, message):
                if progress_bar and total > 0:
                    progress = min(current / total, 1.0)
                    progress_bar.progress(progress)
                if progress_text:
                    progress_text.text(f"🔄 {pdf_name}: {message}")
                add_log(message)

            translate_markdown(md_path, model_name=model_name, progress_callback=update_progress)

            if progress_bar:
                progress_bar.empty()
            if progress_text:
                progress_text.empty()

            _mark_done(pdf_name, "translate")
            add_log("翻译完成")
        else:
            add_log("跳过翻译（已完成）")
    else:
        add_log("翻译已关闭（跳过）")

    # Step 3: MD → HTML
    if st.session_state.get("enable_html", True):
        if not _is_done(pdf_name, "html"):
            if st.session_state.get("enable_translate", True):
                # 有翻译：生成双语 HTML（译文 + 原文对照）
                for f in pdf_output_dir.rglob("*_zh.md"):
                    add_log(f"生成双语 HTML: {f.parent.name}")
                    if progress_container:
                        progress_container.info(f"🌐 {pdf_name}: 生成双语 HTML...")
                    convert_bilingual_pair(str(f))
            else:
                # 无翻译：只转原文 MD 为 HTML
                md_files = list(pdf_output_dir.rglob(f"{pdf_path.stem}*.md"))
                md_files = [f for f in md_files if "_zh" not in f.name]
                if md_files:
                    add_log(f"生成原文 HTML: {md_files[0].name}")
                    if progress_container:
                        progress_container.info(f"🌐 {pdf_name}: 生成 HTML...")
                    from pipeline.html_render import convert_md_to_html
                    convert_md_to_html(md_files[0])
            _mark_done(pdf_name, "html")
            add_log("HTML 生成完成")
        else:
            add_log("跳过 HTML（已完成）")
    else:
        add_log("HTML 已关闭（跳过）")

    return True


# =========================================================
# 自动流水线 tick（非阻塞，每次完成触发 rerun）
# =========================================================

def _render_logs():
    """渲染日志面板。"""
    log_txt = "\n".join(reversed(st.session_state.logs))
    if log_txt:
        st.markdown(f'<div class="log-box">{log_txt}</div>', unsafe_allow_html=True)
    else:
        st.info("启动引擎后日志将显示在这里")


def _render_glossary_editor():
    """渲染术语表编辑器。"""
    glossary_path = BASE_DIR / "assets" / "acousticwords.md"

    st.subheader("电声学专业术语表")
    st.caption(f"文件路径: {glossary_path}")

    # 读取当前内容
    current_content = ""
    if glossary_path.exists():
        try:
            current_content = glossary_path.read_text(encoding="utf-8")
        except Exception as e:
            st.error(f"读取术语表失败: {e}")

    # 编辑器
    edited_content = st.text_area(
        "编辑术语表（Markdown 格式，每行一个术语对）",
        value=current_content,
        height=400,
        placeholder="例如:\nEnglish Term | 中文术语\n---|---\nLoudspeaker | 扬声器\nFrequency Response | 频率响应",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("💾 保存术语表", use_container_width=True):
            try:
                glossary_path.parent.mkdir(parents=True, exist_ok=True)
                glossary_path.write_text(edited_content, encoding="utf-8")
                st.success("✅ 术语表已保存！")
                add_log("术语表已更新")
            except Exception as e:
                st.error(f"保存失败: {e}")

    with col2:
        if st.button("🔄 重置", use_container_width=True):
            st.rerun()

    # 使用说明
    with st.expander("📖 术语表格式说明"):
        st.markdown("""
        术语表使用 Markdown 表格格式，翻译时会强制使用这些术语对照：

        ```markdown
        | English Term | 中文术语 |
        |-------------|---------|
        | Loudspeaker | 扬声器 |
        | Frequency Response | 频率响应 |
        | Impedance | 阻抗 |
        ```

        - 第一行是表头
        - 第二行是分隔线
        - 从第三行开始是术语对
        - 左侧原文，右侧译文
        """)


def _get_file_status(pdf_name: str) -> tuple[str, str]:
    """获取文件处理状态，返回 (状态文本, 颜色)。"""
    state = _load_state()
    entry = state.get(pdf_name, {})

    if not entry:
        return "⏳ 待转换", "blue"

    stages = ["convert", "translate", "html"]

    if all(s in entry for s in stages):
        return "✅ 已完成", "green"
    elif entry.get("convert_failures", 0) >= 3:
        return "❌ 失败", "red"
    elif "convert" not in entry:
        return "⏳ 待转换", "blue"
    elif "translate" not in entry:
        return "⏳ 待翻译", "orange"
    elif "html" not in entry:
        return "⏳ 待处理", "purple"
    else:
        return "⏳ 处理中", "gray"


def _render_file_tree():
    """以卡片和可选的目录树展示待处理和已完成的 PDF，支持批量操作。"""
    root = WATCH_DIR
    if not root.is_dir():
        return

    all_pdfs = sorted(root.rglob("*.pdf"))

    # 初始化批量选择状态
    if "batch_selected" not in st.session_state:
        st.session_state.batch_selected = set()
    if "batch_mode" not in st.session_state:
        st.session_state.batch_mode = False

    # 统计各状态文件数（基于当前启用的阶段）
    files_needing_work = [p for p in all_pdfs if _needs_processing_in_enabled_stages(p.name)]
    files_done = [p for p in all_pdfs if not _needs_processing_in_enabled_stages(p.name)]

    # 工具栏 - 始终显示批量操作功能
    st.caption(f"📁 监控中: {len(all_pdfs)} 个文件 | ⏳ 当前阶段待处理: {len(files_needing_work)} | ✅ 当前阶段已完成: {len(files_done)}")

    has_selection = len(st.session_state.batch_selected) > 0
    selected_count = len(st.session_state.batch_selected)
    # 基于当前阶段的"已完成"判断
    selected_done = [n for n in st.session_state.batch_selected if not _needs_processing_in_enabled_stages(n)]

    col1, col2, col3, col4 = st.columns([1, 1, 1.2, 1.2])

    with col1:
        # 全选只针对当前阶段需要处理的文件
        work_names = {p.name for p in files_needing_work}
        is_all_selected = len(st.session_state.batch_selected) == len(work_names) and len(work_names) > 0

        if is_all_selected:
            if st.button("❌ 全不选", key="btn_unselect_all", use_container_width=True):
                st.session_state.batch_selected = set()
                for name in work_names:
                    st.session_state[f"chk_{name}"] = False
                st.rerun()
        else:
            if st.button("✓ 全选", key="btn_select_all", use_container_width=True):
                st.session_state.batch_selected = work_names.copy()
                for name in work_names:
                    st.session_state[f"chk_{name}"] = True
                st.rerun()

    # 导出结果按钮
    with col2:
        if selected_done and has_selection:
            if st.button(f"📦 导出结果 ({len(selected_done)})", use_container_width=True, key="btn_export"):
                zip_path = _batch_export_results(st.session_state.batch_selected)
                if zip_path:
                    st.session_state.export_zip_path = str(zip_path)
                    st.rerun()
        else:
            st.button("📦 导出结果", use_container_width=True, disabled=not has_selection, key="btn_export_disabled")

    with col3:
        if st.button(f"🗑️ 删除 ({selected_count})" if has_selection else "🗑️ 删除",
                     use_container_width=True,
                     disabled=not has_selection,
                     key="btn_batch_delete"):
            if st.session_state.batch_selected:
                _batch_delete(st.session_state.batch_selected)
                st.session_state.batch_selected = set()
                # 清除导出状态（文件已删除）
                st.session_state.export_zip_path = None
                st.rerun()

    # 显示下载按钮（如果有导出的 ZIP）
    if st.session_state.export_zip_path:
        zip_path = Path(st.session_state.export_zip_path)
        if zip_path.exists():
            with open(zip_path, "rb") as f:
                st.download_button(
                    "⬇️ 点击下载 ZIP",
                    f,
                    file_name=zip_path.name,
                    mime="application/zip",
                    use_container_width=True,
                    key="btn_download_zip"
                )
        # 下载后清除状态
        if st.button("✓ 完成下载", key="btn_clear_export"):
            st.session_state.export_zip_path = None
            st.rerun()

    st.divider()

    if all_pdfs:
        # 按目录分组显示所有文件
        dirs = {}
        for p in all_pdfs:
            rel = p.relative_to(WATCH_DIR)
            parent = str(rel.parent) if rel.parent != Path(".") else "根目录"
            if parent not in dirs:
                dirs[parent] = []
            dirs[parent].append(p)

        for dir_name, files in sorted(dirs.items()):
            # 过滤：在当前启用阶段中需要处理的文件
            files_needing_work = [f for f in files if _needs_processing_in_enabled_stages(f.name)]
            if not files_needing_work:
                continue  # 跳过不需要处理的文件夹

            # 统计基于当前需要处理的文件
            pending_count = len(files_needing_work)
            total_in_dir = len(files)

            title = f"📁 {dir_name}/ ({pending_count} 个待处理"
            if pending_count < total_in_dir:
                title += f" / {total_in_dir} 总计)"
            else:
                title += ")"

            with st.expander(title, expanded=False):
                # 文件夹全选按钮（只针对当前需要处理的文件）
                folder_file_names = {f.name for f in files_needing_work}
                folder_selected = folder_file_names.issubset(st.session_state.batch_selected)

                col_sel_all, _ = st.columns([1, 4])
                with col_sel_all:
                    if folder_selected:
                        if st.button(f"❌ 取消全选", key=f"folder_unsel_{dir_name}", use_container_width=True):
                            # 从 batch_selected 移除该文件夹需要处理的文件
                            for f in files_needing_work:
                                st.session_state.batch_selected.discard(f.name)
                                st.session_state[f"chk_{f.name}"] = False
                            st.rerun()
                    else:
                        if st.button(f"✓ 全选该文件夹", key=f"folder_sel_{dir_name}", use_container_width=True):
                            # 添加该文件夹需要处理的文件到 batch_selected
                            for f in files_needing_work:
                                st.session_state.batch_selected.add(f.name)
                                st.session_state[f"chk_{f.name}"] = True
                            st.rerun()

                for pdf_path in files_needing_work:
                    _render_file_card(pdf_path)
    else:
        st.info("📭 监控目录为空，请上传 PDF 文件")


def _sync_checkbox_to_selection(pdf_name: str):
    """将 checkbox 状态同步到 batch_selected。"""
    checkbox_key = f"chk_{pdf_name}"
    if checkbox_key in st.session_state:
        if st.session_state[checkbox_key]:
            st.session_state.batch_selected.add(pdf_name)
        else:
            st.session_state.batch_selected.discard(pdf_name)


def _render_file_card(pdf_path: Path):
    """渲染单个文件卡片。"""
    pdf_name = pdf_path.name
    rel_path = pdf_path.relative_to(WATCH_DIR)

    # 文件信息
    file_size = pdf_path.stat().st_size / (1024 * 1024)  # MB
    status_text, status_color = _get_file_status(pdf_name)
    is_done = _is_fully_done(pdf_name)

    # 卡片容器
    with st.container():
        col1, col2, col3, col4 = st.columns([0.08, 3, 1, 0.8])

        with col1:
            # 始终显示多选框
            checkbox_key = f"chk_{pdf_name}"
            # 初始化 checkbox 状态
            if checkbox_key not in st.session_state:
                st.session_state[checkbox_key] = pdf_name in st.session_state.batch_selected

            # 显示 checkbox，用户点击后会自动更新 session_state[checkbox_key]
            st.checkbox(
                "选择文件",
                key=checkbox_key,
                label_visibility="collapsed",
                on_change=_sync_checkbox_to_selection,
                args=(pdf_name,)
            )

        with col2:
            # 文件名（带状态图标）和路径
            status_icon = status_text.split()[0]
            st.text(f"{status_icon} {pdf_name}")
            st.caption(f"{file_size:.1f} MB | {rel_path.parent}")

        with col3:
            # 状态标签
            status_label = status_text.split(maxsplit=1)[1] if " " in status_text else status_text
            st.markdown(
                f"<span style='background-color: {status_color}; color: white; padding: 2px 8px; "
                f"border-radius: 4px; font-size: 0.75em;'>{status_label}</span>",
                unsafe_allow_html=True
            )

        with col4:
            # 下载按钮（已完成文件）
            if is_done:
                output_files = list(OUTPUT_DIR.rglob(f"{pdf_path.stem}*"))
                if output_files:
                    import zipfile
                    import tempfile
                    temp_dir = Path(tempfile.gettempdir())
                    zip_path = temp_dir / f"{pdf_path.stem}_results.zip"
                    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                        for f in output_files:
                            if f.is_file():
                                zf.write(f, f.relative_to(OUTPUT_DIR))
                    with open(zip_path, "rb") as f:
                        st.download_button(
                            "⬇️ 下载",
                            f,
                            file_name=zip_path.name,
                            key=f"dl_{pdf_name}",
                            use_container_width=True,
                        )

        with col4:
            # 删除按钮（放在下载旁边）
            if st.button("🗑️", key=f"del_{pdf_name}", use_container_width=True):
                pdf_path.unlink(missing_ok=True)
                # 同时删除对应的结果文件
                for f in OUTPUT_DIR.rglob(f"{pdf_path.stem}*"):
                    if f.is_file():
                        f.unlink(missing_ok=True)
                # 清理 checkbox 状态
                st.session_state.batch_selected.discard(pdf_name)
                checkbox_key = f"chk_{pdf_name}"
                if checkbox_key in st.session_state:
                    del st.session_state[checkbox_key]
                # 清理处理状态
                state = _load_state()
                if pdf_name in state:
                    del state[pdf_name]
                    _save_state(state)
                st.rerun()

        st.divider()


def _validate_path_within_bounds(path: Path, base: Path) -> bool:
    """验证路径是否在指定边界内，防止路径穿越攻击。"""
    try:
        resolved_path = path.resolve()
        resolved_base = base.resolve()
        return str(resolved_path).startswith(str(resolved_base))
    except (OSError, ValueError):
        return False


def _batch_delete(filenames: set):
    """批量删除文件。"""
    for name in filenames:
        # 验证文件名不包含路径分隔符，防止路径穿越
        if os.sep in name or (os.altsep and os.altsep in name) or ".." in name:
            add_log(f"跳过非法文件名: {name}")
            continue
        for pdf in WATCH_DIR.rglob(name):
            pdf.unlink(missing_ok=True)
            # 同时删除对应的结果文件
            for f in OUTPUT_DIR.rglob(f"{pdf.stem}*"):
                if f.is_file():
                    f.unlink(missing_ok=True)
            add_log(f"删除: {name}")
        # 清理 checkbox 状态
        st.session_state.batch_selected.discard(name)
        checkbox_key = f"chk_{name}"
        if checkbox_key in st.session_state:
            del st.session_state[checkbox_key]
        # 清理处理状态
        state = _load_state()
        if name in state:
            del state[name]
            _save_state(state)


def _batch_retry(filenames: set):
    """批量重置状态重新处理。"""
    state = _load_state()
    for name in filenames:
        if name in state:
            del state[name]
            add_log(f"重置状态: {name}")
    _save_state(state)


def _batch_export_results(filenames: set) -> Path | None:
    """批量导入选中文件的已处理结果（MD、HTML等）。"""
    import zipfile
    import tempfile

    if not filenames:
        return None

    temp_dir = Path(tempfile.gettempdir())
    zip_path = temp_dir / f"pdf2md_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"

    exported_count = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in filenames:
            # 只导出已完成的文件
            if not _is_fully_done(name):
                continue
            stem = Path(name).stem
            for f in OUTPUT_DIR.rglob(f"{stem}*"):
                if f.is_file():
                    zf.write(f, f.relative_to(OUTPUT_DIR))
                    exported_count += 1

    if exported_count == 0:
        st.warning("选中的文件没有可导出的结果")
        return None

    add_log(f"批量导出: {len(filenames)} 个文件的结果")
    return zip_path


def _notify_complete(filename: str) -> None:
    """触发浏览器通知和声音。"""
    # 使用 HTML 组件调用 JavaScript
    st.html(
        f"""
        <script>
            if (window.notifyComplete) {{
                window.notifyComplete("{filename}");
            }} else {{
                // 备用方案
                const audioContext = new (window.AudioContext || window.webkitAudioContext)();
                const oscillator = audioContext.createOscillator();
                const gainNode = audioContext.createGain();
                oscillator.connect(gainNode);
                gainNode.connect(audioContext.destination);
                oscillator.frequency.value = 800;
                oscillator.type = 'sine';
                gainNode.gain.setValueAtTime(0.3, audioContext.currentTime);
                gainNode.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.5);
                oscillator.start(audioContext.currentTime);
                oscillator.stop(audioContext.currentTime + 0.5);

                if ("Notification" in window && Notification.permission === "granted") {{
                    new Notification('PDF 处理完成', {{ body: '{filename} 已处理完成', icon: '📄' }});
                }}
            }}
        </script>
        """,
    )


def auto_pilot_tick(model_name: str):
    """执行一轮流水线，然后 rerun 触发下一轮。"""
    status = st.empty()
    progress_container = st.empty()
    log_container = st.empty()

    if not st.session_state.get("auto_pilot", False):
        return

    task_found = False
    pending = _get_pending_pdfs()

    if pending:
        task_found = True
        pdf = pending[0]
        status.info(f"处理中: {pdf.name}")
        success = _process_single_pdf(pdf, model_name, progress_container=progress_container)
        if success:
            # 文件处理完成，发送通知
            _notify_complete(pdf.name)
    else:
        status.info("监控中：暂无新任务...")

    with log_container:
        _render_logs()

    time.sleep(3 if task_found else 10)
    st.rerun()


# =========================================================
# Streamlit UI
# =========================================================

def main():
    st.set_page_config(page_title="PDF2MD 自动流水线", layout="wide")

    # 注入 CSS
    st.markdown(
        """<style>
        .log-box { background-color: #1a1a1a; color: #33ff33; padding: 15px; border-radius: 8px;
                   height: 300px; overflow-y: auto; font-family: 'Menlo', monospace; font-size: 12px; border: 1px solid #333; }
        </style>""",
        unsafe_allow_html=True,
    )

    # 注入 JavaScript（使用 st.html 隐藏执行）
    st.html(
        """
        <script>
        // 请求通知权限
        if ("Notification" in window && Notification.permission === "default") {
            Notification.requestPermission();
        }

        // 播放提示音
        function playNotificationSound() {
            try {
                const audioContext = new (window.AudioContext || window.webkitAudioContext)();
                const oscillator = audioContext.createOscillator();
                const gainNode = audioContext.createGain();
                oscillator.connect(gainNode);
                gainNode.connect(audioContext.destination);
                oscillator.frequency.value = 800;
                oscillator.type = 'sine';
                gainNode.gain.setValueAtTime(0.3, audioContext.currentTime);
                gainNode.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.5);
                oscillator.start(audioContext.currentTime);
                oscillator.stop(audioContext.currentTime + 0.5);
            } catch (e) {
                console.log('Audio notification failed:', e);
            }
        }

        // 显示通知
        function showNotification(title, body) {
            if ("Notification" in window && Notification.permission === "granted") {
                new Notification(title, { body: body });
            }
        }

        // 导出函数供 Streamlit 调用
        window.notifyComplete = function(filename) {
            playNotificationSound();
            showNotification('PDF 处理完成', filename + ' 已处理完成');
        };
        </script>
        """,
    )

    _init_session_state()
    st.title("PDF2MD 自动流水线")
    st.caption("PDF → 中文翻译 → 双语 HTML — 全自动处理")

    with st.sidebar:
        st.header("配置")

        st.subheader("流水线阶段开关")
        enable_convert = st.checkbox("PDF → MD (MinerU)", key="enable_convert")
        enable_translate = st.checkbox("MD → 中文翻译", key="enable_translate")
        enable_html = st.checkbox("MD → 双语 HTML", key="enable_html")

        st.divider()

        # 翻译模型来源选择
        model_source = st.radio(
            "翻译模型来源",
            ["本地 Ollama", "外部 API (OpenAI 格式)"],
            key="model_source",
        )

        if model_source == "本地 Ollama":
            model = st.selectbox("翻译模型", ["qwen3:30b", "deepseek-r1:32b", "qwen2.5:14b"])
        else:
            st.info("外部 API 将使用兼容 OpenAI 的格式调用")
            api_base = st.text_input(
                "API Base URL",
                value=st.session_state.get("api_base", "https://api.deepseek.com/v1"),
                key="api_base_input",
            )
            st.session_state.api_base = api_base

            api_key = st.text_input(
                "API Key",
                value=st.session_state.get("api_key_input", ""),
                type="password",
                key="api_key_input",
                help="支持从环境变量 PDF2MD_API_KEY 读取",
            )

            api_model = st.text_input(
                "模型名称",
                value=st.session_state.get("api_model", "deepseek-chat"),
                key="api_model_input",
            )
            st.session_state.api_model = api_model
            model = api_model  # 用于传递给 translate_markdown

        # 高级配置折叠区
        with st.expander("高级配置", expanded=False):
            if model_source == "本地 Ollama":
                ollama_url = st.text_input(
                    "Ollama 服务地址",
                    value=st.session_state.get("ollama_url", "http://localhost:11434"),
                    key="ollama_url_input",
                )
                st.session_state.ollama_url = ollama_url

                # Ollama 连接测试
                if st.button("🔄 测试 Ollama 连接", use_container_width=True):
                    try:
                        import requests
                        resp = requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=5)
                        if resp.status_code == 200:
                            models = resp.json().get("models", [])
                            model_names = [m.get("name", "") for m in models[:5]]
                            st.success(f"✅ 连接成功！可用模型: {', '.join(model_names)}...")
                        else:
                            st.error(f"❌ 连接失败: HTTP {resp.status_code}")
                    except Exception as e:
                        st.error(f"❌ 连接失败: {e}")
            else:
                # 外部 API 连接测试
                if st.button("🔄 测试 API 连接", use_container_width=True):
                    api_key_test = st.session_state.get("api_key_input", "")
                    if not api_key_test:
                        st.error("❌ 请先填写 API Key")
                    else:
                        try:
                            import requests
                            headers = {
                                "Authorization": f"Bearer {api_key_test}",
                                "Content-Type": "application/json",
                            }
                            # 轻量级测试：获取模型列表或简单对话
                            resp = requests.get(
                                f"{st.session_state.api_base.rstrip('/')}/models",
                                headers=headers,
                                timeout=10,
                            )
                            if resp.status_code == 200:
                                st.success("✅ API 连接成功！")
                            else:
                                # 有些 API 不支持 /models，尝试简单对话
                                test_resp = requests.post(
                                    f"{st.session_state.api_base.rstrip('/')}/chat/completions",
                                    headers=headers,
                                    json={
                                        "model": st.session_state.api_model,
                                        "messages": [{"role": "user", "content": "Hi"}],
                                        "max_tokens": 5,
                                    },
                                    timeout=10,
                                )
                                if test_resp.status_code == 200:
                                    st.success("✅ API 连接成功！")
                                else:
                                    st.error(f"❌ API 测试失败: HTTP {test_resp.status_code}")
                        except Exception as e:
                            st.error(f"❌ 连接失败: {e}")

            mineru_path = st.text_input(
                "MinerU 路径（可选）",
                value=st.session_state.get("mineru_path", ""),
                placeholder="留空自动探测",
                key="mineru_path_input",
            )
            st.session_state.mineru_path = mineru_path

        col1, col2 = st.columns(2)
        with col1:
            if st.button("启动引擎", use_container_width=True):
                st.session_state.auto_pilot = True
                st.rerun()
        with col2:
            if st.button("停止引擎", use_container_width=True):
                st.session_state.auto_pilot = False
                st.rerun()

        st.divider()
        st.subheader("导入 PDF")

        # 方式一：拖入单个 PDF 文件
        MAX_FILE_SIZE_MB = 100  # 单个文件最大 100MB
        MAX_UPLOAD_COUNT = 10   # 最多同时上传 10 个文件

        uploaded_files = st.file_uploader(
            f"将 PDF 文件拖放到此处（单个最大 {MAX_FILE_SIZE_MB}MB，最多 {MAX_UPLOAD_COUNT} 个）",
            type="pdf",
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files:
            # 验证文件数量
            if len(uploaded_files) > MAX_UPLOAD_COUNT:
                st.error(f"一次最多上传 {MAX_UPLOAD_COUNT} 个文件")
                uploaded_files = uploaded_files[:MAX_UPLOAD_COUNT]

            imported = 0
            skipped_size = 0
            for f in uploaded_files:
                # 验证文件大小
                file_size_mb = len(f.getbuffer()) / (1024 * 1024)
                if file_size_mb > MAX_FILE_SIZE_MB:
                    st.warning(f"跳过 {f.name}: 文件大小 {file_size_mb:.1f}MB 超过限制 {MAX_FILE_SIZE_MB}MB")
                    skipped_size += 1
                    continue

                target = WATCH_DIR / f.name
                if not target.exists():
                    with open(target, "wb") as buf:
                        buf.write(f.getbuffer())
                    imported += 1
                    add_log(f"导入: {f.name}")

            msg = f"已导入 {imported} 个 PDF 文件"
            if skipped_size > 0:
                msg += f"（跳过 {skipped_size} 个超大文件）"
            st.success(msg)
            st.rerun()

        # 方式二：粘贴文件夹路径（保留文件夹名称）
        source_path = st.text_input(
            "或粘贴文件夹路径（整个文件夹复制到 watch/）",
            placeholder="/Users/xxx/我的书籍",
            label_visibility="collapsed",
            key="folder_source_path",
        )

        # 导入预览状态
        if "import_preview" not in st.session_state:
            st.session_state.import_preview = None

        if source_path and st.button("预览导入", use_container_width=True, key="preview_btn"):
            src = Path(source_path)
            # 路径安全验证：禁止路径穿越
            if ".." in str(src) or "~" in str(src):
                st.error("路径包含非法字符（.. 或 ~）")
            elif not src.is_dir():
                st.error(f"文件夹不存在: {src}")
            else:
                # 解析为绝对路径
                src = src.resolve()
                # 扫描文件夹生成预览
                pdf_files = sorted(src.rglob("*.pdf"))
                preview_data = {
                    "source": src,
                    "target_root": WATCH_DIR / src.name,
                    "files": [],
                }
                for pdf_file in pdf_files:
                    rel = pdf_file.parent.relative_to(src)
                    target_dir = (WATCH_DIR / src.name) / rel
                    target_path = target_dir / pdf_file.name
                    preview_data["files"].append({
                        "source": pdf_file,
                        "target": target_path,
                        "exists": target_path.exists(),
                        "rel_path": str(rel / pdf_file.name) if str(rel) != "." else pdf_file.name,
                    })
                st.session_state.import_preview = preview_data
                st.rerun()

        # 显示预览
        if st.session_state.import_preview:
            preview = st.session_state.import_preview
            st.caption(f"来源: {preview['source']}")
            st.caption(f"目标: {preview['target_root']}")

            new_files = [f for f in preview["files"] if not f["exists"]]
            existing_files = [f for f in preview["files"] if f["exists"]]

            if new_files:
                st.success(f"将导入 {len(new_files)} 个新文件")
                with st.expander(f"查看文件列表 ({len(new_files)} 个)", expanded=False):
                    for f in new_files:
                        st.text(f"  📄 {f['rel_path']}")

            if existing_files:
                st.warning(f"跳过 {len(existing_files)} 个已存在文件")
                with st.expander(f"查看已存在 ({len(existing_files)} 个)", expanded=False):
                    for f in existing_files:
                        st.text(f"  ⏭️ {f['rel_path']}")

            col_confirm, col_cancel = st.columns(2)
            with col_confirm:
                if st.button("✅ 确认导入", use_container_width=True, key="confirm_import"):
                    import shutil
                    imported = 0
                    for f in new_files:
                        f["target"].parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f["source"], f["target"])
                        imported += 1
                        add_log(f"导入: {f['target'].name}")
                    st.success(f"已导入 {imported} 个 PDF 文件到 {preview['target_root'].name}/ 下")
                    st.session_state.import_preview = None
                    st.rerun()
            with col_cancel:
                if st.button("❌ 取消", use_container_width=True, key="cancel_import"):
                    st.session_state.import_preview = None
                    st.rerun()

        st.divider()
        st.subheader("目录")
        st.code(f"监控: {WATCH_DIR}\n输出: {OUTPUT_DIR}")

    if st.session_state.get("auto_pilot", False):
        auto_pilot_tick(model)
    else:
        tab1, tab2, tab3, tab4 = st.tabs(["PDF 监控", "运行状态", "日志", "术语表"])

        with tab1:
            _render_file_tree()

        with tab2:
            state = _load_state()
            if state:
                st.json(state)
            else:
                st.info("暂无处理记录")

        with tab3:
            _render_logs()

        with tab4:
            _render_glossary_editor()


if __name__ == "__main__":
    main()
