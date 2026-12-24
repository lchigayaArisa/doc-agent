"""按标题层级分块，并保留来源元数据（文件 / 章节 / 起始行）。

为什么按标题切，而不是定长切：

1. 语义边界通常在标题上。定长切会把一个概念的上下文劈成两半，
   检索命中的是半句话，模型只能猜。
2. 检索命中后要能回答"这句话出自哪一节"。定长切给不出这个信息，
   而 RAG 的可信度一大半来自"能核验出处"。

两种输入格式都能吃：
- Markdown：用 `#` 层级
- PDF 抽取出来的纯文本：用行首特征识别 `第 3 章` / `3.2.1 小节名`

目录页（带点线的那种）会被跳过，否则目录条目会被当成正文章节。
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

TARGET_CHARS = 600  # 一个块的目标长度
MAX_CHARS = 900  # 单块硬上限，超长的段落按句号拆开
MIN_BLOCK_CHARS = 4  # 极短块（"目录"、孤立页码）对检索没价值，直接丢

# 目录点线：至少 5 组 " ." ，正文里的省略号是"……"，不会误伤
TOC_DOTS = re.compile(r"(?:\.\s?){5,}")
# 目录条目还有另一种形态：标题后跟制表符和页码，例如 "第 10 章 多 Agent 协作\t283"
TOC_TAB = re.compile(r"\t\d+\s*$")
# 章节标题必须是短行：正文里以"第四章（工具）讨论……"开头的长句不是标题
CHAPTER_CN = re.compile(r"^\s*第\s*[0-9一二三四五六七八九十百]+\s*章\s*[^\n]{0,40}$")
MD_H1 = re.compile(r"^#\s+\S")
MD_SUB = re.compile(r"^#{2,6}\s+\S")
# 数字小节："3.2.1 智能体化 RAG"。强制要求至少一个小数点，
# 避免把"2026 年 12 月"这类正文行误判成标题。
NUM_SECTION = re.compile(r"^\s*\d{1,2}(?:\.\d{1,2}){1,3}\s+\S")
SENTENCE_SPLIT = re.compile(r"(?<=[。！？；])")


@dataclass
class Chunk:
    chunk_id: str
    source: str
    chapter: str
    section: str
    line: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def citation(self) -> str:
        parts = [self.source]
        if self.chapter:
            parts.append(self.chapter)
        if self.section:
            parts.append(self.section)
        return " > ".join(parts)


def _iter_blocks(lines: list[str]):
    """把行流切成 (章, 节, 起始行, 段落) 的块流。"""
    chapter = ""
    section = ""
    start = 0
    buffer: list[str] = []

    for lineno, raw in enumerate(lines, 1):
        line = raw.rstrip()
        stripped = line.strip()

        if stripped and (TOC_DOTS.search(stripped) or TOC_TAB.search(line)):
            continue

        if not stripped:
            if buffer:
                yield chapter, section, start, "\n".join(buffer)
                buffer = []
            continue

        if CHAPTER_CN.match(line) or MD_H1.match(line):
            if buffer:
                yield chapter, section, start, "\n".join(buffer)
                buffer = []
            chapter, section = stripped, ""
            continue

        if MD_SUB.match(line) or NUM_SECTION.match(line):
            if buffer:
                yield chapter, section, start, "\n".join(buffer)
                buffer = []
            section = stripped
            continue

        if not buffer:
            start = lineno
        buffer.append(stripped)

    if buffer:
        yield chapter, section, start, "\n".join(buffer)


def _split_long(text: str, limit: int) -> list[str]:
    """超长段落按句号切开；实在没有句号（比如代码）就硬切。"""
    if len(text) <= limit:
        return [text]

    pieces: list[str] = []
    buffer = ""
    for sentence in SENTENCE_SPLIT.split(text):
        if not sentence:
            continue
        if buffer and len(buffer) + len(sentence) > limit:
            pieces.append(buffer)
            buffer = sentence
        else:
            buffer += sentence
    if buffer:
        pieces.append(buffer)

    result: list[str] = []
    for piece in pieces:
        while len(piece) > limit:
            result.append(piece[:limit])
            piece = piece[limit:]
        if piece:
            result.append(piece)
    return result


def _has_heading(lines: list[str]) -> bool:
    """判断文档里是否存在可识别的标题（目录行不算）。"""
    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            continue
        if TOC_DOTS.search(line) or TOC_TAB.search(line):
            continue
        if (
            CHAPTER_CN.match(line)
            or MD_H1.match(line)
            or MD_SUB.match(line)
            or NUM_SECTION.match(line)
        ):
            return True
    return False


def chunk_document(
    text: str,
    source: str,
    target: int = TARGET_CHARS,
    max_chars: int = MAX_CHARS,
) -> list[Chunk]:
    """把一篇文档切成块。标题变化是硬边界，长度是软边界。"""
    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0
    current_start = 0
    meta = ("", "")
    # 有标题的文档，第一个标题之前的内容是封面/目录，不属于任何章节，丢掉；
    # 整篇没有标题的文档（纯散文、单篇笔记）则照常切。
    skip_front_matter = _has_heading(text.splitlines())

    def flush() -> None:
        nonlocal current, current_len
        if not current:
            return
        body = "\n".join(current).strip()
        if body:
            chunks.append(
                Chunk(
                    chunk_id=f"{Path(source).stem}-{len(chunks):04d}",
                    source=source,
                    chapter=meta[0],
                    section=meta[1],
                    line=current_start,
                    text=body,
                )
            )
        current, current_len = [], 0

    for chapter, section, lineno, paragraph in _iter_blocks(text.splitlines()):
        if len(paragraph.strip()) < MIN_BLOCK_CHARS:
            continue
        if skip_front_matter and not (chapter or section):
            continue
        if (chapter, section) != meta:
            flush()
            meta = (chapter, section)

        for piece in _split_long(paragraph, min(target, max_chars)):
            if current and current_len + len(piece) > target:
                flush()
            if not current:
                current_start = lineno
            current.append(piece)
            current_len += len(piece) + 1  # +1 是拼接时的换行符

    flush()
    return chunks


def collect_files(paths: list[str]) -> list[Path]:
    """接受文件或目录，展开成待处理的文件列表。"""
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() in {".md", ".txt"}))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"路径不存在：{raw}")
    return files


def chunk_files(paths: list[str], target: int = TARGET_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in collect_files(paths):
        text = path.read_text(encoding="utf-8", errors="replace")
        chunks.extend(chunk_document(text, source=str(path), target=target))
    return chunks
