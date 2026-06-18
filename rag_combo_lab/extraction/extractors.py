from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, field
from typing import Any

from rag_combo_lab.schemas import ConversionResult, Document
from rag_combo_lab.text_utils import clean_text, line_is_heading


@dataclass
class TextBlock:
    text: str
    block_type: str
    index: int
    level: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


def extract_documents(conversion: ConversionResult, method: str, raw: bytes | None = None) -> list[Document]:
    text = conversion.raw_markdown
    base = {"source": conversion.source_name, "file_type": conversion.file_type, "extraction_method": method}
    if not text:
        return []
    if method == "Whole Text":
        return [Document(page_content=text, metadata={**base, "section": "Whole Document", "document_index": 0})]
    if method == "Page-wise":
        return _pagewise(conversion, raw, base)
    if method == "Markdown":
        return _markdown_documents(text, base)
    if method == "Layout-aware":
        return _layout_aware(conversion, raw, base)
    if method == "Section-wise":
        return _section_wise(text, base, conversion, raw)
    return []


def _pagewise(conversion: ConversionResult, raw: bytes | None, base: dict) -> list[Document]:
    if conversion.file_type == "pdf" and raw:
        docs = _pdf_pages(raw, base)
        if docs:
            return docs

    explicit_pages = [
        clean_text(part)
        for part in re.split(r"(?im)^\s*(?:-{2,}\s*)?page\s+\d+\s*(?:-{2,})?\s*$", conversion.raw_markdown)
        if clean_text(part)
    ]
    if len(explicit_pages) > 1:
        return [
            Document(page_content=page_text, metadata={**base, "page": index, "section": f"Page {index}", "document_index": index - 1})
            for index, page_text in enumerate(explicit_pages, start=1)
        ]

    return [Document(page_content=conversion.raw_markdown, metadata={**base, "page": 1, "section": "Page 1", "document_index": 0, "page_source": "single_converted_document"})]


def _pdf_pages(raw: bytes, base: dict) -> list[Document]:
    try:
        from pypdf import PdfReader

        with tempfile.NamedTemporaryFile(delete=True, suffix=".pdf") as tmp:
            tmp.write(raw)
            tmp.flush()
            reader = PdfReader(tmp.name)
            docs = []
            for index, page in enumerate(reader.pages, start=1):
                page_text = clean_text(page.extract_text() or "")
                if page_text:
                    docs.append(Document(page_content=page_text, metadata={**base, "page": index, "section": f"Page {index}", "document_index": index - 1}))
            return docs
    except Exception:
        return []


def _markdown_documents(text: str, base: dict) -> list[Document]:
    markdown_sections = _sections_from_markdown_headers(text, base, preserve_headers=True)
    if len(markdown_sections) > 1:
        return markdown_sections

    sections = _infer_sections(text, base, mode="markdown")
    docs = []
    for index, section in enumerate(sections):
        heading_prefix = "#" * min(max(section.metadata.get("heading_level", 1), 1), 6)
        body = section.page_content
        if not body.lstrip().startswith("#"):
            body = f"{heading_prefix} {section.metadata['section']}\n\n{body}"
        metadata = {**section.metadata, "document_index": index, "markdown_preserved": True, "inferred_markdown_headers": True}
        docs.append(Document(page_content=body, metadata=metadata))
    return docs or [Document(page_content=text, metadata={**base, "section": "Markdown Document", "document_index": 0, "markdown_preserved": True})]


def _layout_aware(conversion: ConversionResult, raw: bytes | None, base: dict) -> list[Document]:
    element_docs = _unstructured_layout_docs(conversion, raw, base) if raw else []
    heuristic_docs = _group_layout_blocks(_heuristic_layout_blocks(conversion.raw_markdown, base), base)
    if not _layout_docs_are_useful(element_docs):
        return heuristic_docs
    unstructured_docs = _group_layout_blocks(element_docs, base)
    return _choose_richer_layout_docs(unstructured_docs, heuristic_docs)


def _unstructured_layout_docs(conversion: ConversionResult, raw: bytes | None, base: dict) -> list[Document]:
    if not raw or conversion.file_type not in {"pdf", "docx", "txt", "md", "markdown"}:
        return []
    suffix = "." + conversion.file_type
    try:
        with tempfile.NamedTemporaryFile(delete=True, suffix=suffix) as tmp:
            tmp.write(raw)
            tmp.flush()
            from unstructured.partition.auto import partition

            docs = []
            for element in partition(filename=tmp.name):
                content = clean_text(str(element))
                if not content or _is_noise_text(content):
                    continue
                category = element.__class__.__name__
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            **base,
                            "layout_type": _normalize_layout_type(category, content),
                            "section": _layout_section(content, category),
                            "document_index": len(docs),
                        },
                    )
                )
            return docs
    except Exception:
        return []


def _layout_docs_are_useful(docs: list[Document]) -> bool:
    if len(docs) < 3:
        return False
    types = {doc.metadata.get("layout_type") for doc in docs}
    if types == {"Table"}:
        return False
    return True


def _choose_richer_layout_docs(unstructured_docs: list[Document], heuristic_docs: list[Document]) -> list[Document]:
    if len(heuristic_docs) >= max(3, len(unstructured_docs) + 2):
        return heuristic_docs
    if len(unstructured_docs) <= 2 and len(heuristic_docs) > len(unstructured_docs):
        return heuristic_docs
    return unstructured_docs or heuristic_docs


def _heuristic_layout_blocks(text: str, base: dict) -> list[Document]:
    blocks = _parse_blocks(text)
    docs = []
    for block in blocks:
        if block.block_type == "noise":
            continue
        layout_type = {
            "heading": "Title",
            "paragraph": "Paragraph",
            "list": "List",
            "table": "Table",
            "metadata": "Metadata",
        }.get(block.block_type, "Paragraph")
        docs.append(
            Document(
                page_content=block.text,
                metadata={
                    **base,
                    "layout_type": layout_type,
                    "section": block.text.splitlines()[0].strip("# ")[:90] if layout_type == "Title" else layout_type,
                    "document_index": len(docs),
                    **block.metadata,
                },
            )
        )
    return _merge_table_fragment_documents(docs)


def _group_layout_blocks(block_docs: list[Document], base: dict) -> list[Document]:
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    index = 0
    while index < len(block_docs):
        doc = block_docs[index]
        text = clean_text(doc.page_content)
        if not text or _is_noise_text(text) or doc.metadata.get("layout_type") == "Metadata":
            index += 1
            continue
        layout_type = str(doc.metadata.get("layout_type") or _normalize_layout_type("", text))
        next_text = clean_text(block_docs[index + 1].page_content) if index + 1 < len(block_docs) else None
        if layout_type in {"Title", "Heading"} and next_text and _looks_like_metadata_pair(text, next_text):
            index += 2
            continue
        is_title = layout_type in {"Title", "Heading"} or _is_supported_heading(text, None)

        if is_title:
            if current:
                sections.append(current)
            current = {
                "title": _clean_heading(text),
                "parts": [text],
                "blocks": [layout_type],
                "metadata": dict(doc.metadata),
            }
            index += 1
            continue

        if current is None:
            current = {
                "title": _title_from_text(text, len(sections)),
                "parts": [],
                "blocks": [],
                "metadata": dict(doc.metadata),
            }
        current["parts"].append(text)
        current["blocks"].append(layout_type)
        index += 1

    if current:
        sections.append(current)

    docs = []
    for section in sections:
        content = clean_text("\n\n".join(section["parts"]))
        if not content:
            continue
        docs.append(
            Document(
                page_content=content,
                metadata={
                    **base,
                    "section": section["title"],
                    "document_index": len(docs),
                    "layout_blocks": section["blocks"],
                    "layout_aware": True,
                },
            )
        )
    return docs


def _section_wise(text: str, base: dict, conversion: ConversionResult | None = None, raw: bytes | None = None) -> list[Document]:
    # Try MarkdownHeaderTextSplitter first for clean header-based extraction
    mht_sections = _sections_from_markdown_header_splitter(text, base)
    if len(mht_sections) > 1:
        # Attach lightweight debug info when available to help diagnose cut/missing text
        for doc in mht_sections:
            try:
                blocks = _parse_blocks(doc.page_content)
                counts = {}
                for b in blocks:
                    counts[b.block_type] = counts.get(b.block_type, 0) + 1
                doc.metadata.setdefault("debug", {})["block_counts"] = counts
                doc.metadata.setdefault("debug", {})["raw_sample"] = (conversion.raw_markdown[:1000] if conversion and getattr(conversion, "raw_markdown", None) else text[:1000])
                doc.metadata.setdefault("debug", {})["raw_length"] = len(conversion.raw_markdown) if conversion and getattr(conversion, "raw_markdown", None) else len(text)
            except Exception:
                pass
        return mht_sections
    
    # Fallback to inferred sections if no markdown headers found
    inferred_sections = _infer_sections(text, base, mode="section")
    
    if conversion and raw:
        total_len = len(clean_text(text))
        too_large = any(len(doc.page_content) > max(total_len * 0.6, 5000) for doc in inferred_sections)
        generic_count = sum(1 for doc in inferred_sections if str(doc.metadata.get("section", "")).startswith(("Before First Header", "Document", "Section")))
        mostly_generic = generic_count > len(inferred_sections) * 0.5
        
        if len(inferred_sections) <= 1 or too_large or mostly_generic:
            try:
                layout_sections = _layout_aware(conversion, raw, base)
                if len(layout_sections) > 1:
                    return layout_sections
            except Exception:
                pass
    
    # attach debug metadata for inferred sections to help diagnose missing/cut text
    for doc in inferred_sections:
        try:
            blocks = _parse_blocks(doc.page_content)
            counts = {}
            for b in blocks:
                counts[b.block_type] = counts.get(b.block_type, 0) + 1
            doc.metadata.setdefault("debug", {})["block_counts"] = counts
            doc.metadata.setdefault("debug", {})["raw_sample"] = (conversion.raw_markdown[:1000] if conversion and getattr(conversion, "raw_markdown", None) else text[:1000])
            doc.metadata.setdefault("debug", {})["raw_length"] = len(conversion.raw_markdown) if conversion and getattr(conversion, "raw_markdown", None) else len(text)
        except Exception:
            pass

    return inferred_sections


def _sections_from_markdown_header_splitter(text: str, base: dict) -> list[Document]:
    """Use MarkdownHeaderTextSplitter for consistent header-based section extraction."""
    try:
        from langchain_text_splitters import MarkdownHeaderTextSplitter
        
        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")],
            strip_headers=False
        )
        sections = splitter.split_text(text)
        
        docs = []
        for index, doc in enumerate(sections):
            content = clean_text(doc.page_content)
            if not content or _is_noise_text(content):
                continue
            
            # Determine section title from headers
            section_title = doc.metadata.get("h4") or doc.metadata.get("h3") or doc.metadata.get("h2") or doc.metadata.get("h1") or "Section"
            heading_level = 1
            if doc.metadata.get("h4"):
                heading_level = 4
            elif doc.metadata.get("h3"):
                heading_level = 3
            elif doc.metadata.get("h2"):
                heading_level = 2
            elif doc.metadata.get("h1"):
                heading_level = 1
            
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        **base,
                        "section": section_title,
                        "document_index": len(docs),
                        "heading_level": heading_level,
                        "heading_source": "markdown",
                        "section_extraction_mode": "section-wise-mht",
                    }
                )
            )
        return docs
    except Exception:
        return []


def _sections_from_markdown_headers(text: str, base: dict, preserve_headers: bool) -> list[Document]:
    """Legacy fallback for header-based section extraction."""
    sections: list[tuple[str, list[str], int]] = []
    title = "Before First Header"
    level = 0
    current: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
        if match and current:
            sections.append((title, current, level))
            current = []
        if match:
            title = match.group(2).strip()
            level = len(match.group(1))
            if preserve_headers:
                current.append(line)
                continue
        current.append(line)
    if current:
        sections.append((title, current, level))

    docs = []
    for title, lines, level in sections:
        content = clean_text("\n".join(lines))
        if not content or _is_noise_text(content):
            continue
        docs.append(_doc(content, base, title, len(docs), section_level=level, heading_source="markdown"))
    return docs


def _infer_sections(text: str, base: dict, mode: str) -> list[Document]:
    blocks = [block for block in _parse_blocks(text) if block.block_type != "noise"]
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for index, block in enumerate(blocks):
        next_block = _next_content_block(blocks, index)
        if block.block_type == "heading" and _is_supported_heading(block.text, next_block):
            if current:
                sections.append(current)
            current = {
                "title": _clean_heading(block.text),
                "parts": [],
                "levels": [block.level or 1],
                "source": block.metadata.get("heading_source", "inferred"),
                "blocks": [],
                "table_section_header": block.metadata.get("table_section_header", False),
            }
            continue

        if current is None:
            if block.block_type == "metadata":
                continue
            current = {"title": _title_from_text(block.text, len(sections)), "parts": [], "levels": [1], "source": "opening", "blocks": [], "has_table": False}
        if block.block_type == "metadata" and not current["parts"]:
            continue
        current["parts"].append(block.text)
        current.setdefault("blocks", []).append(block.block_type)
        if block.block_type == "table":
            current["has_table"] = True

    if current:
        sections.append(current)

    merged = _merge_small_section_dicts(sections, min_chars=80, preserve_tables=True)
    docs = []
    for section in merged:
        content = clean_text("\n\n".join(section["parts"]))
        if not content:
            continue
        heading_level = min(section.get("levels") or [1])
        docs.append(
            Document(
                page_content=content,
                metadata={
                    **base,
                    "section": section["title"],
                    "document_index": len(docs),
                    "heading_level": heading_level,
                    "heading_source": section.get("source", "inferred"),
                    "section_extraction_mode": mode,
                    "contains_table": section.get("has_table", False),
                },
            )
        )
    docs = _merge_table_fragment_documents(docs)
    return docs or [Document(page_content=text, metadata={**base, "section": "Document", "document_index": 0, "section_extraction_mode": mode})]


def _parse_blocks(text: str) -> list[TextBlock]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if _should_parse_linewise(normalized):
        return _parse_line_blocks(normalized)

    raw_blocks = [part for part in re.split(r"\n\s*\n", normalized) if part.strip()]
    blocks: list[TextBlock] = []
    index = 0
    while index < len(raw_blocks):
        part = clean_text(raw_blocks[index])
        next_part = clean_text(raw_blocks[index + 1]) if index + 1 < len(raw_blocks) else None
        if not part:
            index += 1
            continue
        block = _classify_block(part, next_part, len(blocks))
        blocks.append(block)
        index += 1
    return blocks


def _should_parse_linewise(text: str) -> bool:
    paragraphs = [part for part in re.split(r"\n\s*\n", text) if part.strip()]
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    avg_lines_per_paragraph = len(lines) / max(1, len(paragraphs))
    short_heading_like = sum(1 for line in lines if _is_possible_heading_line(line))
    return avg_lines_per_paragraph > 4 or short_heading_like >= 4


def _parse_line_blocks(text: str) -> list[TextBlock]:
    lines = text.splitlines()
    blocks: list[TextBlock] = []
    paragraph: list[str] = []
    table: list[str] = []
    list_items: list[str] = []

    def add_block(block_text: str, block_type: str, level: int = 0, metadata: dict[str, Any] | None = None) -> None:
        cleaned = clean_text(block_text)
        if cleaned:
            # If the block contains table-like lines, classify it as a table block
            try:
                lines = [ln for ln in block_text.splitlines() if ln.strip()]
                if any(_line_looks_like_tabular(ln) for ln in lines) or _looks_like_table(cleaned):
                    block_type = "table"
                    # Normalize lines to pipe-separated markdown
                    normalized: list[str] = []
                    for ln in lines:
                        ln_stripped = ln.rstrip()
                        if "|" in ln_stripped:
                            normalized.append(ln_stripped)
                            continue
                        parts = [p.strip() for p in re.split(r"\t|\s{2,}", ln_stripped) if p.strip()]
                        if len(parts) >= 2:
                            normalized.append("| " + " | ".join(parts) + " |")
                        else:
                            # Convert single-column/table-title lines into a single-cell markdown row
                            normalized.append("| " + ln_stripped + " |")
                    cleaned = clean_text("\n".join(normalized))
            except Exception:
                pass
            blocks.append(TextBlock(text=cleaned, block_type=block_type, index=len(blocks), level=level, metadata=metadata or {}))

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            add_block(" ".join(line.strip() for line in paragraph), "paragraph")
            paragraph = []

    def flush_table() -> None:
        nonlocal table
        if table:
            # Normalize table lines to pipe-separated markdown when possible
            normalized: list[str] = []
            for line in table:
                ln = line.rstrip()
                if "|" in ln:
                    normalized.append(ln)
                    continue
                parts = [p.strip() for p in re.split(r"\t|\s{2,}", ln) if p.strip()]
                if len(parts) >= 2:
                    normalized.append("| " + " | ".join(parts) + " |")
                else:
                    normalized.append(ln)

            add_block("\n".join(normalized), "table")
            table = []

    def flush_list() -> None:
        nonlocal list_items
        if list_items:
            add_block("\n".join(list_items), "list")
            list_items = []

    index = 0
    while index < len(lines):
        line = lines[index].strip()
        next_line = _next_content_line(lines, index + 1)

        if not line:
            flush_paragraph()
            flush_table()
            flush_list()
            index += 1
            continue

        if _is_noise_text(line) or _looks_like_repeated_footer(line):
            flush_paragraph()
            flush_table()
            flush_list()
            index += 1
            continue

        if next_line and _looks_like_metadata_pair(line, next_line):
            flush_paragraph()
            flush_table()
            flush_list()
            add_block(f"{line}\n{next_line}", "metadata")
            index = _index_after_next_content_line(lines, index + 1)
            continue

        if _looks_like_metadata_line(line):
            flush_paragraph()
            flush_table()
            flush_list()
            add_block(line, "metadata")
            index += 1
            continue

        if _line_looks_like_table(line):
            flush_paragraph()
            flush_list()
            table.append(line)
            index += 1
            continue

        heading_after_table = _is_supported_heading(line, next_line) and (
            _line_looks_like_table_header(next_line or "")
            or (not _line_looks_like_table(next_line or "") and not _looks_like_table_row_fragment(line) and not _looks_like_table_row_fragment(next_line or ""))
        )
        # Extend table buffer when next line looks tabular or current/next look like fragments.
        # Keep appending to the table buffer when nearby lines look tabular, or when
        # a centered/title-like row appears inside the table (e.g., a spanning header).
        if table and not heading_after_table and (
            _line_looks_like_table(next_line or "")
            or _looks_like_table_row_fragment(line)
            or _looks_like_table_row_fragment(next_line or "")
            or (_looks_like_centered_title(line) and _line_looks_like_table(next_line or ""))
        ):
            table.append(line)
            index += 1
            continue

        if _line_looks_like_list(line):
            flush_paragraph()
            flush_table()
            list_items.append(line)
            index += 1
            continue

        previous_line = paragraph[-1] if paragraph else None
        if _is_supported_heading(line, next_line) and not _continues_previous_line(previous_line):
            flush_paragraph()
            flush_table()
            flush_list()
            markdown = re.match(r"^(#{1,6})\s+(.+)$", line)
            add_block(
                line,
                "heading",
                len(markdown.group(1)) if markdown else 1,
                {
                    "heading_source": "markdown" if markdown else "inferred_line",
                    "table_section_header": _line_looks_like_table_header(next_line or ""),
                },
            )
            index += 1
            continue

        flush_table()
        flush_list()
        paragraph.append(line)
        index += 1

    flush_paragraph()
    flush_table()
    flush_list()
    return blocks


def _classify_block(text: str, next_text: str | None, index: int) -> TextBlock:
    first_line = text.splitlines()[0].strip()
    markdown = re.match(r"^(#{1,6})\s+(.+)$", first_line)
    if markdown:
        return TextBlock(text=text, block_type="heading", index=index, level=len(markdown.group(1)), metadata={"heading_source": "markdown"})
    if _is_noise_text(text):
        return TextBlock(text=text, block_type="noise", index=index)
    if _looks_like_metadata_pair(text, next_text):
        return TextBlock(text=text, block_type="metadata", index=index)
    if _looks_like_table(text):
        return TextBlock(text=text, block_type="table", index=index)
    if _looks_like_list(text):
        return TextBlock(text=text, block_type="list", index=index)
    if _is_supported_heading(text, next_text):
        return TextBlock(text=text, block_type="heading", index=index, level=1, metadata={"heading_source": "inferred"})
    return TextBlock(text=text, block_type="paragraph", index=index)


def _next_content_block(blocks: list[TextBlock], index: int) -> TextBlock | None:
    for block in blocks[index + 1 :]:
        if block.block_type not in {"noise", "metadata"}:
            return block
    return None


def _is_supported_heading(text: str, next_item: TextBlock | str | None) -> bool:
    cleaned = _clean_heading(text)
    if not cleaned or "\n" in cleaned or len(cleaned) > 130:
        return False
    if _line_looks_like_list(text):
        return False
    if _is_value_like(cleaned) or _is_noise_text(cleaned) or _looks_like_list(cleaned) or _looks_like_table(cleaned):
        return False
    
    # Improved heading detection
    stripped = cleaned.strip()
    is_bold_like = stripped.isupper() or bool(re.match(r"^[A-Z][A-Z0-9\s&/'-]+$", stripped))
    has_numbering = bool(re.match(r"^\d+(\.\d+)*[\s.]+", stripped))
    
    words = re.findall(r"[A-Za-z][A-Za-z0-9&/'-]*", cleaned)
    if not words:
        return False
    
    capitalized = sum(1 for w in words if w[0].isupper() or w.isupper())
    heading_score = capitalized / len(words) if words else 0
    
    if not (line_is_heading(cleaned) or heading_score >= 0.65 or has_numbering or is_bold_like):
        return False
    
    if next_item is None:
        return True  # Allow last heading
    next_text = next_item.text if isinstance(next_item, TextBlock) else next_item
    if not next_text or _is_value_like(next_text) or _looks_like_metadata_pair(cleaned, next_text):
        return False
    return True


def _has_heading_shape(text: str) -> bool:
    words = re.findall(r"[A-Za-z][A-Za-z0-9&/'-]*", text)
    if not words:
        return False
    capitalized = sum(1 for word in words if word[:1].isupper() or word.isupper())
    return capitalized >= max(1, len(words) - 1)


def _is_possible_heading_line(text: str) -> bool:
    cleaned = _clean_heading(text)
    if "\n" in cleaned or len(cleaned) > 100 or len(cleaned) < 3:
        return False
    return _has_heading_shape(cleaned) and not _is_value_like(cleaned) and not _line_looks_like_table(cleaned)


def _next_content_line(lines: list[str], start: int) -> str | None:
    for line in lines[start:]:
        stripped = line.strip()
        if stripped and not _is_noise_text(stripped) and not _looks_like_repeated_footer(stripped):
            return stripped
    return None


def _looks_like_centered_title(line: str) -> bool:
    """Detect short center/table header lines like 'Expected Code of Conduct' that are often table cells."""
    cleaned = line.strip()
    if not cleaned:
        return False
    # All-caps or title-case with few words often indicates a table cell spanning columns
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9&/'-]*", cleaned)]
    if not words or len(words) > 8:
        return False
    # Accept UPPERCASE or Title Case with less than 8 words
    if cleaned.isupper():
        return True
    # If most words start with uppercase (Title Case)
    cap_count = sum(1 for w in words if w[0].isupper())
    if cap_count >= max(1, len(words) - 1):
        return True
    return False


def _index_after_next_content_line(lines: list[str], start: int) -> int:
    for offset, line in enumerate(lines[start:], start=start):
        stripped = line.strip()
        if stripped and not _is_noise_text(stripped) and not _looks_like_repeated_footer(stripped):
            return offset + 1
    return len(lines)


def _line_looks_like_tabular(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.count("|") >= 2 or bool(re.match(r"^\|?\s*-{3,}\s*\|", stripped)):
        return True
    parts = [part for part in re.split(r"\t|\s{2,}", stripped) if part.strip()]
    if len(parts) >= 3:
        return True
    # Accept two-column rows when the first column is numeric/index-like (common in indexes)
    if len(parts) == 2:
        # Numeric-first rows (index entries)
        if re.match(r"^\d+[\.)]?$", parts[0].strip()) or re.match(r"^\d+$", parts[0].strip()):
            return True
        # Header-like two-column rows (e.g., 'SR. NO.    CONTENTS') — both parts uppercase/short
        alpha_parts = [p for p in parts if re.search(r"[A-Za-z]", p)]
        if len(alpha_parts) == 2 and all(len(p.split()) <= 4 for p in alpha_parts) and all(p.strip().upper() == p.strip() for p in alpha_parts):
            return True
    words = stripped.split()
    if len(words) >= 6 and re.search(r"\d", stripped):
        return True
    return False


def _line_looks_like_table(line: str) -> bool:
    return _line_looks_like_tabular(line)


def _line_looks_like_table_header(line: str) -> bool:
    stripped = line.strip()
    if not _line_looks_like_table(stripped) or re.search(r"-{3,}", stripped):
        return False
    if re.search(r"\d", stripped):
        return False
    parts = [part.strip() for part in re.split(r"\t|\s{2,}|\|", stripped) if part.strip()]
    alpha_parts = [part for part in parts if re.search(r"[A-Za-z]", part)]
    if len(alpha_parts) < 3:
        return False
    return all(len(part.split()) <= 6 for part in alpha_parts[:5])


def _looks_like_table_row_fragment(line: str) -> bool:
    stripped = clean_text(line)
    if not stripped:
        return False
    if _line_looks_like_table(stripped):
        return True
    if re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}\b", stripped, flags=re.I):
        return True
    if re.search(r"\b\d{4}\b", stripped) and len(stripped.split()) <= 12:
        return True
    return False


def _line_looks_like_list(line: str) -> bool:
    # Match bullets, numbered items like '1.' or '1)' and also '1 SOME TEXT' index-style lines
    return bool(re.match(r"^\s*(?:[-*+•]|\d+(?:[.)])?|[a-zA-Z][.)])\s+", line))


def _continues_previous_line(previous_line: str | None) -> bool:
    if not previous_line:
        return False
    stripped = previous_line.strip()
    if not stripped:
        return False
    return not stripped.endswith((".", "?", "!", ":", ";", ")"))


def _looks_like_repeated_footer(text: str) -> bool:
    cleaned = clean_text(text)
    if re.match(r"^.+\s+\d{1,3}$", cleaned) and len(cleaned.split()) <= 6:
        return True
    return False


def _looks_like_metadata_line(text: str) -> bool:
    cleaned = clean_text(text)
    if _is_noise_text(cleaned) or _is_value_like(cleaned):
        return True
    if _looks_like_table(cleaned) or _line_looks_like_table(cleaned):
        return False
    match = re.match(r"^[A-Z][A-Za-z0-9 /_-]{1,35}\s*:\s*(.+)$", cleaned)
    if match:
        value = match.group(1).strip()
        if len(value.split()) <= 8 and not value.endswith((".", "?", "!")):
            if _is_value_like(value) or not _has_heading_shape(value):
                return True
        return False

    words = cleaned.split()
    if len(words) < 2 or len(words) > 10:
        return False
    for split_at in range(1, min(5, len(words))):
        key = " ".join(words[:split_at])
        value = " ".join(words[split_at:])
        if not value:
            continue
        key_is_label = _looks_like_metadata_key(key)
        value_is_field_value = _is_value_like(value) or (len(value.split()) <= 4 and not value.endswith((".", "?", "!")) and not _has_heading_shape(value))
        if key_is_label and value_is_field_value:
            return True
    return False


def _looks_like_metadata_key(text: str) -> bool:
    cleaned = clean_text(text).strip(":")
    if not cleaned or len(cleaned.split()) > 5:
        return False
    key_patterns = (
        r".*\b(?:date|type|version|tags?|industry|status|owner|author)\b$",
        r"^(?:created|updated|approved)\s+(?:at|by|date)$",
        r"^(?:version|tags?|industry|status|owner|author|created|updated|approved)\b",
    )
    return any(re.match(pattern, cleaned, flags=re.I) for pattern in key_patterns)


def _looks_like_metadata_pair(text: str, next_text: str | None) -> bool:
    cleaned = clean_text(text)
    if _looks_like_table(cleaned) or _line_looks_like_table(cleaned):
        return False
    if next_text and (_looks_like_table(next_text) or _line_looks_like_table(next_text)):
        return False
    if next_text and _looks_like_metadata_key(cleaned):
        next_cleaned = clean_text(next_text)
        if len(next_cleaned.split()) <= 8 and not next_cleaned.endswith((".", "?", "!")):
            return True
    if next_text and _is_value_like(cleaned) and _is_possible_heading_line(next_text):
        return False
    if _looks_like_metadata_line(cleaned):
        return True
    match = re.match(r"^[A-Za-z][A-Za-z0-9 _/-]{1,35}\s*:\s*(.+)$", cleaned)
    if match:
        value = match.group(1).strip()
        if len(value.split()) <= 8 and not value.endswith((".", "?", "!")):
            if _is_value_like(value) or not _has_heading_shape(value):
                return True
        return False
    if "\n" in cleaned:
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        if len(lines) >= 2:
            key_like = sum(1 for line in lines if re.match(r"^[A-Za-z][A-Za-z0-9 _/-]{1,35}:?$", line))
            value_like = sum(1 for line in lines if _is_value_like(line))
            if key_like and value_like and key_like + value_like >= len(lines) - 1:
                return True
    if next_text and _has_heading_shape(cleaned) and _is_value_like(next_text):
        return True
    return False


def _is_value_like(text: str) -> bool:
    cleaned = clean_text(text)
    if not cleaned or len(cleaned) > 140:
        return False
    patterns = [
        r"^\d{1,4}([/-]\d{1,2}){1,2}$",
        r"^\d{4}-\d{2}-\d{2}",
        r"^\d+(\.\d+){0,3}$",
        r"^v?\d+(\.\d+)+$",
        r"^page\s+\d+(\s+of\s+\d+)?$",
        r"^[\w.+-]+@[\w.-]+\.\w+$",
        r"^[A-Z]{2,}[-_ ]?\d+$",
    ]
    if any(re.match(pattern, cleaned, flags=re.I) for pattern in patterns):
        return True
    words = cleaned.split()
    if len(words) <= 5 and any(char.isdigit() for char in cleaned) and not cleaned.endswith((".", "?", "!")):
        return True
    return False


def _is_noise_text(text: str) -> bool:
    cleaned = clean_text(text).strip()
    if not cleaned or len(cleaned) <= 3:
        return True
    if re.match(r"(?i)^page\s+\d+(\s+of\s+\d+)?$", cleaned):
        return True
    if re.match(r"^\d+$|^-{5,}$|^\*{5,}$", cleaned):
        return True
    # Stronger footer/header noise
    if re.search(r"(?i)(page|confidential|proprietary|©|all rights reserved|copyright|strictly private)", cleaned) and len(cleaned.split()) <= 12:
        return True
    return False


def _looks_like_table(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    pipe_lines = sum(1 for line in lines if _line_looks_like_table(line))
    tabular_lines = sum(1 for line in lines if len(re.split(r"\s{2,}|\t", line.strip())) >= 3)
    if pipe_lines >= 1 or (len(lines) >= 2 and tabular_lines >= len(lines) * 0.65):
        return True
    if len(lines) >= 2 and all(_line_looks_like_table(line) for line in lines):
        return True
    return False


def _looks_like_list(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    list_lines = sum(1 for line in lines if _line_looks_like_list(line))
    return list_lines >= max(1, len(lines) // 2)


def _merge_small_section_dicts(sections: list[dict[str, Any]], min_chars: int = 180, preserve_tables: bool = False) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for section in sections:
        text = clean_text("\n\n".join(section.get("parts", [])))
        if not text and not section.get("parts"):
            continue
            
        has_structured_content = any(block_type in {"list", "table", "List", "Table"} for block_type in section.get("blocks", []))
        has_table_content = any(block_type in {"table", "Table"} for block_type in section.get("blocks", []))
        has_list_content = any(block_type in {"list", "List"} for block_type in section.get("blocks", []))
        has_meaningful_sentence = bool(re.search(r"[.!?]", text)) and len(text) >= 45
        is_structural_section = _is_structural_section(section, text, has_meaningful_sentence)

        # Preserve tables as separate sections when requested
        if preserve_tables and has_table_content and section.get("has_table"):
            merged.append(section)
            continue
            
        # Smarter merging
        if merged and has_list_content and not is_structural_section and not has_meaningful_sentence and len(text) < 240:
            merged[-1]["parts"].extend([f"{section['title']}\n{text}".strip()])
            merged[-1].setdefault("blocks", []).extend(section.get("blocks", []))
            continue
            
        should_keep = is_structural_section or has_structured_content or has_meaningful_sentence or len(text) >= min_chars
        if merged and not should_keep:
            merged[-1]["parts"].extend([f"{section['title']}\n{text}".strip()])
            merged[-1].setdefault("blocks", []).extend(section.get("blocks", []))
            continue
        merged.append(section)
    return merged


def _merge_small_documents(documents: list[Document], base: dict, min_chars: int) -> list[Document]:
    sections = [
        {
            "title": doc.metadata.get("section", f"Section {index + 1}"),
            "parts": [doc.page_content],
            "levels": [doc.metadata.get("section_level", 1) or 1],
            "source": doc.metadata.get("heading_source", "markdown"),
        }
        for index, doc in enumerate(documents)
    ]
    merged = _merge_small_section_dicts(sections, min_chars=min_chars)
    return [
        Document(
            page_content=clean_text("\n\n".join(section["parts"])),
            metadata={
                **base,
                "section": section["title"],
                "document_index": index,
                "section_level": min(section.get("levels") or [1]),
                "heading_source": section.get("source", "markdown"),
            },
        )
        for index, section in enumerate(merged)
    ]


def _merge_table_fragment_documents(documents: list[Document]) -> list[Document]:
    merged: list[Document] = []
    for doc in documents:
        if merged and _is_short_table_fragment(doc):
            previous = merged[-1]
            previous.page_content = clean_text(f"{previous.page_content}\n\n{doc.metadata.get('section')}\n{doc.page_content}")
            previous.metadata["merged_table_fragments"] = previous.metadata.get("merged_table_fragments", []) + [doc.metadata.get("section")]
            continue
        doc.metadata["document_index"] = len(merged)
        merged.append(doc)
    return merged


def _is_short_table_fragment(doc: Document) -> bool:
    text = clean_text(doc.page_content)
    if len(text) >= 320:
        return False
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    table_lines = sum(1 for line in lines if _line_looks_like_table(line))
    if table_lines < max(1, len(lines) // 2):
        return False
    return not _line_looks_like_table_header(lines[0])


def _normalize_layout_type(category: str, text: str) -> str:
    lowered = category.lower()
    if "title" in lowered or "heading" in lowered:
        return "Title"
    if "list" in lowered or _looks_like_list(text):
        return "List"
    if "table" in lowered or _looks_like_table(text):
        return "Table"
    return "Paragraph"


def _layout_section(text: str, category: str) -> str:
    layout_type = _normalize_layout_type(category, text)
    return _clean_heading(text)[:90] if layout_type == "Title" else layout_type


def _clean_heading(text: str) -> str:
    return clean_text(text).splitlines()[0].strip().lstrip("#").strip(" :-\t")


def _title_from_text(text: str, index: int) -> str:
    first_line = clean_text(text).splitlines()[0]
    words = re.findall(r"[A-Za-z0-9&/'-]+", first_line)[:8]
    return " ".join(words) if words else f"Section {index + 1}"


def _doc(text: str, base: dict, section: str, index: int, **extra) -> Document:
    return Document(page_content=clean_text(text), metadata={**base, "section": section, "document_index": index, **extra})


def _is_structural_section(section: dict[str, Any], text: str, has_meaningful_sentence: bool) -> bool:
    if section.get("table_section_header"):
        return True
    if _has_heading_item_group(section.get("parts", [])):
        return True
    if has_meaningful_sentence and len(text) >= 45:
        return True
    return False


def _has_heading_item_group(parts: list[str]) -> bool:
    cleaned_parts = [clean_text(part) for part in parts if clean_text(part)]
    if len(cleaned_parts) < 2:
        return False
    title = cleaned_parts[0]
    items = cleaned_parts[1:]
    if len(title.split()) > 6 or title.endswith((".", "?", "!", ",")):
        return False
    non_bullet_items = [item for item in items if not _line_looks_like_list(item)]
    if len(non_bullet_items) >= 2:
        return True
    if len(non_bullet_items) == 1:
        item = non_bullet_items[0]
        return "," in item or len(item.split()) >= 3
    return False
