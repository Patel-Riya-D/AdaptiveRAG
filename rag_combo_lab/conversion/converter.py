from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

from rag_combo_lab.schemas import ConversionResult, Document
from rag_combo_lab.text_utils import clean_text

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt"}


def convert_document(filename: str, raw: bytes) -> ConversionResult:
    suffix = Path(filename).suffix.lower()
    errors: list[str] = []
    converter_name = "markitdown"

    if suffix not in SUPPORTED_EXTENSIONS:
        return ConversionResult("", [], [f"Unsupported file type: {suffix or 'unknown'}"], filename, suffix.lstrip("."))

    markdown = ""
    with tempfile.NamedTemporaryFile(delete=True, suffix=suffix) as tmp:
        tmp.write(raw)
        tmp.flush()

        try:
            markdown = _convert_with_markitdown(tmp.name)
            if suffix == ".pdf":
                # Try fallback and choose the better one based on table quality
                fallback_errors: list[str] = []
                alternative = _fallback_convert(tmp.name, raw, suffix, fallback_errors)
                
                if alternative:
                    score_md = _conversion_score(markdown)
                    score_alt = _conversion_score(alternative)
                    if score_alt > score_md * 1.1:   # Prefer alternative if it has better structure
                        markdown = alternative
                        converter_name = _fallback_name(suffix)
        except Exception as exc:
            fallback_errors: list[str] = []
            markdown = _fallback_convert(tmp.name, raw, suffix, fallback_errors)
            if markdown:
                converter_name = _fallback_name(suffix)
            else:
                errors.append(_compact_markitdown_error(exc))
                errors.extend(fallback_errors)

    # Final cleanup and table fixing
    if markdown:
        markdown = _post_process_markdown(markdown)

    documents = [
        Document(
            page_content=markdown,
            metadata={
                "source": filename,
                "file_type": suffix.lstrip("."),
                "stage": "conversion",
                "converter": converter_name,
                "has_tables": _contains_tables(markdown),
            },
        )
    ] if markdown.strip() else []

    return ConversionResult(markdown, documents, errors, filename, suffix.lstrip("."))


def _contains_tables(text: str) -> bool:
    """Detect if document has meaningful tables."""
    if not text:
        return False
    table_pattern = r"\|.*\|.*\|"
    return bool(re.search(table_pattern, text)) or _looks_like_table_line(text)


def _post_process_markdown(text: str) -> str:
    """Fix common MarkItDown table breaking issues."""
    if not text:
        return text

    # Fix broken table lines
    text = re.sub(r'\n\s*\|\s*', '\n|', text)
    text = re.sub(r'\|(?!\s)', '| ', text)
    text = re.sub(r'(?<!\s)\|', ' |', text)

    # Ensure separator lines for tables
    lines = text.splitlines()
    cleaned = []
    in_table = False

    for line in lines:
        stripped = line.strip()
        if stripped.count('|') >= 2:
            in_table = True
            cleaned.append(line.rstrip())
        elif in_table and not stripped:
            in_table = False
            cleaned.append(line)
        else:
            cleaned.append(line)

    return '\n'.join(cleaned)


def _conversion_score(text: str) -> int:
    """Score conversion quality - higher = better (especially tables)."""
    cleaned = clean_text(text)
    lines = [line for line in cleaned.splitlines() if line.strip()]
    
    heading_lines = sum(1 for line in lines if re.match(r"^\s*#{1,6}\s+", line))
    table_score = sum(5 for line in lines if _looks_like_table_line(line))
    total_length = len(lines)

    return heading_lines * 12 + table_score * 8 + total_length // 10


def _looks_like_table_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.count("|") >= 2 or bool(re.match(r"^\|?\s*-{3,}\s*\|", stripped)):
        return True
    # Tabular data detection
    if re.search(r'\t', stripped) or len(re.findall(r'\s{2,}', stripped)) >= 2:
        return True
    return False


def _convert_with_markitdown(path: str) -> str:
    from markitdown import MarkItDown
    result: Any = MarkItDown().convert(path)
    text = getattr(result, "markdown", None) or getattr(result, "text_content", None) or str(result)
    return text or ""


def _fallback_convert(path: str, raw: bytes, suffix: str, errors: list[str]) -> str:
    if suffix in {".txt", ".md", ".markdown"}:
        return raw.decode("utf-8", errors="replace")

    if suffix == ".pdf":
        # Try unstructured first (better for structure)
        try:
            from unstructured.partition.auto import partition
            elements = partition(filename=path)
            text = "\n\n".join(clean_text(str(element)) for element in elements if clean_text(str(element)))
            if text and _contains_tables(text):
                return text
        except Exception:
            pass

        # PyPDF as last resort
        try:
            from pypdf import PdfReader
            reader = PdfReader(path)
            return "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            errors.append(f"PyPDF fallback failed: {exc}")

    if suffix == ".docx":
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(path)
            return "\n\n".join(paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip())
        except Exception as exc:
            errors.append(f"DOCX fallback failed: {exc}")

    return ""


def _fallback_name(suffix: str) -> str:
    if suffix == ".pdf":
        return "unstructured"
    if suffix == ".docx":
        return "python-docx"
    return "plain-text"


def _compact_markitdown_error(exc: Exception) -> str:
    message = str(exc)
    if "MissingDependencyException" in message and ".pdf" in message:
        return "MarkItDown PDF conversion dependencies are missing."
    first_line = message.splitlines()[0].strip() if message else exc.__class__.__name__
    return f"MarkItDown failed: {first_line}"