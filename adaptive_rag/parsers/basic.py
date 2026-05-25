from __future__ import annotations

import hashlib
import html
import json
import re
import subprocess
import zipfile
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

from adaptive_rag.core.models import BlockType, DocumentBlock, NormalizedDocument
from adaptive_rag.utils_tokenization import count_tokens


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
HTML_TAG_RE = re.compile(r"<[^>]+>")
CODE_FUNCTION_RE = re.compile(
    r"^\s*(def|class|function|const|let|var|public|private|protected|fn)\s+[\w_]+",
    re.IGNORECASE,
)
CLAUSE_RE = re.compile(r"^\s*((\d+(\.\d+)*[\.)]?)|([A-Z][\.)])|([ivxlcdm]+[\.)]))\s+", re.IGNORECASE)
TABLE_TITLE_RE = re.compile(r"\btable\s+\d+[a-z]?\b", re.IGNORECASE)
SOURCE_CODE_SUFFIXES = {"py", "js", "ts", "java", "go", "rs", "cpp", "c", "cs"}


def parse_uploaded_file(filename: str, raw: bytes) -> NormalizedDocument:
    suffix = Path(filename).suffix.lower().lstrip(".") or "txt"
    dependency_limited = False
    dependency_limited_reason: str | None = None

    if suffix == "pdf":
        text, dependency_limited, dependency_limited_reason = _pdf_to_text(filename, raw)
    elif suffix == "docx":
        text, dependency_limited, dependency_limited_reason = _docx_to_text(filename, raw)
    else:
        text = _decode(raw)

    if suffix in {"html", "htm"}:
        text = _html_to_text(text)
    if not text.strip() and not dependency_limited:
        dependency_limited = True
        dependency_limited_reason = f"{suffix}_no_text"
        text = (
            f"No readable text was extracted from {filename}.\n\n"
            "The file may be scanned, image-only, encrypted, or unsupported by the current parser."
        )
    blocks = _blocks_from_text(text, suffix)
    parser_output_only = dependency_limited and dependency_limited_reason in {
        "missing_pdf_dependency",
        "missing_docx_dependency",
        "scanned_pdf_no_text",
        "pdf_no_text",
        "docx_no_text",
        "pdf_parse_error",
        "docx_parse_error",
    }
    document_id = hashlib.sha1(f"{filename}:{text[:500]}".encode("utf-8")).hexdigest()[:12]
    return NormalizedDocument(
        document_id=document_id,
        filename=filename,
        file_type=suffix,
        text=text,
        blocks=blocks,
        metadata={
            "parser": "basic",
            "dependency_limited": dependency_limited,
            "dependency_limited_reason": dependency_limited_reason or "",
            "parser_output_only": parser_output_only,
        },
    )


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _html_to_text(text: str) -> str:
    text = re.sub(r"</(h[1-6]|p|li|tr|table|section|article|div)>", "\n", text, flags=re.I)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return re.sub(r"\n{3,}", "\n\n", text)


def _pdf_to_text(filename: str, raw: bytes) -> tuple[str, bool, str | None]:
    try:
        import fitz
    except ImportError:
        fallback = _pdf_to_text_with_project_venv(filename, raw)
        if fallback:
            return fallback
        return _dependency_placeholder(filename, "pdf"), True, "missing_pdf_dependency"

    try:
        with fitz.open(stream=raw, filetype="pdf") as pdf:
            pages = [page.get_text("text").strip() for page in pdf]
        text = "\n\n".join(page for page in pages if page)
        if text.strip():
            return text, False, None
        return (
            f"{filename} appears to be a scanned PDF.\n\n"
            "Text extraction returned no readable text. Add OCR support to enable OCR-aware chunking.",
            True,
            "scanned_pdf_no_text",
        )
    except Exception as exc:
        return f"Could not extract PDF text from {filename}: {exc}", True, "pdf_parse_error"


def _pdf_to_text_with_project_venv(filename: str, raw: bytes) -> tuple[str, bool, str | None] | None:
    root = Path(__file__).resolve().parents[2]
    venv_python = root / "venv" / "bin" / "python"
    if not venv_python.exists():
        return None
    try:
        completed = subprocess.run(
            [str(venv_python), "-m", "adaptive_rag.parsers.pdf_worker"],
            input=raw,
            capture_output=True,
            cwd=root,
            timeout=30,
            check=False,
        )
    except Exception:
        return None
    if completed.returncode != 0 or not completed.stdout:
        return None
    try:
        payload = json.loads(completed.stdout.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None

    reason = payload.get("reason")
    text = str(payload.get("text") or "")
    if payload.get("ok") and text.strip():
        return text, False, None
    if reason == "scanned_pdf_no_text":
        return (
            f"{filename} appears to be a scanned PDF.\n\n"
            "Text extraction returned no readable text. Add OCR support to enable OCR-aware chunking.",
            True,
            "scanned_pdf_no_text",
        )
    if reason == "pdf_parse_error":
        return f"Could not extract PDF text from {filename}: {text}", True, "pdf_parse_error"
    return None


def _docx_to_text(filename: str, raw: bytes) -> tuple[str, bool, str | None]:
    try:
        from docx import Document
    except ImportError:
        return _docx_to_text_without_dependency(filename, raw)

    try:
        doc = Document(BytesIO(raw))
        parts: list[str] = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text = paragraph.text.strip()
                style_name = paragraph.style.name if paragraph.style else ""
                if style_name.startswith("Heading"):
                    level = _docx_heading_level(style_name)
                    text = f"{'#' * level} {text}"
                parts.append(text)
        for table in doc.tables:
            rows = []
            for row in table.rows:
                rows.append(" | ".join(cell.text.strip() for cell in row.cells))
            if rows:
                parts.append("\n".join(rows))
        text = "\n\n".join(parts)
        if text.strip():
            return text, False, None
        return f"No readable text was extracted from {filename}.", True, "docx_no_text"
    except Exception as exc:
        return f"Could not extract DOCX text from {filename}: {exc}", True, "docx_parse_error"


def _docx_to_text_without_dependency(filename: str, raw: bytes) -> tuple[str, bool, str | None]:
    try:
        with zipfile.ZipFile(BytesIO(raw)) as archive:
            xml = archive.read("word/document.xml")
        root = ElementTree.fromstring(xml)
        namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paragraphs = []
        for paragraph in root.findall(".//w:p", namespace):
            texts = [node.text or "" for node in paragraph.findall(".//w:t", namespace)]
            text = "".join(texts).strip()
            if text:
                paragraphs.append(text)
        text = "\n\n".join(paragraphs)
        if text.strip():
            return text, False, None
        return f"No readable text was extracted from {filename}.", True, "docx_no_text"
    except Exception:
        return _dependency_placeholder(filename, "docx"), True, "missing_docx_dependency"


def _docx_heading_level(style_name: str) -> int:
    match = re.search(r"Heading\s+(\d+)", style_name)
    if not match:
        return 1
    return min(max(int(match.group(1)), 1), 6)


def _dependency_placeholder(filename: str, suffix: str) -> str:
    return (
        f"{filename} was uploaded as {suffix.upper()}.\n\n"
        "Phase 1 has the parser interface ready, but full PDF/DOCX extraction needs "
        "dependencies such as PyMuPDF/pdfplumber or python-docx. Add those packages "
        "to enable real text, table, and layout extraction."
    )


def _blocks_from_text(text: str, suffix: str) -> list[DocumentBlock]:
    raw_blocks = _split_blocks(text, suffix)
    blocks: list[DocumentBlock] = []
    section_path: list[str] = []
    for index, part in enumerate(raw_blocks):
        first_line = part.splitlines()[0].strip()
        block_type = BlockType.PARAGRAPH
        heading_level = None

        heading_match = HEADING_RE.match(first_line)
        if suffix in SOURCE_CODE_SUFFIXES and any(CODE_FUNCTION_RE.search(line) for line in part.splitlines()):
            block_type = BlockType.FUNCTION
        elif suffix in SOURCE_CODE_SUFFIXES:
            block_type = BlockType.CODE
        elif heading_match:
            heading_level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            section_path = section_path[: heading_level - 1] + [heading_text]
            part = heading_text + "\n" + "\n".join(part.splitlines()[1:]).strip()
            block_type = BlockType.HEADING
        elif _looks_like_table(part):
            block_type = BlockType.TABLE
        elif suffix == "pdf" and _looks_like_pdf_heading(first_line):
            heading_level = 1
            heading_text = first_line.rstrip(":").strip()
            section_path = [heading_text]
            block_type = BlockType.HEADING
        elif CLAUSE_RE.search(first_line):
            block_type = BlockType.CLAUSE

        blocks.append(
            DocumentBlock(
                block_id=f"B{index + 1:04d}",
                block_type=block_type,
                text=part.strip(),
                order_index=index,
                heading_level=heading_level,
                section_path=list(section_path),
                token_count=count_tokens(part),
            )
        )
    return blocks


def _split_blocks(text: str, suffix: str) -> list[str]:
    raw_blocks = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if suffix != "pdf" or len(raw_blocks) > 1:
        return raw_blocks

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 1:
        return raw_blocks

    blocks: list[str] = []
    current: list[str] = []
    for line in lines:
        if _looks_like_pdf_heading(line) and current:
            blocks.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current).strip())
    return blocks or raw_blocks


def _looks_like_pdf_heading(line: str) -> bool:
    if TABLE_TITLE_RE.search(line) or _numeric_token_ratio(line) >= 0.25:
        return False
    words = line.split()
    if not words or len(words) > 8:
        return False
    if line.endswith(":"):
        return True
    title_words = sum(1 for word in words if word[:1].isupper())
    return title_words == len(words) and any(char.isalpha() for char in line)


def _looks_like_table(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    pipe_rows = sum(1 for line in lines if line.count("|") >= 2)
    if pipe_rows >= 2:
        return True

    table_titles = len(TABLE_TITLE_RE.findall(text))
    if table_titles >= 1 and _numeric_token_ratio(text) >= 0.08:
        return True

    numeric_rows = sum(1 for line in lines if _numeric_token_count(line) >= 2)
    dense_short_rows = len(lines) >= 4 and numeric_rows / max(len(lines), 1) >= 0.35
    return dense_short_rows and _numeric_token_ratio(text) >= 0.15


def _numeric_token_count(text: str) -> int:
    return len(re.findall(r"(?<![A-Za-z])[-(£$€]?\d[\d,./]*(?:\.\d+)?\)?", text))


def _numeric_token_ratio(text: str) -> float:
    tokens = re.findall(r"\S+", text)
    if not tokens:
        return 0.0
    return _numeric_token_count(text) / len(tokens)
