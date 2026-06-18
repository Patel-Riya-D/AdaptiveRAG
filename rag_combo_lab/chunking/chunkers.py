
from __future__ import annotations

import re
from collections import defaultdict

from rag_combo_lab.schemas import ChunkRecord, Document
from rag_combo_lab.text_utils import clean_text, cosine, estimate_tokens, split_sentences, stable_id


def chunk_documents(
    documents: list[Document],
    method: str,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> list[ChunkRecord]:
    if not documents:
        return []

    method = (method or "").strip()

    if method == "Recursive":
        return _recursive(documents, chunk_size, overlap)
    if method == "Token":
        return _token(documents, max(80, chunk_size // 4), max(0, overlap // 4))
    if method == "Markdown Header":
        return _markdown_header(documents, chunk_size, overlap)
    if method == "Section-wise":
        return _section_wise_chunks(documents)
    if method == "Semantic":
        return _semantic(documents, chunk_size)
    if method == "Hierarchical":
        return _hierarchical(documents, chunk_size, overlap)

    return []


def _recursive(documents: list[Document], chunk_size: int, overlap: int) -> list[ChunkRecord]:
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        chunks: list[ChunkRecord] = []
        for doc in documents:
            for text in splitter.split_text(doc.page_content):
                chunks.append(_chunk(text, doc, "Recursive", len(chunks)))
        return chunks
    except Exception:
        return _fallback_recursive(documents, chunk_size, overlap)


def _fallback_recursive(documents: list[Document], chunk_size: int, overlap: int) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []

    for doc in documents:
        paragraphs = [p for p in doc.page_content.split("\n\n") if p.strip()]
        buffer = ""

        for paragraph in paragraphs:
            candidate = f"{buffer}\n\n{paragraph}".strip()
            if len(candidate) > chunk_size and buffer:
                chunks.append(_chunk(buffer, doc, "Recursive", len(chunks)))
                buffer = paragraph[-overlap:] if overlap and len(paragraph) > overlap else paragraph
            else:
                buffer = candidate

        if buffer:
            chunks.append(_chunk(buffer, doc, "Recursive", len(chunks)))

    return chunks


def _token(documents: list[Document], window_tokens: int, overlap_tokens: int) -> list[ChunkRecord]:
    try:
        from langchain_text_splitters import TokenTextSplitter

        splitter = TokenTextSplitter(chunk_size=window_tokens, chunk_overlap=overlap_tokens)
        chunks: list[ChunkRecord] = []

        for doc in documents:
            for text in splitter.split_text(doc.page_content):
                chunks.append(_chunk(text, doc, "Token", len(chunks), token_window=window_tokens))

        return chunks
    except Exception:
        chunks = []
        step = max(1, window_tokens - overlap_tokens)

        for doc in documents:
            words = doc.page_content.split()
            for start in range(0, len(words), step):
                text = " ".join(words[start : start + window_tokens])
                if text:
                    chunks.append(_chunk(text, doc, "Token", len(chunks), token_window=window_tokens))

        return chunks


def _guess_section_title(text: str, metadata: dict | None = None, default: str = "Section") -> tuple[str, int]:
    metadata = metadata or {}

    # Prefer explicit metadata coming from extraction / markdown splitting
    for key, level in (
        ("h4", 4),
        ("h3", 3),
        ("h2", 2),
        ("h1", 1),
        ("section", None),
        ("section_title", None),
        ("heading", None),
        ("title", None),
    ):
        value = metadata.get(key)
        if value:
            return str(value), int(metadata.get("heading_level") or level or 1)

    stripped = text.strip()
    if not stripped:
        return default, 1

    first_line = stripped.splitlines()[0].strip()
    m = re.match(r"^(#{1,6})\s*(.+)$", first_line)
    if m:
        return (m.group(2).strip() or default), len(m.group(1))

    return (first_line[:80] or default), 1


def _extract_section_docs(doc: Document) -> list[Document]:
    content = doc.page_content or ""
    meta = dict(doc.metadata or {})

    has_tables = meta.get("has_tables", False) or _contains_tables(content)

    explicit_section = (
        meta.get("section") or meta.get("section_title") or 
        meta.get("heading") or meta.get("title")
    )

    # === STRONGER TABLE PROTECTION ===
    if has_tables and len(content) < 8000:
        title = explicit_section or "Table / Structured Content"
        meta.update({
            "section": title,
            "heading_level": 1,
            "contains_table": True,
            "is_structured": True,
            "table_protected": True,
        })
        return [Document(page_content=content, metadata=meta)]

    # Rest of your existing logic...
    has_markdown_headers = bool(re.search(r"(?m)^#{1,6}\s+", content))

    if explicit_section and not has_markdown_headers:
        meta["section"] = str(explicit_section)
        meta["heading_level"] = int(meta.get("heading_level") or 1)
        return [Document(page_content=content, metadata=meta)]

    # Try MarkdownHeaderTextSplitter
    try:
        from langchain_text_splitters import MarkdownHeaderTextSplitter
        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")],
            strip_headers=False,
        )
        split_docs = splitter.split_text(content)

        if split_docs:
            result: list[Document] = []
            for section_doc in split_docs:
                title, level = _guess_section_title(
                    section_doc.page_content, section_doc.metadata,
                    default=str(explicit_section) if explicit_section else "Section"
                )
                section_meta = {
                    **meta,
                    **section_doc.metadata,
                    "section": title,
                    "heading_level": level,
                    "contains_table": _contains_tables(section_doc.page_content)
                }
                result.append(Document(page_content=section_doc.page_content, metadata=section_meta))
            return result
    except Exception:
        pass

    # Regex fallback
    sections = re.split(r"(?m)(?=^#{1,6}\s+)", content)
    result: list[Document] = []

    for section in sections:
        if not section.strip():
            continue
        title, level = _guess_section_title(section, meta, default=str(explicit_section) if explicit_section else "Section")
        section_meta = {
            **meta,
            "section": title,
            "heading_level": level,
            "contains_table": _contains_tables(section)
        }
        result.append(Document(page_content=section, metadata=section_meta))

    return result or [Document(page_content=content, metadata={**meta, "section": explicit_section or "Document"})]

def _contains_tables(text: str) -> bool:
    """Stronger table detection."""
    if not text or len(text) < 50:
        return False
    
    text_lower = text.lower()
    pipe_count = text.count('|')
    line_count = len([line for line in text.splitlines() if line.strip()])
    
    # Strong indicators
    if pipe_count >= 8 or re.search(r"\|.*\|.*\|", text):
        return True
    if re.search(r"Metric|Target|Measurement|User|Product|Engagement", text) and pipe_count > 4:
        return True
    if line_count >= 3 and sum(1 for line in text.splitlines() if '|' in line or '\t' in line) >= line_count * 0.6:
        return True
    
    return False

def _markdown_header(documents: list[Document], chunk_size: int, overlap: int) -> list[ChunkRecord]:
    """
    Split by markdown headers per document, then recursively split inside each section.
    This preserves section metadata from extraction.
    """
    chunks: list[ChunkRecord] = []

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        recursive = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", " ", ""],
        )

        for doc in documents:
            section_docs = _extract_section_docs(doc)
            for section_doc in section_docs:
                for text in recursive.split_text(section_doc.page_content):
                    chunks.append(_chunk(text, section_doc, "Markdown Header", len(chunks)))

        return chunks
    except Exception:
        # Fallback: return extracted sections as-is
        for doc in documents:
            for section_doc in _extract_section_docs(doc):
                chunks.append(_chunk(section_doc.page_content, section_doc, "Markdown Header", len(chunks)))
        return chunks


def _section_wise_chunks(documents: list[Document]) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []

    for doc in documents:
        section_docs = _extract_section_docs(doc)

        for section_doc in section_docs:
            text = section_doc.page_content.strip()
            if not text:
                continue

            if section_doc.metadata.get("contains_table") or section_doc.metadata.get("has_tables") or section_doc.metadata.get("table_protected"):
                # Keep full table as ONE chunk
                chunks.append(_chunk(text, section_doc, "Section-wise", len(chunks)))
            else:
                chunks.append(_chunk(text, section_doc, "Section-wise", len(chunks)))

    return chunks

def _semantic(documents: list[Document], chunk_size: int = 1200) -> list[ChunkRecord]:
    """
    Pure semantic chunking: Splits mainly when meaning changes.
    chunk_size is used only as a soft target and hard safety limit.
    """
    chunks: list[ChunkRecord] = []
    units: list[tuple[str, Document]] = []

    # 1. Split into sentences
    for doc in documents:
        for paragraph in (doc.page_content or "").split("\n\n"):
            for sentence in split_sentences(paragraph):
                cleaned_sentence = sentence.strip()
                if cleaned_sentence:
                    units.append((cleaned_sentence, doc))

    if not units:
        return chunks

    vectors = [_lexical_vector(unit) for unit, _ in units]

    current_texts: list[str] = [units[0][0]]
    current_docs: list[Document] = [units[0][1]]

    # Very loose limits - semantic flow is prioritized
    MIN_CHUNK_CHARS = 180
    SOFT_TARGET = chunk_size                  # soft reference only
    MAX_HARD_LIMIT = max(chunk_size * 2.5, 3000)  # very generous max

    for i in range(1, len(units)):
        text, doc = units[i]
        similarity = cosine(vectors[i - 1], vectors[i])

        current_length = len(" ".join(current_texts))
        candidate_length = len(" ".join(current_texts + [text]))

        should_split = False

        # === Primary: Semantic Change ===
        if similarity < 0.15 and current_length >= MIN_CHUNK_CHARS:
            should_split = True

        # === Secondary: Moderate semantic shift + reasonable size ===
        elif similarity < 0.22 and current_length > 450:
            should_split = True

        # === Safety: Extremely long chunk ===
        elif candidate_length > MAX_HARD_LIMIT:
            should_split = True

        # === Soft target check (only if chunk is significantly larger than desired) ===
        elif candidate_length > SOFT_TARGET * 1.8 and current_length > SOFT_TARGET * 0.7:
            should_split = True

        if should_split:
            source = _merged_source(current_docs)
            chunks.append(
                _chunk(
                    " ".join(current_texts),
                    source,
                    "Semantic",
                    len(chunks),
                    semantic_threshold=0.15,
                    semantic_similarity_used=True,
                    target_chunk_size=chunk_size,
                )
            )
            # Reset for new chunk
            current_texts = [text]
            current_docs = [doc]
        else:
            current_texts.append(text)
            current_docs.append(doc)

    # Last chunk
    if current_texts:
        source = _merged_source(current_docs)
        chunks.append(
            _chunk(
                " ".join(current_texts),
                source,
                "Semantic",
                len(chunks),
                semantic_threshold=0.15,
                semantic_similarity_used=True,
                target_chunk_size=chunk_size,
            )
        )

    return chunks

def _hierarchical(documents: list[Document], chunk_size: int, overlap: int) -> list[ChunkRecord]:
    grouped: dict[str, list[Document]] = defaultdict(list)

    for doc in documents:
        key = str(doc.metadata.get("h1") or doc.metadata.get("section") or doc.metadata.get("source") or "Document")
        grouped[key].append(doc)

    chunks: list[ChunkRecord] = []

    for heading, docs in grouped.items():
        parent_text = "\n\n".join(doc.page_content for doc in docs)
        parent_meta = {**docs[0].metadata, "section": heading, "hierarchy_parent": heading}
        parent_doc = Document(page_content=parent_text, metadata=parent_meta)

        if len(parent_text) <= chunk_size + 200:
            chunks.append(_chunk(parent_text, parent_doc, "Hierarchical", len(chunks), hierarchy_level="parent"))
            continue

        for child in _fallback_recursive([parent_doc], chunk_size, overlap):
            child.metadata["chunking_method"] = "Hierarchical"
            child.metadata["hierarchy_parent"] = heading
            child.metadata["hierarchy_level"] = "child"
            child.parent_text = parent_text
            chunks.append(child)

    return chunks


def _merged_source(documents: list[Document]) -> Document:
    first = documents[0]
    sections = []

    for doc in documents:
        section = doc.metadata.get("section")
        if section and section not in sections:
            sections.append(section)

    metadata = dict(first.metadata)
    metadata["section"] = " + ".join(str(section) for section in sections[:4]) or metadata.get("section", "Semantic Group")
    metadata["semantic_sections"] = sections

    return Document(page_content="\n\n".join(doc.page_content for doc in documents), metadata=metadata)


def _chunk(text: str, source: Document, method: str, index: int, **extra) -> ChunkRecord:
    cleaned = clean_text(text)
    metadata = dict(source.metadata)

    metadata.update(
        {
            "chunk_index": index,
            "chunking_method": method,
            "source_section": metadata.get("section", "Unknown"),
            "character_count": len(cleaned),
            "estimated_tokens": estimate_tokens(cleaned),
            **extra,
        }
    )

    if "extraction_method" not in metadata:
        metadata["extraction_method"] = "Unknown"

    return ChunkRecord(
        chunk_id=f"chunk-{index:04d}-{stable_id(method, cleaned[:200], str(index))}",
        text=cleaned,
        metadata=metadata,
        parent_text=source.page_content,
    )


def _lexical_vector(text: str, dims: int = 64) -> list[float]:
    vector = [0.0] * dims
    for word in re.findall(r"[A-Za-z][A-Za-z0-9'-]*", text.lower()):
        vector[hash(word) % dims] += 1.0
    return vector
