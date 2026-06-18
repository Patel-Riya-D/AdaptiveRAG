from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

try:
    from langchain_core.documents import Document
except Exception:  # pragma: no cover - only used in dependency-limited environments
    @dataclass
    class Document:  # type: ignore[no-redef]
        page_content: str
        metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversionResult:
    raw_markdown: str
    documents: list[Document]
    errors: list[str] = field(default_factory=list)
    source_name: str = ""
    file_type: str = ""


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    parent_text: str = ""
    summary: str = ""
    keywords: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    embedding: list[float] = field(default_factory=list)


@dataclass
class RetrievalHit:
    chunk: ChunkRecord
    score: float


@dataclass
class PipelineResult:
    conversion: ConversionResult
    extracted_documents: list[Document]
    chunks: list[ChunkRecord]
    status: str
    errors: list[str] = field(default_factory=list)


EXTRACTION_METHODS = ["Whole Text", "Page-wise", "Markdown", "Layout-aware", "Section-wise"]
CHUNKING_METHODS = ["Recursive", "Token", "Markdown Header", "Section-wise", "Semantic", "Hierarchical"]

