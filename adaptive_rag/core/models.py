from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class BlockType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    CODE = "code"
    FUNCTION = "function"
    CLAUSE = "clause"


@dataclass
class DocumentBlock:
    block_id: str
    block_type: BlockType
    text: str
    order_index: int
    heading_level: int | None = None
    section_path: list[str] = field(default_factory=list)
    page_number: int | None = None
    token_count: int = 0
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)


@dataclass
class NormalizedDocument:
    document_id: str
    filename: str
    file_type: str
    text: str
    blocks: list[DocumentBlock]
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)


@dataclass
class StructureFeatures:
    document_profile: str
    heading_count: int
    heading_depth: int
    heading_density: float
    table_count: int
    table_density: float
    clause_density: float
    code_symbol_density: float
    avg_block_tokens: float
    long_block_ratio: float
    total_tokens: int
    block_count: int


@dataclass
class ChunkingOptions:
    max_tokens: int = 220
    overlap_tokens: int = 35
    min_tokens: int = 30


@dataclass
class Chunk:
    chunk_id: str
    strategy: str
    chunk_type: str
    text: str
    source_block_ids: list[str]
    token_count: int
    section_path: list[str] = field(default_factory=list)
    heading: str | None = None
    parent_chunk_id: str | None = None
    child_chunk_ids: list[str] = field(default_factory=list)
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)


@dataclass
class ChunkEvaluation:
    strategy: str
    chunks: list[Chunk]
    metrics: dict[str, float]
    final_score: float
    strengths: list[str]
    weaknesses: list[str]


@dataclass
class RecommendationReport:
    document_id: str
    document_profile: str
    recommended_strategy: str
    confidence: float
    ranked_results: list[ChunkEvaluation]
    explanation: list[str]
    recommended_strategies: list[str] = field(default_factory=list)
    strategy_reasons: dict[str, str] = field(default_factory=dict)
