# Data Models

Use typed dataclasses or Pydantic models so parsers, chunkers, evaluators, and UI components share one contract.

## Normalized Document

```python
class NormalizedDocument:
    document_id: str
    filename: str
    file_type: str
    text: str
    blocks: list[DocumentBlock]
    tables: list[TableBlock]
    images: list[ImageBlock]
    metadata: DocumentMetadata
```

## Document Block

```python
class DocumentBlock:
    block_id: str
    block_type: str
    text: str
    page_number: int | None
    section_path: list[str]
    heading_level: int | None
    dom_path: str | None
    bbox: BoundingBox | None
    token_count: int
    order_index: int
    confidence: float | None
    metadata: dict
```

Common `block_type` values:

- paragraph
- heading
- list_item
- table
- image
- caption
- code
- function
- class
- clause
- page_break

## Structure Features

```python
class StructureFeatures:
    document_profile: str
    page_count: int
    heading_depth: int
    heading_density: float
    table_density: float
    image_density: float
    layout_complexity: float
    ocr_noise_ratio: float
    clause_density: float
    code_symbol_density: float
    dom_depth: int
    avg_block_tokens: float
    long_block_ratio: float
    detected_languages: list[str]
```

## Chunk

```python
class Chunk:
    chunk_id: str
    strategy: str
    chunk_type: str
    text: str
    source_block_ids: list[str]
    parent_chunk_id: str | None
    child_chunk_ids: list[str]
    page_numbers: list[int]
    section_path: list[str]
    heading: str | None
    dom_path: str | None
    token_count: int
    bbox_union: BoundingBox | None
    tables: list[str]
    images: list[str]
    metadata: dict
```

## Chunk Evaluation

```python
class ChunkEvaluation:
    strategy: str
    chunks: list[Chunk]
    metrics: dict[str, float]
    final_score: float
    strengths: list[str]
    weaknesses: list[str]
    warnings: list[str]
```

Recommended metric keys:

- semantic_continuity
- layout_preservation
- table_preservation
- hierarchy_preservation
- chunk_quality
- retrieval_suitability
- duplication_penalty
- fragmentation_penalty

## Recommendation Report

```python
class RecommendationReport:
    document_id: str
    document_profile: str
    recommended_strategy: str
    recommended_strategy_mix: list[str]
    confidence: float
    ranked_results: list[ChunkEvaluation]
    explanation: list[str]
    feature_summary: dict[str, float | str | int]
```

## Chunk Card Fields

Each Streamlit card should display:

- chunk id
- strategy
- chunk type
- page or source span
- heading or section path
- content preview
- token count
- parent chunk
- child count
- table/image references
- score badges

