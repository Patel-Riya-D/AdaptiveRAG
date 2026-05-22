from __future__ import annotations

from statistics import mean

from adaptive_rag.core.models import BlockType, Chunk, ChunkEvaluation, NormalizedDocument, StructureFeatures


def evaluate_chunks(
    document: NormalizedDocument,
    features: StructureFeatures,
    strategy: str,
    chunks: list[Chunk],
) -> ChunkEvaluation:
    if not chunks:
        return ChunkEvaluation(strategy, [], {}, 0.0, [], ["No chunks generated"])

    token_health = _token_health(chunks, features)
    hierarchy = _hierarchy_preservation(features, chunks)
    table = _table_preservation(document, chunks)
    semantic = _semantic_continuity(chunks, features)
    retrieval = _retrieval_suitability(chunks)
    layout = _layout_preservation(strategy, features)

    weights = _weights_for_profile(features.document_profile)
    metrics = {
        "chunk_quality": token_health,
        "hierarchy_preservation": hierarchy,
        "table_preservation": table,
        "semantic_continuity": semantic,
        "retrieval_suitability": retrieval,
        "layout_preservation": layout,
        "strategy_fit": _strategy_fit(strategy, features, document),
    }
    final_score = sum(metrics[key] * weights[key] for key in metrics)
    strengths = [name.replace("_", " ") for name, value in metrics.items() if value >= 75]
    weaknesses = [name.replace("_", " ") for name, value in metrics.items() if value < 55]
    return ChunkEvaluation(strategy, chunks, metrics, round(final_score, 1), strengths, weaknesses)


def _token_health(chunks: list[Chunk], features: StructureFeatures) -> float:
    scores = []
    source_code = "source code" in features.document_profile
    for chunk in chunks:
        if source_code and 8 <= chunk.token_count <= 350:
            scores.append(95)
        elif source_code and 4 <= chunk.token_count < 8:
            scores.append(72)
        elif 80 <= chunk.token_count <= 350:
            scores.append(95)
        elif 40 <= chunk.token_count < 80 or 350 < chunk.token_count <= 550:
            scores.append(72)
        else:
            scores.append(45)
    return round(mean(scores), 1)


def _hierarchy_preservation(features: StructureFeatures, chunks: list[Chunk]) -> float:
    if features.heading_count == 0:
        return 65.0
    chunks_with_sections = sum(1 for chunk in chunks if chunk.section_path or chunk.heading)
    return round(100 * chunks_with_sections / max(len(chunks), 1), 1)


def _table_preservation(document: NormalizedDocument, chunks: list[Chunk]) -> float:
    table_blocks = [block for block in document.blocks if block.block_type == BlockType.TABLE]
    if not table_blocks:
        return 70.0
    preserved = 0
    for table in table_blocks:
        if any(table.block_id in chunk.source_block_ids and chunk.metadata.get("preserves_table") for chunk in chunks):
            preserved += 1
    return round(100 * preserved / len(table_blocks), 1)


def _semantic_continuity(chunks: list[Chunk], features: StructureFeatures) -> float:
    if "source code" in features.document_profile:
        complete = sum(1 for chunk in chunks if chunk.text.rstrip().endswith((")", "]", "}", "'", '"')) or "\n" in chunk.text)
        return round(60 + 40 * complete / max(len(chunks), 1), 1)
    complete = sum(1 for chunk in chunks if chunk.text.endswith((".", "?", "!", "`", "|")))
    return round(55 + 45 * complete / max(len(chunks), 1), 1)


def _retrieval_suitability(chunks: list[Chunk]) -> float:
    if len(chunks) == 1:
        return 55.0
    avg_tokens = mean(chunk.token_count for chunk in chunks)
    if 90 <= avg_tokens <= 300:
        return 88.0
    if 50 <= avg_tokens <= 450:
        return 72.0
    return 48.0


def _layout_preservation(strategy: str, features: StructureFeatures) -> float:
    if "Table-aware" in strategy and features.table_count:
        return 82.0
    if ("Header-aware" in strategy or "Section-aware" in strategy) and features.heading_count:
        return 78.0
    if "Fixed-size" in strategy:
        return 45.0
    return 65.0


def _strategy_fit(strategy: str, features: StructureFeatures, document: NormalizedDocument) -> float:
    if document.metadata.get("dependency_limited"):
        reason = document.metadata.get("dependency_limited_reason")
        if reason in {"scanned_pdf_no_text", "pdf_no_text"} and document.file_type == "pdf":
            if "OCR-aware" in strategy:
                return 88.0
            if "Adaptive" in strategy:
                return 70.0
            return 42.0
        if reason == "docx_no_text" and document.file_type == "docx":
            if "Adaptive" in strategy:
                return 70.0
            if "Recursive" in strategy:
                return 66.0
            return 45.0
        if document.file_type == "pdf" and "OCR-aware" in strategy:
            return 72.0
        if "Adaptive" in strategy:
            return 58.0
        return 45.0

    profile = features.document_profile
    if document.file_type in {"py", "js", "ts", "java", "go", "rs", "cpp", "c", "cs"}:
        if "Function-aware" in strategy:
            return 100.0
        if "Adaptive" in strategy:
            return 88.0
        if "Section-aware" in strategy or "Header-aware" in strategy:
            return 42.0
        return 58.0
    if document.file_type in {"md", "markdown"} and features.heading_count:
        if "Section-aware" in strategy or "Parent-Child" in strategy:
            return 98.0
        if "Header-aware" in strategy or "Adaptive" in strategy:
            return 92.0
        if "Table-aware" in strategy or "Multi-modal" in strategy:
            return 70.0 if features.table_count else 48.0
        return 60.0
    if features.table_count and ("Table-aware" in strategy or "Multi-modal" in strategy):
        return 96.0
    if "legal" in profile and "Clause-aware" in strategy:
        return 96.0
    if "source code" in profile and "Function-aware" in strategy:
        return 96.0
    if "html" in profile and "DOM-aware" in strategy:
        return 96.0
    if ("research" in profile or "structured" in profile) and ("Section-aware" in strategy or "Parent-Child" in strategy):
        return 94.0
    if "resume" in profile and "Layout-aware" in strategy:
        return 92.0
    if "Adaptive" in strategy:
        return 84.0
    if "Fixed-size" in strategy:
        return 48.0
    return 64.0


def _weights_for_profile(profile: str) -> dict[str, float]:
    weights = {
        "chunk_quality": 0.17,
        "hierarchy_preservation": 0.15,
        "table_preservation": 0.12,
        "semantic_continuity": 0.17,
        "retrieval_suitability": 0.17,
        "layout_preservation": 0.07,
        "strategy_fit": 0.15,
    }
    if "tabular" in profile:
        weights["table_preservation"] = 0.24
        weights["semantic_continuity"] = 0.12
        weights["chunk_quality"] = 0.14
        weights["strategy_fit"] = 0.2
    elif "research" in profile or "structured" in profile:
        weights["hierarchy_preservation"] = 0.24
        weights["table_preservation"] = 0.07
        weights["strategy_fit"] = 0.2
    elif "source code" in profile:
        weights["hierarchy_preservation"] = 0.1
        weights["semantic_continuity"] = 0.23
        weights["retrieval_suitability"] = 0.21
        weights["strategy_fit"] = 0.24
    elif "legal" in profile:
        weights["hierarchy_preservation"] = 0.2
        weights["semantic_continuity"] = 0.18
        weights["strategy_fit"] = 0.24
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()}
