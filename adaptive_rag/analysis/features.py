from __future__ import annotations

from adaptive_rag.core.models import BlockType, NormalizedDocument, StructureFeatures


def analyze_structure(document: NormalizedDocument) -> StructureFeatures:
    blocks = document.blocks
    block_count = max(len(blocks), 1)
    total_tokens = sum(block.token_count for block in blocks)
    heading_blocks = [block for block in blocks if block.block_type == BlockType.HEADING]
    table_blocks = [block for block in blocks if block.block_type == BlockType.TABLE]
    clause_blocks = [block for block in blocks if block.block_type == BlockType.CLAUSE]
    code_blocks = [block for block in blocks if block.block_type in {BlockType.CODE, BlockType.FUNCTION}]
    long_blocks = [block for block in blocks if block.token_count > 250]

    features = StructureFeatures(
        document_profile="generic",
        heading_count=len(heading_blocks),
        heading_depth=max((block.heading_level or 0 for block in heading_blocks), default=0),
        heading_density=len(heading_blocks) / block_count,
        table_count=len(table_blocks),
        table_density=len(table_blocks) / block_count,
        clause_density=len(clause_blocks) / block_count,
        code_symbol_density=len(code_blocks) / block_count,
        avg_block_tokens=total_tokens / block_count,
        long_block_ratio=len(long_blocks) / block_count,
        total_tokens=total_tokens,
        block_count=len(blocks),
    )
    features.document_profile = classify_document(document, features)
    return features


def classify_document(document: NormalizedDocument, features: StructureFeatures) -> str:
    text_lower = document.text.lower()
    if document.file_type in {"py", "js", "ts", "java", "go", "rs", "cpp", "c", "cs"}:
        return "source code"
    if document.file_type in {"html", "htm"}:
        return "html documentation"
    if document.metadata.get("dependency_limited") and document.file_type == "pdf":
        return "pdf"
    if features.clause_density >= 0.2:
        return "legal or policy document"
    if document.file_type in {"md", "markdown"} and features.heading_count:
        return "structured markdown document"
    research_markers = ("abstract", "method", "methods", "results", "conclusion", "references")
    research_marker_count = sum(1 for marker in research_markers if marker in text_lower)
    if document.file_type in {"pdf", "docx"} and features.heading_count >= 2 and research_marker_count >= 2:
        return "structured article or research paper"
    if features.table_density >= 0.18:
        return "financial or tabular report"
    if features.heading_depth >= 2 and features.heading_density >= 0.12:
        return "structured article or research paper"
    if features.avg_block_tokens < 45 and features.heading_density >= 0.08:
        return "resume or profile"
    return "generic document"
