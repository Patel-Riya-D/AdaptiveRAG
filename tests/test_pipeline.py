from adaptive_rag.pipeline import run_pipeline
from adaptive_rag.core.models import BlockType, ChunkingOptions, DocumentBlock, NormalizedDocument, StructureFeatures
from adaptive_rag.evaluation.scorer import evaluate_chunks
from adaptive_rag.chunking.strategies import AVAILABLE_STRATEGIES


def test_pipeline_recommends_strategy_for_markdown():
    raw = b"""# Abstract

This paper demonstrates a retrieval system.

## Results

| Metric | Score |
| --- | --- |
| Recall | 0.91 |

The table shows retrieval quality.
"""
    result = run_pipeline(
        "paper.md",
        raw,
        ["Recursive Chunking", "Header-aware Chunking", "Table-aware Chunking"],
    )
    assert result["document"].blocks
    assert result["evaluations"]
    assert result["recommendation"].recommended_strategy


def test_markdown_with_table_prefers_section_strategy():
    raw = b"""# Overview

This markdown file has structure and one supporting table.

## Metrics

| Metric | Score |
| --- | --- |
| Recall | 0.91 |

The table is part of the section, not the whole document shape.
"""
    result = run_pipeline("notes.md", raw, list(AVAILABLE_STRATEGIES.keys()))

    assert result["features"].document_profile == "structured markdown document"
    assert result["recommendation"].recommended_strategy == "Section-aware Chunking"
    assert result["recommendation"].recommended_strategies[:2] == ["Section-aware Chunking", "Header-aware Chunking"]
    assert "Table-aware Chunking" in result["recommendation"].recommended_strategies


def test_python_file_prefers_function_aware_strategy():
    raw = b"""import pathlib

def load_data(path):
    return pathlib.Path(path).read_text()

class Runner:
    def run(self):
        return load_data("data.txt")
"""
    result = run_pipeline("worker.py", raw, list(AVAILABLE_STRATEGIES.keys()))

    assert result["features"].document_profile == "source code"
    assert result["recommendation"].recommended_strategy == "Function-aware Chunking"
    assert result["recommendation"].recommended_strategies == ["Function-aware Chunking"]


def test_python_comments_do_not_become_section_headings():
    raw = b"""# App setup
import pathlib

# Data helpers
def load_data(path):
    return pathlib.Path(path).read_text()

# Runner section
class Runner:
    def run(self):
        return load_data("data.txt")
"""
    result = run_pipeline("app.py", raw, list(AVAILABLE_STRATEGIES.keys()))

    assert result["features"].document_profile == "source code"
    assert result["features"].heading_count == 0
    assert result["recommendation"].recommended_strategy == "Function-aware Chunking"


def test_structured_research_prefers_section_aware_strategy():
    raw = b"""# Abstract

This paper studies adaptive retrieval chunking.

## Method

We compare splitting strategies across structured documents.

## Results

Section-aware strategies preserve research paper organization.
"""
    result = run_pipeline("research.md", raw, list(AVAILABLE_STRATEGIES.keys()))

    assert result["features"].document_profile == "structured markdown document"
    assert result["recommendation"].recommended_strategy == "Section-aware Chunking"


def test_research_pdf_generates_chunks_and_prefers_section_aware():
    import fitz

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "Abstract\n\nThis research paper evaluates chunking.\n\n"
        "Method\n\nWe compare adaptive and section-aware chunking.\n\n"
        "Results\n\nSection-aware chunks preserve paper structure.",
    )
    raw = pdf.tobytes()
    pdf.close()

    result = run_pipeline("research.pdf", raw, list(AVAILABLE_STRATEGIES.keys()))
    chunks = result["recommendation"].ranked_results[0].chunks

    assert result["features"].document_profile == "structured article or research paper"
    assert result["recommendation"].recommended_strategy == "Section-aware Chunking"
    assert chunks
    assert "uploaded as PDF" not in chunks[0].text


def test_research_docx_generates_chunks_and_prefers_section_aware():
    from io import BytesIO

    from docx import Document

    document = Document()
    document.add_heading("Abstract", level=1)
    document.add_paragraph("This DOCX research paper explains a retrieval pipeline.")
    document.add_heading("Methods", level=2)
    document.add_paragraph("We compare adaptive and section-aware chunking.")
    document.add_heading("Results", level=2)
    document.add_paragraph("Section-aware chunks preserve the report structure.")
    buffer = BytesIO()
    document.save(buffer)

    result = run_pipeline("report.docx", buffer.getvalue(), list(AVAILABLE_STRATEGIES.keys()))
    chunks = result["recommendation"].ranked_results[0].chunks

    assert result["features"].document_profile == "structured article or research paper"
    assert result["recommendation"].recommended_strategy == "Section-aware Chunking"
    assert chunks
    assert "uploaded as DOCX" not in chunks[0].text


def test_scanned_pdf_favors_ocr_over_header_aware():
    document = NormalizedDocument(
        document_id="scan001",
        filename="scan.pdf",
        file_type="pdf",
        text="scan.pdf appears to be a scanned PDF.",
        blocks=[
            DocumentBlock(
                block_id="B0001",
                block_type=BlockType.PARAGRAPH,
                text="scan.pdf appears to be a scanned PDF.",
                order_index=0,
                token_count=7,
            )
        ],
        metadata={"dependency_limited": True, "dependency_limited_reason": "scanned_pdf_no_text"},
    )
    features = StructureFeatures(
        document_profile="pdf",
        heading_count=0,
        heading_depth=0,
        heading_density=0,
        table_count=0,
        table_density=0,
        clause_density=0,
        code_symbol_density=0,
        avg_block_tokens=7,
        long_block_ratio=0,
        total_tokens=7,
        block_count=1,
    )

    options = ChunkingOptions()
    ocr_chunks = AVAILABLE_STRATEGIES["OCR-aware Chunking"].chunk(document, options)
    header_chunks = AVAILABLE_STRATEGIES["Header-aware Chunking"].chunk(document, options)

    ocr_score = evaluate_chunks(document, features, "OCR-aware Chunking", ocr_chunks).final_score
    header_score = evaluate_chunks(document, features, "Header-aware Chunking", header_chunks).final_score

    assert ocr_score > header_score


def test_unreadable_pdf_does_not_recommend_header_aware():
    result = run_pipeline("scanned.pdf", b"%PDF-1.4 invalid", list(AVAILABLE_STRATEGIES.keys()))

    assert result["document"].metadata["parser_output_only"] is True
    assert result["features"].document_profile == "pdf"
    assert result["recommendation"].recommended_strategy == "OCR-aware Chunking"


def test_text_pdf_extracts_real_content():
    import fitz

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Sample Resume\n\nExperience\nBuilt adaptive RAG systems.")
    raw = pdf.tobytes()
    pdf.close()

    result = run_pipeline("resume.pdf", raw, list(AVAILABLE_STRATEGIES.keys()))

    assert result["document"].metadata["dependency_limited"] is False
    assert "Built adaptive RAG systems" in result["document"].text
    assert "uploaded as PDF" not in result["recommendation"].ranked_results[0].chunks[0].text


def test_pdf_with_table_titles_prefers_table_aware_strategy():
    import fitz

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "Table 1: year-end financial statement\n"
        "2011 2010 2009\n"
        "Revenue 250,000 200,000 180,000\n"
        "Costs (100,000) (90,000) (75,000)\n\n"
        "Table 2: rainfall by continent\n"
        "Americas Asia Europe Africa\n"
        "Average 133 244 155 166\n"
        "24 hour high 27 28 29 20",
    )
    raw = pdf.tobytes()
    pdf.close()

    result = run_pipeline("tables.pdf", raw, list(AVAILABLE_STRATEGIES.keys()))

    assert result["features"].document_profile == "financial or tabular report"
    assert result["features"].table_count >= 1
    assert result["recommendation"].recommended_strategy == "Table-aware Chunking"
    assert result["recommendation"].recommended_strategies == ["Table-aware Chunking", "Multi-modal Chunking"]
