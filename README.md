# Adaptive Chunking Visualization Platform

Design blueprint for a Streamlit platform that helps RAG builders upload documents, apply multiple chunking strategies, visualize chunk boundaries, compare chunk quality, and recommend the best strategy for each document.

## Core Workflow

1. Upload documents: PDF, DOCX, HTML, Markdown, TXT, scanned PDF, or source code.
2. Parse content into normalized blocks with text, layout, table, image, hierarchy, and source metadata.
3. Analyze document structure and detect features such as headings, clauses, tables, pages, DOM nodes, OCR noise, and functions.
4. Classify the document into one or more document profiles.
5. Recommend candidate chunking strategies.
6. Generate chunks with selected strategies.
7. Visualize chunk boundaries, cards, hierarchy, layout/table preservation, and side-by-side comparisons.
8. Score chunk outputs for semantic continuity, structure preservation, chunk quality, and retrieval suitability.
9. Present the best strategy with explainable evidence.

## UI Constraint

The Streamlit UI intentionally uses native Streamlit components only. Do not add custom CSS; prefer built-in widgets such as columns, tabs, expanders, metrics, sliders, multiselects, text areas, and JSON viewers.

## Runtime Dependencies

Install dependencies before running the app:

```bash
pip install -r requirements.txt
```

For PDF and DOCX extraction quality, `PyMuPDF` and `python-docx` are required. Without them, uploads still run but use fallback parser output and recommendations can be less reliable.

## Recommended Architecture

```text
Streamlit UI
  -> upload, preview, strategy controls, comparison views, recommendation panel

Application Services
  -> orchestration, run state, experiment history, report generation

Document Pipeline
  -> parsing, normalization, feature detection, classification

Chunking Engine
  -> fixed, recursive, semantic, header-aware, section-aware, layout-aware,
     table-aware, clause-aware, OCR-aware, function-aware, DOM-aware,
     parent-child, multimodal, adaptive

Evaluation Engine
  -> structural preservation, semantic continuity, table/layout retention,
     hierarchy retention, retrieval-oriented quality metrics

Recommendation Engine
  -> rule-based baseline first, optional learned/ranking model later

Storage
  -> local artifact cache for uploads, parsed blocks, chunks, metrics, run reports
```

## Proposed Folder Structure

```text
adaptive_rag/
  app/
    streamlit_app.py
    pages/
      01_upload.py
      02_analyze.py
      03_compare.py
      04_recommend.py
    components/
      document_preview.py
      chunk_cards.py
      hierarchy_tree.py
      strategy_compare.py
      recommendation_panel.py
  core/
    models.py
    config.py
    exceptions.py
  parsers/
    base.py
    pdf_parser.py
    docx_parser.py
    html_parser.py
    markdown_parser.py
    text_parser.py
    ocr_pdf_parser.py
    code_parser.py
  analysis/
    feature_detector.py
    document_classifier.py
    structure_analyzer.py
  chunking/
    base.py
    fixed.py
    recursive.py
    semantic.py
    header_aware.py
    section_aware.py
    layout_aware.py
    table_aware.py
    clause_aware.py
    ocr_aware.py
    function_aware.py
    dom_aware.py
    parent_child.py
    multimodal.py
    adaptive.py
  evaluation/
    metrics.py
    comparator.py
    retrieval_probe.py
    scorer.py
  recommendation/
    rules.py
    ranker.py
    explanations.py
  storage/
    artifact_store.py
    run_repository.py
  utils/
    tokenization.py
    embeddings.py
    filetype.py
tests/
docs/
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/DATA_MODELS.md](docs/DATA_MODELS.md), and [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the detailed design.
