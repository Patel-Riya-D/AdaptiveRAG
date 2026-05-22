# Implementation Plan

## Phase 1: Usable Baseline

Goal: upload documents, parse text, run basic strategies, and compare chunks visually.

- Build Streamlit shell with upload, preview, strategy selection, chunk cards, and comparison tabs.
- Implement parsers for TXT, Markdown, HTML, DOCX, and text-based PDF.
- Implement fixed-size, recursive, header-aware, section-aware, DOM-aware, and function-aware chunking.
- Add metadata: token count, section path, page number, source block ids.
- Add simple scoring: token size health, sentence completeness, heading preservation, table intactness.
- Add rule-based recommendation.

## Phase 2: Structure-Aware Quality

Goal: preserve complex document structure and make recommendations more trustworthy.

- Add table-aware chunking for Markdown, HTML, DOCX, and PDF tables.
- Add layout-aware PDF parsing with bounding boxes and page regions.
- Add parent-child chunking and hierarchy tree visualization.
- Add clause-aware chunking for legal-style documents.
- Add side-by-side boundary comparison by source span.
- Add weighted scoring by document profile.

## Phase 3: Scanned And Multi-Modal Documents

Goal: support scanned PDFs and visual preservation.

- Add OCR-aware parser using OCR confidence and page image references.
- Add scanned page preview with OCR text overlay.
- Add image/caption proximity preservation.
- Add multi-modal chunk model for text-table-image bundles.
- Add warnings for low OCR confidence and uncertain reading order.

## Phase 4: Retrieval Evaluation

Goal: estimate downstream RAG usefulness.

- Generate synthetic probe queries from headings, tables, definitions, and entities.
- Embed chunks and probes.
- Score retrieval recall, precision, answer containment, and noise.
- Add retrieval suitability chart in comparison view.
- Export recommendation report as JSON.

## Phase 5: Adaptive Strategy

Goal: combine strategies automatically.

- Create adaptive planner that selects per-region strategies.
- Example: section-aware for paper body, table-aware for result tables, parent-child for long sections.
- Add strategy mix visualization.
- Persist experiment history for future ranking data.
- Optionally train a ranker from accepted recommendations and retrieval results.

## Suggested Dependencies

- Streamlit for UI.
- Pydantic for shared models.
- Tiktoken or a local tokenizer for token counts.
- PyMuPDF or pdfplumber for PDF parsing.
- Unstructured or python-docx for DOCX.
- BeautifulSoup or selectolax for HTML.
- markdown-it-py for Markdown.
- tree-sitter for source code parsing.
- pytesseract or PaddleOCR for scanned PDFs.
- sentence-transformers or OpenAI embeddings for semantic scoring.
- scikit-learn or numpy for similarity and ranking utilities.

## First Milestone Acceptance Criteria

- A user can upload a Markdown, TXT, HTML, DOCX, or PDF document.
- The app shows normalized document blocks.
- The user can select at least three chunking strategies.
- The app displays chunk cards with source metadata.
- The app compares strategies side-by-side.
- The app recommends one strategy and explains the decision.

