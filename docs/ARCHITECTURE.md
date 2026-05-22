# Architecture

## Design Principles

- Normalize every document into a shared block model before chunking.
- Keep parsing, chunking, evaluation, and recommendation separate.
- Make each chunking strategy pluggable behind one interface.
- Store intermediate artifacts so users can inspect why a strategy won.
- Start with explainable rules, then add learned ranking once enough runs exist.

## Backend Pipeline

```text
UploadedFile
  -> FileTypeDetector
  -> Parser
  -> NormalizedDocument
  -> StructureAnalyzer
  -> FeatureDetector
  -> DocumentClassifier
  -> StrategyRecommender
  -> ChunkingEngine
  -> ChunkEvaluator
  -> ComparisonReport
  -> Streamlit Views
```

## Main Modules

### Parsers

Each parser outputs a `NormalizedDocument` containing ordered blocks:

- `PDFParser`: text blocks, page numbers, headings where available, tables/images where extractable.
- `OCRPDFParser`: scanned page images, OCR text spans, confidence scores, detected reading order.
- `DOCXParser`: paragraphs, headings, tables, lists, page-like section metadata where possible.
- `HTMLParser`: DOM path, tags, headings, tables, code blocks, links.
- `MarkdownParser`: heading hierarchy, lists, fenced code, tables.
- `TextParser`: paragraphs, line density, simple section boundaries.
- `CodeParser`: language, symbols, functions/classes, imports, comments.

### Analysis

`StructureAnalyzer` computes document shape:

- page count, block count, average block length
- heading depth and section density
- table count and table text ratio
- image count and image proximity to text
- layout complexity and column likelihood
- OCR confidence and noise ratio
- clause/list density
- function/class density for source code
- DOM depth and semantic tag distribution for HTML

`DocumentClassifier` maps features to profiles:

- research paper
- resume
- legal document
- financial report
- HTML documentation
- scanned PDF
- source code
- generic article/report

## Chunking Engine

Every strategy implements:

```python
class ChunkingStrategy:
    name: str

    def supports(self, document: NormalizedDocument) -> bool:
        ...

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        ...
```

Strategies:

- Fixed-size: token/window baseline with overlap.
- Recursive: split by paragraph, sentence, and token limits.
- Semantic: split using embedding similarity valleys.
- Header-aware: preserve heading paths.
- Section-aware: split by detected major sections.
- Layout-aware: preserve page, column, region, image proximity, and reading order.
- Table-aware: keep tables intact and attach surrounding context.
- Clause-aware: preserve clauses, numbered sections, definitions, and references.
- OCR-aware: account for low-confidence spans and scanned page boundaries.
- Function-aware: split code by function, class, module, and imports.
- DOM-aware: split HTML by DOM subtrees and semantic tags.
- Parent-child: create coarse parent sections and smaller retrievable child chunks.
- Multi-modal: bind text chunks to nearby tables/images/captions.
- Adaptive: choose and combine strategies based on detected features.

## Visualization System

Streamlit views should be backed by the same data objects the evaluator uses:

- Document preview: original block order, page/DOM/section context, detected tables/images.
- Chunk boundary overlay: color-coded boundaries and strategy labels.
- Chunk cards: content preview, metadata, token count, scores, source span.
- Hierarchy tree: parent chunks, child chunks, headings, DOM path, functions/classes.
- Side-by-side compare: selected strategies aligned by source span.
- Recommendation panel: winner, score breakdown, evidence, warnings.

## Recommendation Engine

Start with a transparent hybrid approach:

1. Rule-based candidate selection from document features.
2. Generate chunks for candidates plus baselines.
3. Score every result.
4. Rank by weighted metrics.
5. Explain the recommendation using top positive and negative signals.

Example rules:

- High table ratio -> prioritize table-aware.
- Strong heading hierarchy -> prioritize section-aware, header-aware, parent-child.
- OCR confidence present or scanned pages -> prioritize OCR-aware and layout-aware.
- Source code symbols -> prioritize function-aware.
- HTML DOM structure -> prioritize DOM-aware.
- Legal clause density -> prioritize clause-aware.
- Resume-like layout -> prioritize layout-aware.

## Evaluation Metrics

Use a 0-100 score for each dimension:

- Semantic continuity: embedding similarity inside chunk, boundary coherence, topic drift.
- Layout preservation: page/column/region continuity, reading order confidence.
- Table preservation: intact table cells, caption/context attachment, no row fragmentation.
- Hierarchy preservation: heading path retained, parent-child links valid.
- Chunk quality: token size health, overlap efficiency, low duplication, complete sentences.
- Retrieval suitability: query probe recall, answer containment, focused context, low noise.

The final score should be weighted by document type. For example, financial reports should weight table preservation higher than generic articles.

