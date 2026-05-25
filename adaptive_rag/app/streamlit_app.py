from __future__ import annotations

import json
import html
import sys
from dataclasses import asdict
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_rag.chunking.strategies import AVAILABLE_STRATEGIES
from adaptive_rag.core.models import ChunkEvaluation, ChunkingOptions
from adaptive_rag.pipeline import run_pipeline
from adaptive_rag.recommendation.engine import recommended_candidates


st.set_page_config(page_title="Adaptive Chunking RAG", layout="wide")


PIPELINE_CACHE_VERSION = "legal-clause-detection-v1"

EXPERIMENTAL_STRATEGIES = {
    "OCR-aware Chunking",
    "Layout-aware Chunking",
    "DOM-aware Chunking",
    "Multi-modal Chunking",
}

STRATEGY_DESCRIPTIONS = {
    "Fixed-size Chunking": "Splits by token windows. Useful as a simple baseline.",
    "Recursive Chunking": "Splits on natural text boundaries before falling back to size.",
    "Semantic Chunking": "Keeps paragraph-like units together.",
    "Header-aware Chunking": "Starts new chunks around detected headings.",
    "Section-aware Chunking": "Groups content by document sections.",
    "Layout-aware Chunking": "Experimental layout-oriented view for visual documents.",
    "Table-aware Chunking": "Keeps table-like blocks intact.",
    "Clause-aware Chunking": "Targets numbered legal or policy clauses.",
    "OCR-aware Chunking": "Experimental path for scanned or unreadable PDFs.",
    "Function-aware Chunking": "Keeps source-code functions and classes together.",
    "DOM-aware Chunking": "Experimental HTML/documentation-oriented chunking.",
    "Parent-Child Chunking": "Creates broad parent sections and smaller retrievable children.",
    "Multi-modal Chunking": "Experimental table/image-style preservation path.",
    "Adaptive Chunking": "Chooses a strategy based on detected document features.",
}


def main() -> None:
    _apply_app_styles()
    st.title("Adaptive Chunking Visualization Platform")
    st.caption("Upload a document and let the system automatically identify the best chunking strategy.")

    uploaded = st.file_uploader(
        "Upload document",
        type=["txt", "md", "markdown", "html", "htm", "pdf", "docx", "py", "js", "ts", "java", "go", "rs", "cpp", "c", "cs"],
        accept_multiple_files=False,
    )

    with st.sidebar:
        st.header("Chunking Controls")
        max_tokens = st.slider("Max tokens per chunk", min_value=80, max_value=1500, value=220, step=20)
        overlap_tokens = st.slider("Overlap tokens", min_value=0, max_value=160, value=35, step=5)
        if st.button("Clear analysis cache", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.divider()
        st.write("Strategy selection is automatic.")
        st.write("The main view focuses on strategies that fit the uploaded document.")

    if uploaded is None:
        _empty_state()
        return

    raw = uploaded.getvalue()
    result = _run_pipeline_cached(uploaded.name, raw, max_tokens, overlap_tokens, PIPELINE_CACHE_VERSION)

    document = result["document"]
    features = result["features"]
    evaluations: list[ChunkEvaluation] = result["evaluations"]
    recommendation = result["recommendation"]
    visible_evaluations = _visible_evaluations(document, features, evaluations, recommendation)

    if document.metadata.get("dependency_limited"):
        _parser_warning(document)

    _recommendation_panel(document, features, recommendation)
    _download_panel(document, features, recommendation)
    _document_summary(document, features)

    tabs = st.tabs(["Chunk Cards", "Developer Metadata"])
    with tabs[0]:
        _chunk_cards(document, visible_evaluations, recommendation.recommended_strategy)
    with tabs[1]:
        _metadata(document, features, evaluations)


@st.cache_data(show_spinner="Analyzing document and evaluating chunking strategies...")
def _run_pipeline_cached(filename: str, raw: bytes, max_tokens: int, overlap_tokens: int, cache_version: str) -> dict:
    options = ChunkingOptions(max_tokens=max_tokens, overlap_tokens=overlap_tokens)
    return run_pipeline(filename, raw, list(AVAILABLE_STRATEGIES.keys()), options)


def _apply_app_styles() -> None:
    st.markdown(
        """
        <style>
        div[data-testid="stTextArea"] textarea:disabled {
            background-color: #f8fafc;
            color: #1f2937;
            -webkit-text-fill-color: #1f2937;
            opacity: 1;
        }

        div[data-testid="stTextArea"] label,
        div[data-testid="stTextArea"] label p {
            color: #334155;
            opacity: 1;
        }

        .chunk-card {
            border: 1px solid #d9e2ec;
            border-radius: 8px;
            padding: 0.9rem 1rem;
            margin: 0.6rem 0 1rem;
            background: #f8fafc;
        }

        .chunk-card.parent-chunk {
            border-color: #2563eb;
            background: #eff6ff;
        }

        .chunk-card.child-chunk {
            border-color: #94a3b8;
            border-left: 5px solid #64748b;
            margin-left: 1.25rem;
            background: #ffffff;
        }

        .chunk-role {
            display: inline-block;
            border-radius: 999px;
            padding: 0.12rem 0.55rem;
            margin-right: 0.45rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            text-transform: uppercase;
        }

        .parent-role {
            background: #dbeafe;
            color: #1d4ed8;
        }

        .child-role {
            background: #f1f5f9;
            color: #475569;
        }

        .parent-child-summary {
            color: #334155;
            font-size: 0.95rem;
            margin: 0.7rem 0 0.4rem;
        }

        .chunk-title {
            color: #111827;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }

        .chunk-meta {
            color: #475569;
            font-size: 0.85rem;
            margin-bottom: 0.65rem;
        }

        .chunk-text {
            color: #1f2937;
            white-space: pre-wrap;
            line-height: 1.5;
            max-height: 16rem;
            overflow: auto;
        }

        .strategy-note {
            color: #475569;
            font-size: 0.9rem;
            margin-top: -0.35rem;
            margin-bottom: 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _empty_state() -> None:
    st.info("Upload a document to start the adaptive chunking workflow.")
    st.subheader("Supported files")
    st.write("TXT, Markdown, HTML, source code, PDF, and DOCX files are supported. PDF and DOCX quality depends on the extraction dependencies installed in the running environment.")
    st.subheader("What you will see")
    st.write("Document structure, automatic strategy evaluation, generated chunks, score evidence, and a recommendation panel.")


def _recommendation_panel(document, features, recommendation) -> None:
    st.subheader("Recommended Chunking Strategy Plan")
    left, right = st.columns([2, 1])
    with left:
        strategy_plan = _recommended_strategy_plan(recommendation)
        st.success(_strategy_plan_title(strategy_plan))
        for line in recommendation.explanation:
            st.write(line)
        _render_strategy_plan(strategy_plan, recommendation)
    with right:
        st.metric("Confidence", f"{recommendation.confidence:.1f}%")
    if recommendation.ranked_results:
        best = recommendation.ranked_results[0]
        st.info(_strategy_selection_reason(document, features, recommendation))
        st.dataframe(_metric_rows(best), width="stretch", hide_index=True)


def _recommended_strategy_plan(recommendation) -> list[str]:
    plan = list(getattr(recommendation, "recommended_strategies", []) or [])
    if not plan and recommendation.recommended_strategy != "No recommendation":
        plan = [recommendation.recommended_strategy]
    return plan


def _strategy_plan_title(strategy_plan: list[str]) -> str:
    if len(strategy_plan) <= 1:
        return strategy_plan[0] if strategy_plan else "No recommendation"
    return "Primary: " + strategy_plan[0] + " | Also use: " + ", ".join(strategy_plan[1:])


def _render_strategy_plan(strategy_plan: list[str], recommendation) -> None:
    reasons = getattr(recommendation, "strategy_reasons", {}) or {}
    if len(strategy_plan) <= 1:
        strategy = strategy_plan[0] if strategy_plan else recommendation.recommended_strategy
        st.markdown(
            f'<div class="strategy-note">{STRATEGY_DESCRIPTIONS.get(strategy, "")}</div>',
            unsafe_allow_html=True,
        )
        return

    st.write("Recommended strategy plan:")
    for index, strategy in enumerate(strategy_plan):
        role = "Primary" if index == 0 else "Also use"
        reason = reasons.get(strategy) or STRATEGY_DESCRIPTIONS.get(strategy, "")
        st.write(f"{role}: {strategy} - {reason}")


def _strategy_selection_reason(document, features, recommendation) -> str:
    best = recommendation.ranked_results[0]
    runner_up = recommendation.ranked_results[1] if len(recommendation.ranked_results) > 1 else None
    document_signals = _document_signal_summary(document, features)
    strategy_plan = _recommended_strategy_plan(recommendation)
    strategy_reasons = getattr(recommendation, "strategy_reasons", {}) or {}
    if len(strategy_plan) > 1:
        strategy_reason = "The selected plan combines " + ", ".join(strategy_plan) + " because this document has multiple useful structure signals."
    else:
        strategy = strategy_plan[0] if strategy_plan else best.strategy
        strategy_reason = strategy_reasons.get(strategy) or _strategy_fit_reason(strategy, document, features)
    score_context = f"It received a score of {best.final_score:.1f}/100."
    if runner_up:
        gap = best.final_score - runner_up.final_score
        if gap >= 0:
            score_context += f" The next closest strategy was {runner_up.strategy} at {runner_up.final_score:.1f}/100."
        else:
            score_context += (
                f" {runner_up.strategy} had a higher raw score ({runner_up.final_score:.1f}/100), "
                "but the recommendation prefers the strategy that best matches the detected document format."
            )
    return f"Why selected: The document looks like {document_signals}. {strategy_reason} {score_context}"


def _document_signal_summary(document, features) -> str:
    signals = [features.document_profile, f"{document.file_type.upper()} file"]
    if features.heading_count:
        signals.append(f"{features.heading_count} heading block(s)")
    if features.table_count:
        signals.append(f"{features.table_count} table-like block(s)")
    if features.clause_density:
        signals.append("numbered clause-style text")
    if features.code_symbol_density:
        signals.append("source-code blocks")
    if document.metadata.get("dependency_limited"):
        reason = str(document.metadata.get("dependency_limited_reason") or "limited parser output")
        signals.append(reason.replace("_", " "))
    return ", ".join(signals)


def _strategy_fit_reason(strategy: str, document, features) -> str:
    if strategy == "DOM-aware Chunking":
        return "DOM-aware Chunking is used because HTML-style documents are best chunked around page structure and document nodes."
    if strategy == "Function-aware Chunking":
        return "Function-aware Chunking is used because source code should preserve functions, classes, and code blocks instead of splitting only by size."
    if strategy == "Section-aware Chunking":
        return "Section-aware Chunking is used because the document has headings or research-style sections, so chunks should follow the section hierarchy."
    if strategy == "Header-aware Chunking":
        return "Header-aware Chunking is used because headings were detected, so chunk boundaries should respect those headings."
    if strategy == "Table-aware Chunking":
        return "Table-aware Chunking is used because table-like blocks were detected and should stay intact inside chunks."
    if strategy == "Clause-aware Chunking":
        return "Clause-aware Chunking is used because the text looks like legal or policy content with numbered clauses."
    if strategy == "OCR-aware Chunking":
        return "OCR-aware Chunking is used because the PDF parser could not extract normal readable text, which often means scanned or image-only content."
    if strategy == "Layout-aware Chunking":
        return "Layout-aware Chunking is used because resume or PDF-style documents often depend on visual layout and block order."
    if strategy == "Parent-Child Chunking":
        return "Parent-Child Chunking is used because structured documents benefit from broad parent sections plus smaller retrieval chunks."
    if strategy == "Multi-modal Chunking":
        return "Multi-modal Chunking is used because table-like or mixed-format content needs preservation beyond plain paragraphs."
    if strategy == "Recursive Chunking":
        return "Recursive Chunking is used because the document is mostly plain text, so natural text boundaries are a good default."
    if strategy == "Fixed-size Chunking":
        return "Fixed-size Chunking is used as a simple baseline when stronger document structure is limited."
    return "Adaptive Chunking is used because the system selects chunk boundaries from the detected document structure."


def _metric_rows(evaluation: ChunkEvaluation) -> list[dict[str, str | float]]:
    rows = []
    for metric, value in evaluation.metrics.items():
        rows.append(
            {
                "Metric": metric.replace("_", " ").title(),
                "Score": round(value, 1),
                "Evidence": _metric_evidence(metric, value),
            }
        )
    return rows


def _metric_evidence(metric: str, value: float) -> str:
    if value >= 75:
        quality = "Strong"
    elif value >= 55:
        quality = "Acceptable"
    else:
        quality = "Needs attention"
    labels = {
        "chunk_quality": "Token sizes are in a useful retrieval range.",
        "hierarchy_preservation": "Section and heading context is retained.",
        "table_preservation": "Table-like blocks stay intact.",
        "semantic_continuity": "Chunks end on natural text boundaries.",
        "retrieval_suitability": "Chunk count and average size fit retrieval.",
        "layout_preservation": "Document layout signals are respected.",
        "strategy_fit": "Strategy matches the detected document profile.",
    }
    return f"{quality}: {labels.get(metric, 'Metric contributes to the final ranking.')}"


def _parser_warning(document) -> None:
    reason = document.metadata.get("dependency_limited_reason")
    if reason == "missing_pdf_dependency":
        message = (
            "PDF extraction dependency is missing in the Python process running Streamlit. "
            "Restart the app from the project venv with: ./venv/bin/python -m streamlit run adaptive_rag/app/streamlit_app.py"
        )
    elif reason == "scanned_pdf_no_text":
        message = (
            "This PDF appears to be scanned or image-only, so embedded text could not be extracted. "
            "Use an OCR-readable PDF or add OCR support to extract text from page images."
        )
    elif reason == "pdf_parse_error":
        message = "The PDF parser could not read this file. Try another PDF or inspect the Metadata tab for parser details."
    elif reason == "pdf_no_text":
        message = "No readable text was extracted from this PDF. It may be scanned, image-only, encrypted, or unsupported."
    elif reason == "missing_docx_dependency":
        message = (
            "DOCX extraction dependency is missing in the Python process running Streamlit. "
            "Restart the app from the project venv with: ./venv/bin/python -m streamlit run adaptive_rag/app/streamlit_app.py"
        )
    elif reason == "docx_parse_error":
        message = "The DOCX parser could not read this file. Try another DOCX or inspect the Metadata tab for parser details."
    elif reason == "docx_no_text":
        message = "No readable text was extracted from this DOCX. It may be empty, protected, or unsupported by the current parser."
    else:
        message = "Readable document text was not extracted, so generated document chunks are unavailable."
    st.warning(message)


def _download_panel(document, features, recommendation) -> None:
    best = recommendation.ranked_results[0] if recommendation.ranked_results else None
    if not best:
        return
    st.download_button(
        "Download recommended chunks",
        data=_json_bytes([asdict(chunk) for chunk in best.chunks]),
        file_name=f"{document.document_id}-chunks.json",
        mime="application/json",
        width="stretch",
    )


def _json_bytes(payload) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _document_summary(document, features) -> None:
    st.subheader("Detected Document Structure")
    cols = st.columns(6)
    cols[0].metric("Profile", features.document_profile)
    cols[1].metric("Blocks", features.block_count)
    cols[2].metric("Tokens", features.total_tokens)
    cols[3].metric("Headings", features.heading_count)
    cols[4].metric("Tables", features.table_count)
    cols[5].metric("Avg block tokens", f"{features.avg_block_tokens:.1f}")


def _visible_evaluations(
    document,
    features,
    evaluations: list[ChunkEvaluation],
    recommendation,
) -> list[ChunkEvaluation]:
    candidate_names = recommended_candidates(features)
    plan_names = _recommended_strategy_plan(recommendation)
    visible_names = set(candidate_names + plan_names + [recommendation.recommended_strategy, "Adaptive Chunking", "Recursive Chunking", "Fixed-size Chunking"])
    filtered = []
    for evaluation in evaluations:
        if evaluation.strategy not in visible_names:
            continue
        if evaluation.strategy in EXPERIMENTAL_STRATEGIES and not _experimental_strategy_applies(evaluation.strategy, document, features, recommendation.recommended_strategy):
            continue
        filtered.append(evaluation)
    plan_order = {strategy: index for index, strategy in enumerate(plan_names)}
    return sorted(filtered, key=lambda item: (plan_order.get(item.strategy, 99), -item.final_score))


def _experimental_strategy_applies(strategy: str, document, features, recommended_strategy: str) -> bool:
    if strategy == recommended_strategy:
        return True
    if strategy == "OCR-aware Chunking":
        return document.file_type == "pdf" and bool(document.metadata.get("dependency_limited"))
    if strategy == "DOM-aware Chunking":
        return document.file_type in {"html", "htm"}
    if strategy == "Layout-aware Chunking":
        return "resume" in features.document_profile or document.file_type == "pdf"
    if strategy == "Multi-modal Chunking":
        return features.table_count > 0
    return False


def _recommended_chunk_preview(document, evaluations: list[ChunkEvaluation], strategy_name: str) -> None:
    if document.metadata.get("parser_output_only"):
        st.subheader("Recommended Strategy Chunk Preview")
        st.write("Strategy:", strategy_name)
        st.warning("No document chunks to show because the parser did not extract readable document text.")
        return
    match = next((evaluation for evaluation in evaluations if evaluation.strategy == strategy_name), None)
    if not match:
        return
    st.subheader("Recommended Strategy Chunk Preview")
    st.write("Strategy:", match.strategy)
    st.write("Chunks generated:", len(match.chunks))
    if not match.chunks:
        st.warning("No chunks were generated for the recommended strategy.")
        return
    preview_count = min(3, len(match.chunks))
    for index, chunk in enumerate(match.chunks[:preview_count], start=1):
        _render_chunk_card(chunk, f"Chunk {index}")


def _render_chunk_card(chunk, title_prefix: str | None = None, role: str | None = None) -> None:
    title = title_prefix or chunk.chunk_id
    role = role or ("parent" if chunk.chunk_type == "parent" else "child" if chunk.chunk_type == "child" else "")
    card_class = "chunk-card"
    role_badge = ""
    if role == "parent":
        card_class += " parent-chunk"
        role_badge = '<span class="chunk-role parent-role">Parent</span>'
    elif role == "child":
        card_class += " child-chunk"
        role_badge = '<span class="chunk-role child-role">Child</span>'
    meta_parts = [
        chunk.chunk_id,
        chunk.chunk_type,
        f"{chunk.token_count} tokens",
    ]
    if chunk.heading:
        meta_parts.append(f"heading: {chunk.heading}")
    if chunk.section_path:
        meta_parts.append("section: " + " > ".join(chunk.section_path))
    if chunk.parent_chunk_id:
        meta_parts.append(f"parent: {chunk.parent_chunk_id}")
    text = html.escape(chunk.text)
    st.markdown(
        f"""
        <div class="{card_class}">
            <div class="chunk-title">{role_badge}{html.escape(title)}</div>
            <div class="chunk-meta">{html.escape(" | ".join(meta_parts))}</div>
            <div class="chunk-text">{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_parent_child_chunks(evaluation: ChunkEvaluation) -> None:
    parents = [chunk for chunk in evaluation.chunks if chunk.chunk_type == "parent"]
    children = [chunk for chunk in evaluation.chunks if chunk.chunk_type == "child"]
    children_by_parent: dict[str, list] = {}
    for child in children:
        children_by_parent.setdefault(child.parent_chunk_id or "Unassigned", []).append(child)

    st.markdown(
        f'<div class="parent-child-summary">Parent chunks provide broad section context. Child chunks are the smaller retrievable units linked under each parent. Parents: {len(parents)} | Children: {len(children)}</div>',
        unsafe_allow_html=True,
    )

    if not parents:
        for index, child in enumerate(children, start=1):
            _render_chunk_card(child, f"Child {index}", role="child")
        return

    for parent_index, parent in enumerate(parents, start=1):
        child_chunks = children_by_parent.get(parent.chunk_id, [])
        _render_chunk_card(parent, f"Parent {parent_index}: {parent.heading or parent.chunk_id}", role="parent")
        if child_chunks:
            st.caption(f"{len(child_chunks)} child chunk(s) linked to {parent.chunk_id}")
            for child_index, child in enumerate(child_chunks, start=1):
                _render_chunk_card(child, f"Child {parent_index}.{child_index}", role="child")
        else:
            st.caption(f"No child chunks linked to {parent.chunk_id}")


def _document_preview(document) -> None:
    st.subheader("Document Preview With Detected Blocks")
    for block in document.blocks:
        label = f"{block.block_id} | {block.block_type.value} | {block.token_count} tokens"
        if block.section_path:
            label += " | " + " > ".join(block.section_path)
        with st.expander(label, expanded=block.order_index < 4):
            st.write(block.text)


def _chunk_cards(document, evaluations: list[ChunkEvaluation], recommended_strategy: str | None = None) -> None:
    if document.metadata.get("parser_output_only"):
        st.warning("No document chunks are available because readable document text was not extracted.")
        return
    if not evaluations:
        st.warning("No chunk evaluations available.")
        return
    strategy_names = [evaluation.strategy for evaluation in evaluations]
    selected_index = strategy_names.index(recommended_strategy) if recommended_strategy in strategy_names else 0
    selected = st.selectbox("Strategy", strategy_names, index=selected_index)
    evaluation = next(item for item in evaluations if item.strategy == selected)
    st.markdown(
        f'<div class="strategy-note">{STRATEGY_DESCRIPTIONS.get(evaluation.strategy, "")}</div>',
        unsafe_allow_html=True,
    )
    st.write("Generated chunks:", len(evaluation.chunks))
    if not evaluation.chunks:
        st.warning("This strategy did not generate chunks for the current document.")
        return

    if evaluation.strategy == "Parent-Child Chunking":
        _render_parent_child_chunks(evaluation)
        with st.expander("All parent-child metadata", expanded=False):
            for chunk in evaluation.chunks:
                st.write(
                    {
                        "chunk_id": chunk.chunk_id,
                        "chunk_type": chunk.chunk_type,
                        "heading": chunk.heading or "None",
                        "parent": chunk.parent_chunk_id or "None",
                        "children": chunk.child_chunk_ids,
                        "source_blocks": chunk.source_block_ids[:8],
                    }
                )
        return

    for index, chunk in enumerate(evaluation.chunks):
        _render_chunk_card(chunk, f"Chunk {index + 1}")
        with st.expander(f"Metadata for {chunk.chunk_id}", expanded=False):
            st.write("Strategy:", chunk.strategy)
            st.write("Heading:", chunk.heading or "None")
            st.write("Section:", " > ".join(chunk.section_path) if chunk.section_path else "None")
            st.write("Parent:", chunk.parent_chunk_id or "None")
            st.write("Source blocks:", ", ".join(chunk.source_block_ids[:8]))


def _metadata(document, features, evaluations: list[ChunkEvaluation]) -> None:
    st.subheader("Metadata")
    st.json(
        {
            "document": {
                "document_id": document.document_id,
                "filename": document.filename,
                "file_type": document.file_type,
                "metadata": document.metadata,
            },
            "features": features.__dict__,
            "evaluations": [
                {
                    "strategy": evaluation.strategy,
                    "final_score": evaluation.final_score,
                    "metrics": evaluation.metrics,
                    "chunk_count": len(evaluation.chunks),
                }
                for evaluation in evaluations
            ],
        }
    )


if __name__ == "__main__":
    main()
