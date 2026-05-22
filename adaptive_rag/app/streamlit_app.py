from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_rag.chunking.strategies import AVAILABLE_STRATEGIES
from adaptive_rag.core.models import ChunkEvaluation, ChunkingOptions
from adaptive_rag.pipeline import run_pipeline


st.set_page_config(page_title="Adaptive Chunking RAG", layout="wide")


def main() -> None:
    st.title("Adaptive Chunking Visualization Platform")
    st.caption("Upload a document and let the system automatically identify the best chunking strategy.")

    uploaded = st.file_uploader(
        "Upload document",
        type=["txt", "md", "markdown", "html", "htm", "pdf", "docx", "py", "js", "ts", "java", "go", "rs", "cpp", "c", "cs"],
        accept_multiple_files=False,
    )

    with st.sidebar:
        st.header("Chunking Controls")
        max_tokens = st.slider("Max tokens per chunk", min_value=80, max_value=800, value=220, step=20)
        overlap_tokens = st.slider("Overlap tokens", min_value=0, max_value=160, value=35, step=5)
        st.divider()
        st.write("Strategy selection is automatic.")
        st.write(f"The system evaluates {len(AVAILABLE_STRATEGIES)} chunking strategies after upload.")

    if uploaded is None:
        _empty_state()
        return

    raw = uploaded.getvalue()
    options = ChunkingOptions(max_tokens=max_tokens, overlap_tokens=overlap_tokens)
    result = run_pipeline(uploaded.name, raw, list(AVAILABLE_STRATEGIES.keys()), options)

    document = result["document"]
    features = result["features"]
    evaluations: list[ChunkEvaluation] = result["evaluations"]
    recommendation = result["recommendation"]

    if document.metadata.get("dependency_limited"):
        _parser_warning(document)

    _recommendation_panel(recommendation)
    _recommended_chunk_preview(document, evaluations, recommendation.recommended_strategy)
    _document_summary(document, features)

    tabs = st.tabs(["Document Preview", "Chunk Cards", "Compare Strategies", "Hierarchy", "Metadata"])
    with tabs[0]:
        _document_preview(document)
    with tabs[1]:
        _chunk_cards(document, evaluations, recommendation.recommended_strategy)
    with tabs[2]:
        _compare(evaluations)
    with tabs[3]:
        _hierarchy(evaluations)
    with tabs[4]:
        _metadata(document, features, evaluations)


def _empty_state() -> None:
    st.info("Upload a document to start the adaptive chunking workflow.")
    st.subheader("Phase 1 supports")
    st.write("TXT, Markdown, HTML, and source code files work directly. PDF and DOCX are wired as parser placeholders until dependencies are installed.")
    st.subheader("What you will see")
    st.write("Document structure, automatic strategy evaluation, generated chunks, score breakdown, and a recommendation panel.")


def _recommendation_panel(recommendation) -> None:
    st.subheader("Best Chunking Strategy Recommendation")
    left, right = st.columns([2, 1])
    with left:
        st.success(recommendation.recommended_strategy)
        for line in recommendation.explanation:
            st.write(line)
    with right:
        st.metric("Confidence", f"{recommendation.confidence:.1f}%")
        if recommendation.ranked_results:
            st.metric("Best Score", f"{recommendation.ranked_results[0].final_score:.1f}/100")
    if recommendation.ranked_results:
        with st.expander("All evaluated strategies", expanded=False):
            st.dataframe(
                [
                    {
                        "Strategy": evaluation.strategy,
                        "Score": round(evaluation.final_score, 1),
                        "Chunks": len(evaluation.chunks),
                    }
                    for evaluation in recommendation.ranked_results
                ],
                use_container_width=True,
                hide_index=True,
            )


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


def _document_summary(document, features) -> None:
    st.subheader("Detected Document Structure")
    cols = st.columns(6)
    cols[0].metric("Profile", features.document_profile)
    cols[1].metric("Blocks", features.block_count)
    cols[2].metric("Tokens", features.total_tokens)
    cols[3].metric("Headings", features.heading_count)
    cols[4].metric("Tables", features.table_count)
    cols[5].metric("Avg block tokens", f"{features.avg_block_tokens:.1f}")

    st.write("Evaluated strategy count:", len(AVAILABLE_STRATEGIES))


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
        st.text_area(
            f"Chunk {index}: {chunk.chunk_id} | {chunk.token_count} tokens",
            value=chunk.text,
            height=180,
            disabled=True,
            key=f"recommended-preview-{chunk.chunk_id}",
        )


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
    st.write("Generated chunks:", len(evaluation.chunks))
    if not evaluation.chunks:
        st.warning("This strategy did not generate chunks for the current document.")
        return

    metric_cols = st.columns(6)
    for col, (name, value) in zip(metric_cols, evaluation.metrics.items()):
        col.metric(name.replace("_", " ").title(), f"{value:.1f}")

    for index, chunk in enumerate(evaluation.chunks):
        title = f"{chunk.chunk_id} | {chunk.chunk_type} | {chunk.token_count} tokens"
        st.text_area(
            title,
            value=chunk.text,
            height=180,
            disabled=True,
            key=f"chunk-card-{evaluation.strategy}-{chunk.chunk_id}",
        )
        with st.expander(f"Metadata for {chunk.chunk_id}", expanded=False):
            st.write("Strategy:", chunk.strategy)
            st.write("Heading:", chunk.heading or "None")
            st.write("Section:", " > ".join(chunk.section_path) if chunk.section_path else "None")
            st.write("Parent:", chunk.parent_chunk_id or "None")
            st.write("Source blocks:", ", ".join(chunk.source_block_ids[:8]))


def _compare(evaluations: list[ChunkEvaluation]) -> None:
    st.subheader("Side-by-Side Strategy Comparison")
    if not evaluations:
        return

    cols = st.columns(min(len(evaluations), 3))
    for col, evaluation in zip(cols, evaluations[:3]):
        with col:
            st.metric(evaluation.strategy, f"{evaluation.final_score:.1f}/100")
            st.write("Chunks:", len(evaluation.chunks))
            if evaluation.strengths:
                st.write("Strengths:", ", ".join(evaluation.strengths[:3]))
            if evaluation.weaknesses:
                st.write("Weaknesses:", ", ".join(evaluation.weaknesses[:3]))
            for chunk in evaluation.chunks[:5]:
                st.text_area(
                    f"{chunk.chunk_id}",
                    value=chunk.text[:800],
                    height=140,
                    disabled=True,
                    key=f"compare-{evaluation.strategy}-{chunk.chunk_id}",
                )

    if len(evaluations) > 3:
        st.info("Showing the first three selected strategies side-by-side. Use Chunk Cards to inspect all strategies.")


def _hierarchy(evaluations: list[ChunkEvaluation]) -> None:
    st.subheader("Parent-Child And Section Hierarchy")
    if not evaluations:
        return
    selected = st.selectbox("Hierarchy strategy", [evaluation.strategy for evaluation in evaluations], key="hierarchy_strategy")
    evaluation = next(item for item in evaluations if item.strategy == selected)

    parents = [chunk for chunk in evaluation.chunks if chunk.child_chunk_ids]
    if parents:
        for parent in parents:
            with st.expander(f"{parent.chunk_id} | {parent.heading or 'Parent chunk'}", expanded=True):
                st.write(parent.text[:1000])
                st.write("Children:", ", ".join(parent.child_chunk_ids))
        return

    sections: dict[str, list[str]] = {}
    for chunk in evaluation.chunks:
        key = " > ".join(chunk.section_path) if chunk.section_path else "Document"
        sections.setdefault(key, []).append(chunk.chunk_id)
    for section, chunk_ids in sections.items():
        st.write(section)
        st.write(", ".join(chunk_ids))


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
