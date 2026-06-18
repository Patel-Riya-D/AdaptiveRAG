from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_combo_lab.config import get_settings
from rag_combo_lab.chunking import chunk_documents
from rag_combo_lab.conversion import convert_document
from rag_combo_lab.embeddings import embed_chunks
from rag_combo_lab.extraction import extract_documents
from rag_combo_lab.generation import generate_answer
from rag_combo_lab.retrieval import retrieve
from rag_combo_lab.schemas import CHUNKING_METHODS, EXTRACTION_METHODS, ChunkRecord, PipelineResult
from rag_combo_lab.vector_store import FaissVectorStore


st.set_page_config(page_title="RAG Combo Lab", layout="wide")


def main() -> None:
    _init_state()
    st.title("RAG Combo Lab")
    st.caption("Compare extraction and chunking combinations for retrieval quality experiments.")

    pipeline_tab, assistant_tab = st.tabs(["🔬 Pipeline Builder", "💬 Retrieval Assistant"])
    with pipeline_tab:
        _pipeline_builder()
    with assistant_tab:
        _retrieval_assistant()


def _init_state() -> None:
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("store", None)
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("selected_chunk", 0)
    st.session_state.setdefault("selected_extracted_doc", 0)


def _pipeline_builder() -> None:
    st.subheader("1. Upload")
    uploaded = st.file_uploader("Upload document", type=["pdf", "docx", "md", "markdown", "txt"])

    if uploaded is None:
        st.info("Upload a PDF, DOCX, Markdown, or TXT file.")
        return

    raw = uploaded.getvalue()
    conversion = _convert_cached(uploaded.name, raw)
    if conversion.errors:
        with st.expander("Pipeline warnings", expanded=True):
            for error in conversion.errors:
                st.warning(error)

    st.subheader("2. MarkItDown Output")
    st.caption("This is the converted markdown. Headings such as #, ##, and ### should be visible here before extraction.")
    st.text_area("Converted markdown", value=conversion.raw_markdown, height=320)
    _heading_outline(conversion.raw_markdown)

    st.subheader("3. Select Extraction Method")
    extraction_method = st.selectbox("Extraction Method", EXTRACTION_METHODS)
    extracted_documents = extract_documents(conversion, extraction_method, raw)
    _extraction_view(extracted_documents)

    st.subheader("4. Select Chunking Method")
    chunking_method = st.selectbox("Chunking Method", CHUNKING_METHODS)
    with st.expander("Chunking controls", expanded=False):
        controls = st.columns(2)
        chunk_size = controls[0].slider("Chunk size", min_value=300, max_value=3000, value=1200, step=100)
        overlap = controls[1].slider("Chunk overlap", min_value=0, max_value=600, value=150, step=50)
    chunks = chunk_documents(extracted_documents, chunking_method, chunk_size=chunk_size, overlap=overlap)
    result = PipelineResult(conversion, extracted_documents, chunks, "ready" if chunks else "empty", conversion.errors)
    st.session_state.result = result
    st.session_state.store = None
    _chunk_visualization(chunks)
    _store_builder(chunks)


@st.cache_data(show_spinner="Converting with MarkItDown...")
def _convert_cached(filename: str, raw: bytes):
    return convert_document(filename, raw)


def _heading_outline(markdown_text: str) -> None:
    headings = [line.strip() for line in markdown_text.splitlines() if line.lstrip().startswith("#")]
    if not headings:
        st.write("No markdown headings detected in the converted text.")
        return
    with st.expander("Detected markdown headings", expanded=True):
        for heading in headings[:80]:
            st.code(heading, language="markdown")


def _extraction_view(documents) -> None:
    st.write(f"Extracted documents: {len(documents)}")
    if not documents:
        st.warning("No extracted documents were produced.")
        return

    left, right = st.columns([1, 2])
    labels = [f"{idx + 1}. {doc.metadata.get('section', 'Unknown')} ({len(doc.page_content)} chars)" for idx, doc in enumerate(documents)]
    with left:
        selected_label = st.radio(
            "Extracted text",
            labels,
            index=min(st.session_state.selected_extracted_doc, len(labels) - 1),
        )
        st.session_state.selected_extracted_doc = labels.index(selected_label)
    with right:
        doc = documents[st.session_state.selected_extracted_doc]
        st.write("Section:", doc.metadata.get("section", "Unknown"))
        st.write("Character count:", len(doc.page_content))
        st.text_area("Extracted document text", doc.page_content, height=300)
        with st.expander("Extraction metadata", expanded=False):
            st.json(doc.metadata)


def _chunk_visualization(chunks: list[ChunkRecord]) -> None:
    st.write(f"Generated chunks: {len(chunks)}")
    if not chunks:
        st.warning("No chunks were generated.")
        return
    left, right = st.columns([1, 2])
    labels = [f"{idx + 1}. {chunk.metadata.get('source_section', 'Unknown')} ({len(chunk.text)} chars)" for idx, chunk in enumerate(chunks)]
    with left:
        selected_label = st.radio("Chunks", labels, index=min(st.session_state.selected_chunk, len(labels) - 1))
        selected_index = labels.index(selected_label)
        st.session_state.selected_chunk = selected_index
    with right:
        chunk = chunks[st.session_state.selected_chunk]
        st.write("Chunk index:", chunk.metadata.get("chunk_index"))
        st.write("Chunk id:", chunk.chunk_id)
        st.write("Chunk size:", len(chunk.text))
        st.write("Source section:", chunk.metadata.get("source_section", "Unknown"))
        st.write("Extraction method:", chunk.metadata.get("extraction_method", "Unknown"))
        st.write("Chunking method:", chunk.metadata.get("chunking_method", "Unknown"))
        st.text_area("Content", chunk.text, height=260)
        with st.expander("Metadata", expanded=False):
            st.json(chunk.metadata)
        with st.expander("Original parent section", expanded=False):
            st.text_area("Parent section text", chunk.parent_text, height=220)


def _store_builder(chunks: list[ChunkRecord]) -> None:
    if not chunks:
        return
    with st.expander("Optional: build vector store for Retrieval Assistant", expanded=False):
        if st.button("Build vector store"):
            with st.spinner("Embedding chunks and building FAISS index..."):
                embedded_chunks = embed_chunks(chunks)
                st.session_state.result.chunks = embedded_chunks
                st.session_state.store = FaissVectorStore().build(embedded_chunks)
            st.success("Vector store built. Open Retrieval Assistant to ask questions.")


def _retrieval_assistant() -> None:
    store = st.session_state.store
    if store is None:
        st.info("Build a vector store in Pipeline Builder before asking questions.")
        return
    settings = get_settings()
    st.write("Vector store ready:", "FAISS" if store.faiss_available else "local cosine fallback")
    if not settings.llm_ready:
        st.warning("Azure GPT-4.1-mini is not fully configured in .env, so answers will use an evidence-only fallback.")
    top_k = st.slider("Top-K retrieval", min_value=1, max_value=10, value=4)
    query = st.chat_input("Ask a question about the indexed document")
    if query:
        hits = retrieve(store, query, top_k)
        answer = generate_answer(query, hits)
        st.session_state.chat_history.append({"role": "user", "content": query})
        st.session_state.chat_history.append({"role": "assistant", "content": answer, "hits": hits})

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant":
                with st.expander("Retrieved chunks", expanded=False):
                    for index, hit in enumerate(message.get("hits", []), start=1):
                        st.write(f"Chunk {index} score: {hit.score:.4f}")
                        st.write("Source section:", hit.chunk.metadata.get("source_section", "Unknown"))
                        st.write("Summary:", hit.chunk.summary)
                        st.write("Keywords:", ", ".join(hit.chunk.keywords) if hit.chunk.keywords else "None")
                        st.text_area(f"Retrieved chunk {index}", hit.chunk.text, height=160)


if __name__ == "__main__":
    main()
