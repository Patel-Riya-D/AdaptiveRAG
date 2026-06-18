from __future__ import annotations

from rag_combo_lab.chunking import chunk_documents
from rag_combo_lab.conversion import convert_document
from rag_combo_lab.embeddings import embed_chunks
from rag_combo_lab.extraction import extract_documents
from rag_combo_lab.metadata_extraction import enrich_chunks
from rag_combo_lab.schemas import PipelineResult
from rag_combo_lab.vector_store import FaissVectorStore


def run_pipeline(
    filename: str,
    raw: bytes,
    extraction_method: str,
    chunking_method: str,
    chunk_size: int = 1200,
    overlap: int = 150,
    enrich_metadata: bool = True,
    build_embeddings: bool = True,
) -> tuple[PipelineResult, FaissVectorStore | None]:
    errors: list[str] = []
    try:
        conversion = convert_document(filename, raw)
        errors.extend(conversion.errors)
        extracted = extract_documents(conversion, extraction_method, raw)
        chunks = chunk_documents(extracted, chunking_method, chunk_size=chunk_size, overlap=overlap)
        if enrich_metadata:
            chunks = enrich_chunks(chunks)
        store = None
        if build_embeddings:
            chunks = embed_chunks(chunks)
            store = FaissVectorStore().build(chunks)
        status = "ready" if chunks else "empty"
        return PipelineResult(conversion, extracted, chunks, status, errors), store
    except Exception as exc:
        fallback_conversion = convert_document(filename, raw)
        return PipelineResult(fallback_conversion, [], [], "error", errors + [str(exc)]), None

