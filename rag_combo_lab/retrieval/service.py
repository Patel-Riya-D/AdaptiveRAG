from __future__ import annotations

from rag_combo_lab.embeddings import embed_query
from rag_combo_lab.schemas import RetrievalHit
from rag_combo_lab.vector_store import FaissVectorStore


def retrieve(store: FaissVectorStore, query: str, top_k: int = 4) -> list[RetrievalHit]:
    return store.search(embed_query(query), top_k=top_k)

