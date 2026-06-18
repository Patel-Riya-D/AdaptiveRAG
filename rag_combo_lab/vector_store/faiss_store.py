from __future__ import annotations

import math
from dataclasses import dataclass, field

from rag_combo_lab.schemas import ChunkRecord, RetrievalHit
from rag_combo_lab.text_utils import cosine


@dataclass
class FaissVectorStore:
    chunks: list[ChunkRecord] = field(default_factory=list)
    index: object | None = None
    dimension: int = 0
    faiss_available: bool = False

    def build(self, chunks: list[ChunkRecord]) -> "FaissVectorStore":
        self.chunks = [chunk for chunk in chunks if chunk.embedding]
        self.dimension = len(self.chunks[0].embedding) if self.chunks else 0
        if not self.chunks:
            return self
        try:
            import faiss
            import numpy as np

            matrix = np.array([chunk.embedding for chunk in self.chunks], dtype="float32")
            faiss.normalize_L2(matrix)
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(matrix)
            self.faiss_available = True
        except Exception:
            self.index = None
            self.faiss_available = False
        return self

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[RetrievalHit]:
        if not self.chunks or not query_embedding:
            return []
        top_k = max(1, min(top_k, len(self.chunks)))
        if self.index is not None:
            try:
                import numpy as np

                query = np.array([query_embedding], dtype="float32")
                norm = math.sqrt(float((query * query).sum()))
                if norm:
                    query = query / norm
                scores, indices = self.index.search(query, top_k)
                return [RetrievalHit(self.chunks[int(idx)], float(score)) for score, idx in zip(scores[0], indices[0]) if idx >= 0]
            except Exception:
                pass
        ranked = sorted(
            (RetrievalHit(chunk, cosine(query_embedding, chunk.embedding)) for chunk in self.chunks),
            key=lambda hit: hit.score,
            reverse=True,
        )
        return ranked[:top_k]

