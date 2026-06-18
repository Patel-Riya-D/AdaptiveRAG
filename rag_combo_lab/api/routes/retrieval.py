from __future__ import annotations

from pydantic import BaseModel
from fastapi import APIRouter, HTTPException

from rag_combo_lab.api.state import state
from rag_combo_lab.generation import generate_answer
from rag_combo_lab.retrieval import retrieve

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


class QueryRequest(BaseModel):
    query: str
    top_k: int = 4


@router.post("/ask")
async def ask_route(request: QueryRequest):
    if state.vector_store is None:
        raise HTTPException(status_code=400, detail="Vector store has not been built yet.")
    try:
        hits = retrieve(state.vector_store, request.query, request.top_k)
        answer = generate_answer(request.query, hits)
        return {
            "answer": answer,
            "hits": [
                {
                    "score": hit.score,
                    "text": hit.chunk.text,
                    "metadata": hit.chunk.metadata,
                    "summary": hit.chunk.summary,
                    "keywords": hit.chunk.keywords,
                }
                for hit in hits
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval failed gracefully: {exc}") from exc

