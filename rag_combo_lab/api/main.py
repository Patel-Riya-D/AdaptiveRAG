from __future__ import annotations

from fastapi import FastAPI

from rag_combo_lab.api.routes.pipeline import router as pipeline_router
from rag_combo_lab.api.routes.retrieval import router as retrieval_router


app = FastAPI(title="RAG Combo Lab API", version="0.1.0")
app.include_router(pipeline_router)
app.include_router(retrieval_router)


@app.get("/health")
async def health():
    return {"status": "ok"}

