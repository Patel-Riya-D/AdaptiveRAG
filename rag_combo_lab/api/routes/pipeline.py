from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from rag_combo_lab.api.state import state
from rag_combo_lab.pipeline import run_pipeline

router = APIRouter(prefix="/pipeline", tags=["pipeline"])


@router.post("/run")
async def run_pipeline_route(
    file: UploadFile = File(...),
    extraction_method: str = Form(...),
    chunking_method: str = Form(...),
    chunk_size: int = Form(1200),
    overlap: int = Form(150),
):
    try:
        raw = await file.read()
        result, store = run_pipeline(file.filename or "uploaded", raw, extraction_method, chunking_method, chunk_size, overlap)
        state.latest_result = result
        state.vector_store = store
        avg_size = round(sum(len(chunk.text) for chunk in result.chunks) / len(result.chunks), 1) if result.chunks else 0
        state.run_history.append(
            {
                "extraction_method": extraction_method,
                "chunking_method": chunking_method,
                "number_of_chunks": len(result.chunks),
                "average_chunk_size": avg_size,
                "status": result.status,
            }
        )
        return {
            "status": result.status,
            "errors": result.errors,
            "raw_markdown": result.conversion.raw_markdown,
            "extracted_count": len(result.extracted_documents),
            "chunk_count": len(result.chunks),
            "faiss_available": bool(store and store.faiss_available),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline failed gracefully: {exc}") from exc


@router.get("/history")
async def history_route():
    return {"runs": state.run_history}

