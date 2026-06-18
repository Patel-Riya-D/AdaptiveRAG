from __future__ import annotations

from rag_combo_lab.schemas import PipelineResult
from rag_combo_lab.vector_store import FaissVectorStore


class AppState:
    latest_result: PipelineResult | None = None
    vector_store: FaissVectorStore | None = None
    run_history: list[dict] = []


state = AppState()

