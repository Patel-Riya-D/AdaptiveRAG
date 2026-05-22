from __future__ import annotations

from adaptive_rag.analysis.features import analyze_structure
from adaptive_rag.chunking.strategies import AVAILABLE_STRATEGIES
from adaptive_rag.core.models import ChunkEvaluation, ChunkingOptions
from adaptive_rag.evaluation.scorer import evaluate_chunks
from adaptive_rag.parsers.basic import parse_uploaded_file
from adaptive_rag.recommendation.engine import build_recommendation, recommended_candidates


def run_pipeline(
    filename: str,
    raw: bytes,
    selected_strategies: list[str] | None = None,
    options: ChunkingOptions | None = None,
) -> dict:
    options = options or ChunkingOptions()
    document = parse_uploaded_file(filename, raw)
    features = analyze_structure(document)
    strategy_names = selected_strategies or recommended_candidates(features)
    evaluations: list[ChunkEvaluation] = []

    for name in strategy_names:
        strategy = AVAILABLE_STRATEGIES.get(name)
        if not strategy:
            continue
        chunks = strategy.chunk(document, options)
        evaluations.append(evaluate_chunks(document, features, name, chunks))

    recommendation = build_recommendation(document.document_id, features, evaluations)
    return {
        "document": document,
        "features": features,
        "evaluations": evaluations,
        "recommendation": recommendation,
    }

