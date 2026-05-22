from __future__ import annotations

from adaptive_rag.core.models import ChunkEvaluation, RecommendationReport, StructureFeatures


def recommended_candidates(features: StructureFeatures) -> list[str]:
    candidates = ["Adaptive Chunking", "Recursive Chunking", "Fixed-size Chunking"]
    profile = features.document_profile
    if profile == "pdf":
        candidates.insert(0, "OCR-aware Chunking")
    if "source code" in profile:
        candidates.insert(0, "Function-aware Chunking")
    if "html" in profile or features.heading_count:
        candidates.insert(0, "Header-aware Chunking")
    if "html" in profile:
        candidates.insert(0, "DOM-aware Chunking")
    if "research" in profile or "structured" in profile:
        candidates.insert(0, "Section-aware Chunking")
        candidates.insert(1, "Parent-Child Chunking")
    if features.table_count:
        candidates.insert(0, "Table-aware Chunking")
        candidates.insert(1, "Multi-modal Chunking")
    if "legal" in profile:
        candidates.insert(0, "Clause-aware Chunking")
    return list(dict.fromkeys(candidates))


def build_recommendation(
    document_id: str,
    features: StructureFeatures,
    evaluations: list[ChunkEvaluation],
) -> RecommendationReport:
    ranked = sorted(evaluations, key=lambda item: item.final_score, reverse=True)
    preferred_strategy = _preferred_strategy_for_profile(features)
    preferred_applied = False
    if preferred_strategy:
        preferred = next((item for item in ranked if item.strategy == preferred_strategy), None)
        if preferred:
            ranked = [preferred] + [item for item in ranked if item.strategy != preferred_strategy]
            preferred_applied = ranked[1:] and preferred.final_score < max(item.final_score for item in ranked[1:])
    best = ranked[0] if ranked else None
    if not best:
        return RecommendationReport(document_id, features.document_profile, "No recommendation", 0, [], ["No evaluations were available."])

    runner_up = ranked[1].final_score if len(ranked) > 1 else 0
    confidence = min(99.0, max(45.0, 60.0 + best.final_score - runner_up))
    explanation = [
        f"Detected profile: {features.document_profile}.",
    ]
    if preferred_applied:
        explanation.append(f"{best.strategy} is recommended because it best matches the detected document type.")
    else:
        explanation.append(f"{best.strategy} scored highest at {best.final_score}/100.")
    if best.strengths:
        explanation.append("Top strengths: " + ", ".join(best.strengths[:3]) + ".")
    if features.table_count:
        explanation.append(f"Detected {features.table_count} table-like block(s), so table preservation affects ranking.")
    if features.heading_count:
        explanation.append(f"Detected {features.heading_count} heading block(s), so hierarchy preservation affects ranking.")
    return RecommendationReport(document_id, features.document_profile, best.strategy, round(confidence, 1), ranked, explanation)


def _preferred_strategy_for_profile(features: StructureFeatures) -> str | None:
    profile = features.document_profile
    if profile == "pdf":
        return "OCR-aware Chunking"
    if "source code" in profile:
        return "Function-aware Chunking"
    if "html" in profile:
        return "DOM-aware Chunking"
    if "legal" in profile:
        return "Clause-aware Chunking"
    if "research" in profile or "structured" in profile:
        return "Section-aware Chunking"
    if "tabular" in profile:
        return "Table-aware Chunking"
    if "resume" in profile:
        return "Layout-aware Chunking"
    return None
