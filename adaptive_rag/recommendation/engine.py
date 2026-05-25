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
    score_ranked = sorted(evaluations, key=lambda item: item.final_score, reverse=True)
    available = {evaluation.strategy for evaluation in evaluations}
    strategy_reasons = _strategy_plan_for_profile(features)
    recommended_strategies = [strategy for strategy in strategy_reasons if strategy in available]
    if not recommended_strategies and score_ranked:
        recommended_strategies = [score_ranked[0].strategy]
        strategy_reasons = {
            score_ranked[0].strategy: "This strategy had the strongest score for the detected document signals."
        }

    preferred_strategy = recommended_strategies[0] if recommended_strategies else _preferred_strategy_for_profile(features)
    preferred_applied = False
    ranked = score_ranked
    if preferred_strategy:
        preferred = next((item for item in score_ranked if item.strategy == preferred_strategy), None)
        if preferred:
            ranked = [preferred] + [item for item in score_ranked if item.strategy != preferred_strategy]
            preferred_applied = ranked[1:] and preferred.final_score < max(item.final_score for item in ranked[1:])
    best = ranked[0] if ranked else None
    if not best:
        return RecommendationReport(document_id, features.document_profile, "No recommendation", 0, [], ["No evaluations were available."])

    runner_up = ranked[1].final_score if len(ranked) > 1 else 0
    confidence = min(99.0, max(45.0, 60.0 + best.final_score - runner_up))
    explanation = [
        f"Detected profile: {features.document_profile}.",
    ]
    if len(recommended_strategies) > 1:
        explanation.append("Recommended strategy plan: " + ", ".join(recommended_strategies) + ".")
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
    return RecommendationReport(
        document_id,
        features.document_profile,
        best.strategy,
        round(confidence, 1),
        ranked,
        explanation,
        recommended_strategies,
        {strategy: reason for strategy, reason in strategy_reasons.items() if strategy in recommended_strategies},
    )


def _strategy_plan_for_profile(features: StructureFeatures) -> dict[str, str]:
    profile = features.document_profile
    plan: dict[str, str] = {}

    def add(strategy: str, reason: str) -> None:
        plan.setdefault(strategy, reason)

    if profile == "pdf":
        add("OCR-aware Chunking", "PDF text extraction is limited or scanned, so OCR-oriented chunking is the primary fit.")
        return plan

    if "source code" in profile:
        add("Function-aware Chunking", "The upload is source code, so functions/classes should stay intact.")
        return plan

    if "html" in profile:
        add("DOM-aware Chunking", "HTML documents are structured around document nodes and page sections.")
        add("Header-aware Chunking", "Detected headings should guide chunk boundaries inside the page.")
        if features.table_count:
            add("Table-aware Chunking", "Detected table-like blocks should stay intact.")
            add("Multi-modal Chunking", "Mixed HTML/table content benefits from preserving non-paragraph structure.")
        return plan

    if "legal" in profile:
        add("Clause-aware Chunking", "Numbered clauses are important retrieval units in legal or policy documents.")
        if features.heading_count:
            add("Section-aware Chunking", "Headings provide broader legal or policy sections around those clauses.")
            add("Header-aware Chunking", "Detected headings can still provide top-level document context.")
        return plan

    if "research" in profile or "structured" in profile:
        add("Section-aware Chunking", "Structured documents should follow section boundaries.")
        if features.heading_count:
            add("Header-aware Chunking", "Heading blocks provide explicit chunk boundary signals.")
        if features.heading_count >= 2:
            add("Parent-Child Chunking", "Multiple sections can use parent chunks for context and child chunks for retrieval.")
        if features.table_count:
            add("Table-aware Chunking", "Detected table-like blocks should stay intact.")
            add("Multi-modal Chunking", "Mixed section/table content benefits from preserving non-paragraph structure.")
        return plan

    if "tabular" in profile:
        add("Table-aware Chunking", "The document is table-heavy, so table blocks should stay intact.")
        add("Multi-modal Chunking", "Tabular or mixed-format content needs structure preservation beyond plain text.")
        return plan

    if "resume" in profile:
        add("Layout-aware Chunking", "Resume-style documents depend on block order and layout-like sections.")
        if features.heading_count:
            add("Header-aware Chunking", "Resume headings should guide chunk boundaries.")
        return plan

    if features.table_count:
        add("Table-aware Chunking", "Detected table-like blocks should stay intact.")
        add("Multi-modal Chunking", "Mixed text and table content benefits from non-paragraph preservation.")
        return plan

    if features.heading_count:
        add("Header-aware Chunking", "Detected headings should guide chunk boundaries.")
        add("Section-aware Chunking", "Heading paths can be grouped into section-level chunks.")
        return plan

    add("Recursive Chunking", "Plain text is best split on natural sentence and paragraph boundaries.")
    return plan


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
