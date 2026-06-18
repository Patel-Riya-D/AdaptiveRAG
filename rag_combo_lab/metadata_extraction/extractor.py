from __future__ import annotations

import json

from rag_combo_lab.config import get_settings
from rag_combo_lab.schemas import ChunkRecord
from rag_combo_lab.text_utils import clean_text, entity_candidates, keyword_candidates


def enrich_chunks(chunks: list[ChunkRecord], max_llm_chunks: int | None = None) -> list[ChunkRecord]:
    settings = get_settings()
    for index, chunk in enumerate(chunks):
        if settings.llm_ready and (max_llm_chunks is None or index < max_llm_chunks):
            metadata = _metadata_with_azure(chunk.text)
        else:
            metadata = _metadata_heuristic(chunk.text)
        chunk.summary = metadata["summary"]
        chunk.keywords = metadata["keywords"]
        chunk.entities = metadata["entities"]
        chunk.metadata.update({"summary": chunk.summary, "keywords": chunk.keywords, "entities": chunk.entities})
    return chunks


def _metadata_with_azure(text: str) -> dict:
    try:
        from openai import AzureOpenAI

        settings = get_settings()
        client = AzureOpenAI(api_key=settings.llm_key, azure_endpoint=settings.llm_endpoint, api_version=settings.llm_api_version)
        prompt = (
            "Extract JSON metadata for this retrieval chunk. Return only JSON with keys "
            "summary (string), keywords (array of strings), entities (array of strings).\n\n"
            f"Chunk:\n{text[:6000]}"
        )
        response = client.chat.completions.create(
            model=settings.llm_deployment,
            messages=[
                {"role": "system", "content": "You extract compact factual metadata for RAG chunks."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
        return {
            "summary": str(data.get("summary") or "").strip() or _summary(text),
            "keywords": _as_list(data.get("keywords"))[:10] or keyword_candidates(text),
            "entities": _as_list(data.get("entities"))[:10] or entity_candidates(text),
        }
    except Exception:
        return _metadata_heuristic(text)


def _metadata_heuristic(text: str) -> dict:
    return {"summary": _summary(text), "keywords": keyword_candidates(text), "entities": entity_candidates(text)}


def _summary(text: str) -> str:
    cleaned = clean_text(text)
    first_sentence = cleaned.split(". ")[0].strip()
    if len(first_sentence) > 260:
        return first_sentence[:257].rstrip() + "..."
    return first_sentence or cleaned[:260]


def _as_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return []

