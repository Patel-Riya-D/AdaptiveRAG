from __future__ import annotations

from rag_combo_lab.config import get_settings
from rag_combo_lab.schemas import RetrievalHit


def generate_answer(query: str, hits: list[RetrievalHit]) -> str:
    context = "\n\n".join(
        f"[Chunk {index + 1} | score={hit.score:.3f} | section={hit.chunk.metadata.get('source_section', 'Unknown')}]\n{hit.chunk.text}"
        for index, hit in enumerate(hits)
    )
    settings = get_settings()
    if settings.llm_ready:
        try:
            from openai import AzureOpenAI

            client = AzureOpenAI(api_key=settings.llm_key, azure_endpoint=settings.llm_endpoint, api_version=settings.llm_api_version)
            response = client.chat.completions.create(
                model=settings.llm_deployment,
                messages=[
                    {"role": "system", "content": "Answer using only the retrieved RAG chunks. Say when the chunks do not contain enough evidence."},
                    {"role": "user", "content": f"Question:\n{query}\n\nRetrieved chunks:\n{context}"},
                ],
                temperature=0.2,
            )
            return response.choices[0].message.content or ""
        except Exception:
            pass
    if not hits:
        return "No relevant chunks were retrieved."
    return (
        "Azure GPT-4.1-mini is not configured or unavailable, so here is an evidence-only draft from the retrieved chunks:\n\n"
        + "\n\n".join(f"- {hit.chunk.summary or hit.chunk.text[:240]}" for hit in hits)
    )

