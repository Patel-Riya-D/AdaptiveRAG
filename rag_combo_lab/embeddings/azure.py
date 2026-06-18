from __future__ import annotations

import hashlib
import math
import re

from rag_combo_lab.config import get_settings
from rag_combo_lab.schemas import ChunkRecord


def embed_chunks(chunks: list[ChunkRecord]) -> list[ChunkRecord]:
    texts = [chunk.text for chunk in chunks]
    vectors = embed_texts(texts)
    for chunk, vector in zip(chunks, vectors):
        chunk.embedding = vector
    return chunks


def embed_query(query: str) -> list[float]:
    return embed_texts([query])[0]


def embed_texts(texts: list[str]) -> list[list[float]]:
    settings = get_settings()
    if settings.embeddings_ready:
        try:
            from openai import AzureOpenAI

            client = AzureOpenAI(api_key=settings.emb_key, azure_endpoint=settings.emb_endpoint, api_version=settings.emb_api_version)
            response = client.embeddings.create(model=settings.emb_deployment, input=texts)
            return [item.embedding for item in response.data]
        except Exception:
            pass
    return [_local_embedding(text) for text in texts]


def _local_embedding(text: str, dims: int = 384) -> list[float]:
    vector = [0.0] * dims
    for word in re.findall(r"[A-Za-z][A-Za-z0-9'-]*", text.lower()):
        digest = hashlib.md5(word.encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % dims
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        vector[bucket] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return vector

