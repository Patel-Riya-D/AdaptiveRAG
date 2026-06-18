from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None


@dataclass(frozen=True)
class AzureSettings:
    emb_key: str = ""
    llm_key: str = ""
    llm_endpoint: str = ""
    emb_endpoint: str = ""
    llm_api_version: str = ""
    emb_api_version: str = ""
    emb_deployment: str = "text-embedding-3-large"
    llm_deployment: str = "gpt-4.1-mini"

    @property
    def embeddings_ready(self) -> bool:
        return all([self.emb_key, self.emb_endpoint, self.emb_api_version, self.emb_deployment])

    @property
    def llm_ready(self) -> bool:
        return all([self.llm_key, self.llm_endpoint, self.llm_api_version, self.llm_deployment])


@lru_cache(maxsize=1)
def get_settings() -> AzureSettings:
    if load_dotenv:
        load_dotenv()
    return AzureSettings(
        emb_key=os.getenv("AZURE_OPENAI_EMB_KEY", ""),
        llm_key=os.getenv("AZURE_OPENAI_LLM_KEY", ""),
        llm_endpoint=os.getenv("AZURE_LLM_ENDPOINT", ""),
        emb_endpoint=os.getenv("AZURE_EMB_ENDPOINT", ""),
        llm_api_version=os.getenv("AZURE_LLM_API_VERSION", ""),
        emb_api_version=os.getenv("AZURE_EMB_API_VERSION", ""),
        emb_deployment=os.getenv("AZURE_EMB_DEPLOYMENT", "text-embedding-3-large"),
        llm_deployment=os.getenv("AZURE_LLM_DEPLOYMENT_41_MINI", "gpt-4.1-mini"),
    )
