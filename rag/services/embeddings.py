from __future__ import annotations

from functools import lru_cache

import requests
from django.conf import settings


class EmbeddingClient:
    def __init__(self, model: str, base_url: str):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = requests.post(
                f"{self.base_url}/v1/embeddings",
                json={"model": self.model, "input": texts, "encoding_format": "float"},
                timeout=180,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"LLM embedding request failed: {exc}") from exc
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_embedding_client() -> EmbeddingClient:
    return EmbeddingClient(
        model=settings.LLM_EMBED_MODEL,
        base_url=settings.LLM_BASE_URL,
    )
