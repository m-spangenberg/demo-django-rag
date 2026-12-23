from __future__ import annotations

import time
from functools import lru_cache

import requests
from django.conf import settings

_RUNTIME_CACHE_TTL_SECONDS = 15
_runtime_cache: dict[str, object] = {}
_runtime_cache_at = 0.0


class ChatClient:
    def __init__(self, model: str, base_url: str):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def answer(self, *, question: str, context: str) -> str:
        prompt = (
            "You are a retrieval-augmented assistant. Answer using only the provided context. "
            "If the answer is not in the context, say that directly.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        try:
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": self.model,
                    "stream": False,
                    "temperature": 0,
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=300,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"LLM chat request failed: {exc}") from exc
        return response.json()["choices"][0]["message"]["content"]


@lru_cache(maxsize=1)
def get_chat_client() -> ChatClient:
    return ChatClient(
        model=settings.LLM_CHAT_MODEL,
        base_url=settings.LLM_BASE_URL,
    )


def get_runtime_status() -> dict[str, object]:
    global _runtime_cache, _runtime_cache_at
    if _runtime_cache and time.monotonic() - _runtime_cache_at < _RUNTIME_CACHE_TTL_SECONDS:
        return _runtime_cache

    reachable = False
    try:
        response = requests.get(f"{settings.LLM_BASE_URL}/health", timeout=2)
        response.raise_for_status()
        reachable = True
    except requests.RequestException:
        pass

    _runtime_cache = {
        "chat_model": settings.LLM_CHAT_MODEL,
        "embedding_model": settings.LLM_EMBED_MODEL,
        "llm_reachable": reachable,
    }
    _runtime_cache_at = time.monotonic()
    return _runtime_cache
