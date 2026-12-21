"""Embedding and answer generation.

`OpenAIProvider` is used when OPENAI_API_KEY is set. `OfflineProvider` needs no key:
it uses hashed bag-of-words vectors and returns the best matching passages, which is
enough to try the app and to run the test suite without network access.
"""

import hashlib
import re
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from .config import Settings

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages provided. "
    "Cite passages inline like [1] or [2]. If the answer is not in the context, "
    "say you could not find it in the documents. Be concise."
)


class Provider(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...

    def answer(self, question: str, contexts: list[str]) -> str: ...


def build_prompt(question: str, contexts: list[str]) -> str:
    numbered = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
    return f"Context:\n{numbered}\n\nQuestion: {question}"


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized: np.ndarray = vectors / np.where(norms == 0, 1, norms)
    return normalized


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, chat_model: str, embedding_model: str, client: Any = None):
        """`client` defaults to the OpenAI SDK; tests pass a fake with the same shape."""
        from openai import OpenAI

        self.client: Any = client or OpenAI(api_key=api_key)
        self.chat_model = chat_model
        self.embedding_model = embedding_model

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 96):  # stay well under request limits
            resp = self.client.embeddings.create(model=self.embedding_model, input=texts[i : i + 96])
            vectors.extend(d.embedding for d in resp.data)
        return _normalize(np.array(vectors, dtype=np.float32))

    def answer(self, question: str, contexts: list[str]) -> str:
        resp = self.client.chat.completions.create(
            model=self.chat_model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, contexts)},
            ],
        )
        return (resp.choices[0].message.content or "").strip()


_TOKEN = re.compile(r"[a-zA-Z0-9]{2,}")


class OfflineProvider:
    name = "offline"
    dims = 512

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dims), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in _TOKEN.findall(text.lower()):
                h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "little")
                out[row, h % self.dims] += 1.0
        return _normalize(out)

    def answer(self, question: str, contexts: list[str]) -> str:
        if not contexts:
            return "I could not find this in the documents."
        best = contexts[0]
        snippet = best if len(best) <= 400 else best[:400].rsplit(" ", 1)[0] + "..."
        return f"(Offline demo mode: set OPENAI_API_KEY for generated answers.) Most relevant passage [1]: {snippet}"


def make_provider(settings: "Settings") -> Provider:
    if settings.openai_api_key:
        return OpenAIProvider(settings.openai_api_key, settings.chat_model, settings.embedding_model)
    return OfflineProvider()
