"""Build the grounded prompt and call the LLM (Google Gemini)."""

from __future__ import annotations

import os
from typing import Protocol

from .vector_store import SearchResult

DEFAULT_LLM = "gemini-2.5-flash"

NOT_FOUND_MESSAGE = "I couldn't find this in the provided documents."

SYSTEM_INSTRUCTIONS = f"""You answer questions using ONLY the numbered context passages below.
Rules:
- If the passages do not contain the answer, reply exactly: "{NOT_FOUND_MESSAGE}"
- Do not use outside knowledge.
- After each claim, cite the passage(s) it came from like [1] or [2][3].
- Keep the answer concise and clear."""


class LLM(Protocol):
    def generate(self, prompt: str) -> str: ...


def build_prompt(question: str, results: list[SearchResult]) -> str:
    context = "\n\n".join(
        f"[{i}] (source: {r.chunk.source}, page {r.chunk.page})\n{r.chunk.text}"
        for i, r in enumerate(results, start=1)
    )
    return f"{SYSTEM_INSTRUCTIONS}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


class GeminiLLM:
    def __init__(self, model_name: str | None = None, api_key: str | None = None, temperature: float = 0.1):
        from google import genai
        from google.genai import types

        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.model_name = model_name or os.getenv("GEMINI_MODEL", DEFAULT_LLM)
        self._client = genai.Client(api_key=api_key)
        self._config = types.GenerateContentConfig(temperature=temperature)

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self.model_name, contents=prompt, config=self._config
        )
        return (response.text or "").strip()
