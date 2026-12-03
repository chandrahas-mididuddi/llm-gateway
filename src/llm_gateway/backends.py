"""Model backends. The gateway talks to backends through a tiny interface
so a new provider is a new class, not a rewrite.

- ``MockBackend``: deterministic canned responses per model id. It can be
  told to fail for a model, which is how fallback routing is tested.
- ``OpenAICompatibleBackend``: any OpenAI-compatible chat-completions
  endpoint over HTTP (OpenAI, Bedrock via a compatible proxy, a local
  server). Used only when GATEWAY_BACKEND is set to openai-compatible.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx


class BackendError(Exception):
    pass


@dataclass
class BackendResult:
    content: str
    output_tokens: int


class MockBackend:
    """Canned responses. The content names the model that produced it, so
    tests can tell which tier actually answered."""

    def __init__(self, failures: set[str] | None = None):
        self.failures = set(failures or {})

    def complete(self, model: str, prompt: str, max_tokens: int) -> BackendResult:
        if model in self.failures:
            raise BackendError(f"mock backend: model {model!r} is down")
        user_text = prompt.split("user:")[-1].strip() if "user:" in prompt else prompt
        content = f"[{model}] {user_text[:120]}"
        output_tokens = max(1, len(content) // 4)
        return BackendResult(content=content, output_tokens=output_tokens)


class OpenAICompatibleBackend:
    def __init__(self, base_url: str, api_key: str | None, timeout_seconds: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def complete(self, model: str, prompt: str, max_tokens: int) -> BackendResult:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        messages = [{"role": "user", "content": prompt}]
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"backend request failed: {exc}") from exc
        payload = response.json()
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError(f"unexpected backend response shape: {payload!r}") from exc
        usage = payload.get("usage", {})
        output_tokens = int(usage.get("completion_tokens") or max(1, len(content) // 4))
        return BackendResult(content=content, output_tokens=output_tokens)
