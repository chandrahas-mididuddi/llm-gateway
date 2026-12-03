"""HTTP API for the gateway.

POST /v1/chat/completions   OpenAI-shaped chat endpoint (X-API-Key header)
GET  /usage                  budget remaining for the calling key
GET  /health                 cache backend + configured models

Errors: 401 unknown key, 402 budget exceeded, 502 all models failed.
"""

from __future__ import annotations

from fastapi import FastAPI, Header, HTTPException

from .backends import BackendError, MockBackend, OpenAICompatibleBackend
from .budgets import BudgetExceeded, UnknownKey
from .gateway import Gateway, GatewayConfigError
from .models import ChatRequest


def _build_backend():
    import os

    if os.environ.get("GATEWAY_BACKEND") == "openai-compatible":
        return OpenAICompatibleBackend(
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.environ.get("OPENAI_API_KEY"),
        )
    return MockBackend()


def create_app(gateway: Gateway | None = None) -> FastAPI:
    gateway = gateway or Gateway.from_env(backend=_build_backend())
    app = FastAPI(title="llm-gateway")

    @app.post("/v1/chat/completions")
    def chat_completions(request: ChatRequest, x_api_key: str | None = Header(default=None)):
        if not x_api_key:
            raise HTTPException(status_code=401, detail="missing X-API-Key header")
        try:
            return gateway.chat(x_api_key, request).model_dump()
        except UnknownKey as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except BudgetExceeded as exc:
            raise HTTPException(status_code=402, detail=str(exc)) from exc
        except (BackendError, GatewayConfigError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/usage")
    def usage(x_api_key: str | None = Header(default=None)):
        if not x_api_key:
            raise HTTPException(status_code=401, detail="missing X-API-Key header")
        try:
            key = gateway.usage_for(x_api_key)
        except UnknownKey as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        return {
            "project": key.project,
            "budget_usd": key.budget_usd,
            "used_usd": key.used_usd,
            "remaining_usd": key.remaining_usd,
        }

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "cache": type(gateway.cache).__name__,
            "models": sorted(gateway.models),
        }

    return app


app = create_app()
