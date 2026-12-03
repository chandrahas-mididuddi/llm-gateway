"""The gateway itself: auth, budget, cache, route, fallback, log.

Order of operations for a request:
1. Authenticate the API key.
2. Estimate the cost of the cheapest tier and check the budget. (The
   estimate is a ceiling, not a promise; the real charge uses the model
   that actually answered.)
3. Check the semantic cache. A hit costs $0, uses no budget, and is
   logged as a hit.
4. Route by complexity and walk the fallback chain until a model answers.
5. Charge the real cost, log the usage, cache the response.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import yaml

from .backends import BackendError, MockBackend, OpenAICompatibleBackend
from .budgets import BudgetExceeded, BudgetStore, UnknownKey
from .cache import MemoryCache, RedisCache, build_cache
from .cost import estimate_cost_usd, estimate_tokens
from .models import ApiKey, ChatRequest, ChatResponse, UsageRecord
from .router import ModelRouter


class GatewayConfigError(Exception):
    pass


class Gateway:
    def __init__(
        self,
        config_path: Path,
        api_keys_path: Path,
        usage_log_path: Path | None = None,
        backend=None,
        redis_url: str | None = None,
    ):
        with Path(config_path).open() as fh:
            config = yaml.safe_load(fh)
        self.models = config["models"]  # model id -> {tier, price_in_per_1k, price_out_per_1k}
        self.tiers = config["tiers"]  # tier -> ordered model ids
        cache_cfg = config.get("cache", {})
        self.router = ModelRouter(self.tiers)
        self.cache = build_cache(
            redis_url,
            threshold=float(cache_cfg.get("similarity_threshold", 0.85)),
            ttl_seconds=int(cache_cfg.get("ttl_seconds", 3600)),
        )
        with Path(api_keys_path).open() as fh:
            keys_data = yaml.safe_load(fh)
        self.budgets = BudgetStore([ApiKey.model_validate(k) for k in keys_data["keys"]])
        self.backend = backend or MockBackend()
        self.usage_log_path = Path(usage_log_path) if usage_log_path else None

    @classmethod
    def from_env(cls, backend=None) -> "Gateway":
        import os

        return cls(
            config_path=Path(os.environ.get("GATEWAY_CONFIG", "config/gateway.yaml")),
            api_keys_path=Path(os.environ.get("API_KEYS_PATH", "config/api_keys.yaml")),
            usage_log_path=Path(os.environ.get("USAGE_LOG", "data/usage.jsonl")),
            backend=backend,
            redis_url=os.environ.get("REDIS_URL"),
        )

    def _price(self, model: str) -> tuple[float, float]:
        info = self.models.get(model)
        if info is None:
            raise GatewayConfigError(f"unknown model {model!r} in gateway config")
        return float(info["price_in_per_1k"]), float(info["price_out_per_1k"])

    def _log(self, record: UsageRecord) -> None:
        if self.usage_log_path is None:
            return
        self.usage_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.usage_log_path.open("a") as fh:
            fh.write(record.model_dump_json() + "\n")

    def chat(self, api_key: str, request: ChatRequest) -> ChatResponse:
        key = self.budgets.authenticate(api_key)
        prompt = request.last_user_message
        input_tokens = estimate_tokens(request.prompt)

        # 1. Budget check against the cheapest candidate, so we never start
        #    work we cannot pay for.
        candidates = self.router.candidates_for(prompt)
        if not candidates:
            raise GatewayConfigError("no models configured for this prompt tier")
        cheapest_price = min(self._price(m) for m in candidates)
        cheapest_estimate = estimate_cost_usd(
            input_tokens, request.max_tokens, *cheapest_price
        )
        self.budgets.check(key, cheapest_estimate)

        # 2. Semantic cache.
        started = time.perf_counter()
        cached = self.cache.get(prompt)
        if cached is not None:
            response_text, model, similarity = cached
            latency_ms = (time.perf_counter() - started) * 1000
            self._log(UsageRecord(
                api_key=key.key, project=key.project, model=model,
                input_tokens=input_tokens, output_tokens=estimate_tokens(response_text),
                cost_usd=0.0, latency_ms=round(latency_ms, 2), cached=True, fallback_used=False,
            ))
            return ChatResponse(
                content=response_text, model=model, cached=True,
                cache_similarity=similarity, input_tokens=input_tokens,
                output_tokens=estimate_tokens(response_text), cost_usd=0.0,
                latency_ms=round(latency_ms, 2),
            )

        # 3. Route with fallback.
        last_error: str | None = None
        fallback_used = False
        chosen: str | None = None
        result = None
        for index, model in enumerate(candidates):
            try:
                result = self.backend.complete(model, request.prompt, request.max_tokens)
                chosen = model
                fallback_used = index > 0
                break
            except BackendError as exc:
                last_error = str(exc)
        if result is None or chosen is None:
            raise BackendError(f"all models failed for this prompt (last error: {last_error})")

        price_in, price_out = self._price(chosen)
        cost = estimate_cost_usd(input_tokens, result.output_tokens, price_in, price_out)
        self.budgets.charge(key, cost)
        latency_ms = (time.perf_counter() - started) * 1000
        self.cache.put(prompt, result.content, chosen)
        self._log(UsageRecord(
            api_key=key.key, project=key.project, model=chosen,
            input_tokens=input_tokens, output_tokens=result.output_tokens,
            cost_usd=cost, latency_ms=round(latency_ms, 2),
            cached=False, fallback_used=fallback_used,
        ))
        return ChatResponse(
            content=result.content, model=chosen, cached=False,
            input_tokens=input_tokens, output_tokens=result.output_tokens,
            cost_usd=cost, latency_ms=round(latency_ms, 2),
        )

    def usage_for(self, api_key: str) -> ApiKey:
        return self.budgets.authenticate(api_key)


def load_gateway(backend=None) -> Gateway:
    return Gateway.from_env(backend=backend)
