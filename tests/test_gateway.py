import json

import pytest

from llm_gateway.backends import BackendError, MockBackend
from llm_gateway.cost import estimate_cost_usd, estimate_tokens
from llm_gateway.gateway import Gateway
from tests.conftest import CONFIG, KEYS, _request


def test_estimate_tokens():
    assert estimate_tokens("") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcdefgh") == 2


def test_estimate_cost():
    # 1000 in tokens at $0.001/1k + 500 out at $0.002/1k = $0.002
    assert estimate_cost_usd(1000, 500, 0.001, 0.002) == 0.002


def test_simple_request_routes_to_cheap(gateway):
    resp = gateway.chat("demo-key-123", _request("What is the capital of France?"))
    assert resp.model == "cheap-small"
    assert resp.cached is False
    assert resp.cost_usd > 0
    assert "[cheap-small]" in resp.content


def test_second_identical_request_hits_cache(gateway):
    first = gateway.chat("demo-key-123", _request("What is the capital of France?"))
    second = gateway.chat("demo-key-123", _request("What is the capital of France?"))
    assert second.cached is True
    assert second.cost_usd == 0.0
    assert second.cache_similarity == 1.0
    assert second.content == first.content


def test_cache_hit_does_not_charge_budget(gateway):
    gateway.chat("demo-key-123", _request("What is the capital of France?"))
    before = gateway.usage_for("demo-key-123").used_usd
    gateway.chat("demo-key-123", _request("What is the capital of France?"))
    assert gateway.usage_for("demo-key-123").used_usd == before


def test_complex_request_routes_to_frontier(gateway):
    resp = gateway.chat(
        "demo-key-123",
        _request("Explain why this architecture has this trade-off and compare the two designs in detail."),
    )
    assert resp.model == "frontier-large"


def test_fallback_when_primary_is_down(tmp_path):
    gateway = Gateway(
        config_path=CONFIG,
        api_keys_path=KEYS,
        usage_log_path=tmp_path / "usage.jsonl",
        backend=MockBackend(failures={"cheap-small"}),
    )
    resp = gateway.chat("demo-key-123", _request("What is the capital of France?"))
    assert resp.model == "cheap-small-2"


def test_all_models_down_raises(tmp_path):
    gateway = Gateway(
        config_path=CONFIG,
        api_keys_path=KEYS,
        usage_log_path=tmp_path / "usage.jsonl",
        backend=MockBackend(failures={"cheap-small", "cheap-small-2"}),
    )
    with pytest.raises(BackendError, match="all models failed"):
        gateway.chat("demo-key-123", _request("What is the capital of France?"))


def test_unknown_key_rejected(gateway):
    from llm_gateway.budgets import UnknownKey

    with pytest.raises(UnknownKey):
        gateway.chat("not-a-key", _request("hi"))


def test_empty_budget_key_refused(gateway):
    from llm_gateway.budgets import BudgetExceeded

    with pytest.raises(BudgetExceeded):
        gateway.chat("demo-key-empty", _request("What is the capital of France?"))


def test_usage_log_written(tmp_path):
    gateway = Gateway(
        config_path=CONFIG,
        api_keys_path=KEYS,
        usage_log_path=tmp_path / "usage.jsonl",
        backend=MockBackend(),
    )
    gateway.chat("demo-key-123", _request("What is the capital of France?"))
    lines = (tmp_path / "usage.jsonl").read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["model"] == "cheap-small"
    assert record["cached"] is False
