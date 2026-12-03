def test_chat_endpoint_happy_path(client):
    resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "What is the capital of France?"}]},
        headers={"X-API-Key": "demo-key-123"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "cheap-small"
    assert body["cached"] is False


def test_chat_endpoint_cache_hit(client):
    headers = {"X-API-Key": "demo-key-123"}
    payload = {"messages": [{"role": "user", "content": "What is the capital of France?"}]}
    client.post("/v1/chat/completions", json=payload, headers=headers)
    resp = client.post("/v1/chat/completions", json=payload, headers=headers)
    assert resp.json()["cached"] is True


def test_chat_endpoint_missing_key_401(client):
    resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 401


def test_chat_endpoint_unknown_key_401(client):
    resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
        headers={"X-API-Key": "nope"},
    )
    assert resp.status_code == 401


def test_chat_endpoint_budget_exceeded_402(client):
    resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
        headers={"X-API-Key": "demo-key-empty"},
    )
    assert resp.status_code == 402


def test_usage_endpoint(client):
    resp = client.get("/usage", headers={"X-API-Key": "demo-key-123"})
    assert resp.status_code == 200
    assert resp.json()["project"] == "demo"
    assert resp.json()["budget_usd"] == 5.0


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert "cheap-small" in resp.json()["models"]
