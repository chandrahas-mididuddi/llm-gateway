from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llm_gateway.api import create_app
from llm_gateway.backends import MockBackend
from llm_gateway.gateway import Gateway
from llm_gateway.models import ChatMessage, ChatRequest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "config" / "gateway.yaml"
KEYS = PROJECT_ROOT / "config" / "api_keys.yaml"


def _request(text: str) -> ChatRequest:
    return ChatRequest(messages=[ChatMessage(role="user", content=text)])


@pytest.fixture()
def gateway(tmp_path):
    return Gateway(
        config_path=CONFIG,
        api_keys_path=KEYS,
        usage_log_path=tmp_path / "usage.jsonl",
        backend=MockBackend(),
    )


@pytest.fixture()
def client(gateway):
    return TestClient(create_app(gateway))
