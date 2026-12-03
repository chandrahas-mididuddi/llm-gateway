"""Models. Requests and responses follow the OpenAI chat-completions shape
closely enough that an existing client can point at this gateway with a
base-URL change and nothing else.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    model: str | None = None  # optional hint; the gateway routes if omitted
    max_tokens: int = Field(default=512, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)

    @property
    def prompt(self) -> str:
        return "\n".join(f"{m.role}: {m.content}" for m in self.messages)

    @property
    def last_user_message(self) -> str:
        for message in reversed(self.messages):
            if message.role == "user":
                return message.content
        return self.messages[-1].content


class ChatResponse(BaseModel):
    content: str
    model: str
    cached: bool = False
    cache_similarity: float | None = None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float


class ApiKey(BaseModel):
    key: str
    project: str
    budget_usd: float = Field(ge=0.0)
    used_usd: float = Field(default=0.0, ge=0.0)

    @property
    def remaining_usd(self) -> float:
        return max(self.budget_usd - self.used_usd, 0.0)


class UsageRecord(BaseModel):
    api_key: str
    project: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    cached: bool
    fallback_used: bool
