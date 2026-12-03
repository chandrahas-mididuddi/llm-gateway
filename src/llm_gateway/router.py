"""Routing: pick a tier by prompt complexity, then walk the fallback
chain until a model answers.

Complexity is a small heuristic, and it is labelled as one: long prompts,
code, reasoning words and multi-part questions go to the frontier tier;
short factoid-style prompts go to the cheap tier. It is not a learned
classifier. It is transparent, which is the point — a routing decision
you cannot explain is a routing decision you cannot debug.
"""

from __future__ import annotations

REASONING_WORDS = {
    "why", "explain", "reason", "analyse", "analyze", "compare", "design",
    "derive", "prove", "trade-off", "tradeoff", "architecture", "debug",
}
CODE_MARKERS = {"```", "def ", "class ", "import ", "function", "SELECT ", "curl "}


def classify_complexity(prompt: str) -> str:
    text = prompt.lower()
    if len(prompt) > 1500:
        return "complex"
    if any(marker in prompt for marker in CODE_MARKERS):
        return "complex"
    words = set(text.split())
    if len(words & REASONING_WORDS) >= 2:
        return "complex"
    if len(prompt) > 400:
        return "medium"
    return "simple"


class ModelRouter:
    """tiers maps tier name -> ordered list of model ids (first is primary,
    the rest are fallbacks)."""

    def __init__(self, tiers: dict[str, list[str]]):
        self.tiers = tiers

    def candidates_for(self, prompt: str) -> list[str]:
        complexity = classify_complexity(prompt)
        tier = {"simple": "cheap", "medium": "balanced", "complex": "frontier"}[complexity]
        return list(self.tiers.get(tier, []))

    def tier_for(self, prompt: str) -> str:
        return {"simple": "cheap", "medium": "balanced", "complex": "frontier"}[
            classify_complexity(prompt)
        ]
