from llm_gateway.router import ModelRouter, classify_complexity

TIERS = {
    "cheap": ["cheap-small", "cheap-small-2"],
    "balanced": ["balanced-mid", "balanced-mid-2"],
    "frontier": ["frontier-large", "frontier-large-2"],
}


def test_short_factoid_is_simple():
    assert classify_complexity("What is the capital of France?") == "simple"


def test_long_prompt_is_complex():
    assert classify_complexity("x " * 800) == "complex"


def test_code_is_complex():
    assert classify_complexity("Debug this:\n```python\ndef foo():\n    pass\n```") == "complex"


def test_reasoning_words_make_it_complex():
    assert classify_complexity(
        "Explain why the architecture has this trade-off and compare the two designs."
    ) == "complex"


def test_medium_length_is_medium():
    assert classify_complexity("Write a short paragraph about the history of trains. " * 8) == "medium"


def test_router_picks_cheap_tier_for_simple():
    router = ModelRouter(TIERS)
    assert router.candidates_for("What time is it?") == ["cheap-small", "cheap-small-2"]


def test_router_picks_frontier_for_complex():
    router = ModelRouter(TIERS)
    candidates = router.candidates_for(
        "Explain why this architecture has this trade-off and compare the designs."
    )
    assert candidates == ["frontier-large", "frontier-large-2"]


def test_router_tier_name():
    router = ModelRouter(TIERS)
    assert router.tier_for("hi") == "cheap"
    assert router.tier_for("x " * 800) == "frontier"
