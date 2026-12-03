from llm_gateway.cache import MemoryCache, build_cache


def test_empty_cache_misses():
    cache = MemoryCache()
    assert cache.get("hello") is None


def test_exact_prompt_hits():
    cache = MemoryCache()
    cache.put("What is the capital of France?", "Paris.", "cheap-small")
    hit = cache.get("What is the capital of France?")
    assert hit is not None
    assert hit[0] == "Paris."
    assert hit[1] == "cheap-small"
    assert hit[2] == 1.0


def test_paraphrase_hits_above_threshold():
    cache = MemoryCache(threshold=0.85)
    cache.put("What is the capital of France?", "Paris.", "cheap-small")
    hit = cache.get("What is the capital city of France?")
    assert hit is not None
    assert hit[2] >= 0.85


def test_unrelated_prompt_misses():
    cache = MemoryCache()
    cache.put("What is the capital of France?", "Paris.", "cheap-small")
    assert cache.get("How do I bake sourdough bread?") is None


def test_ttl_expires_entries():
    cache = MemoryCache(ttl_seconds=0)
    cache.put("hello", "world", "cheap-small")
    assert cache.get("hello") is None
    assert len(cache) == 0


def test_most_similar_entry_wins():
    cache = MemoryCache()
    cache.put("What is the capital of France?", "Paris.", "cheap-small")
    cache.put("What is the capital city of France?", "Paris, France.", "cheap-small")
    hit = cache.get("What is the capital city of France?")
    assert hit is not None
    assert hit[0] == "Paris, France."


def test_build_cache_falls_back_without_redis():
    cache = build_cache("redis://localhost:6399/0", 0.85, 3600)
    assert isinstance(cache, MemoryCache)


def test_build_cache_no_url_uses_memory():
    assert isinstance(build_cache(None, 0.85, 3600), MemoryCache)
