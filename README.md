# llm-gateway

A production LLM gateway service: one endpoint in front of your models,
with a semantic cache, per-project token budgets, and fallback routing
when a model is down.

> Portfolio project. Not affiliated with any LLM provider, and not used
> in production anywhere. It is a working demo of the gateway I would
> want in front of a real LLM service.

## How this differs from llm-router-cost-optimizer

I already have a router project, and I built this one because the router
is not a service. The router is a library: you call it, it picks a model
and tracks the cost. This gateway is a runnable HTTP service that sits in
front of your models. It adds four things the router does not have: a
semantic cache backed by Redis (with an in-memory fallback so it still
works with no infrastructure), per-API-key token budgets that refuse
requests when the money runs out, API-key authentication, and a usage log
of every request with its model, tokens, cost and latency. The router
answers "which model is cheapest for this prompt". The gateway answers
"can this project afford this request, have we already answered it, and
what do we do when the model is down". Same family, different job.

## The problem, in plain words

When several apps or teams share LLM access, three things go wrong.
First, the same question gets asked and paid for over and over. Second,
nobody knows who spent what until the bill arrives. Third, when a model
has an outage, every caller fails instead of falling back to the next
best model.

This gateway fixes all three in one place: a semantic cache so a
near-duplicate question costs nothing, a budget per API key that stops
spending before it happens, and a fallback chain per tier so a dead model
is a delay, not an outage.

## How it works

```
POST /v1/chat/completions   (X-API-Key header, OpenAI-shaped body)
  1. authenticate the key
  2. estimate the cheapest tier's cost, refuse if the budget cannot cover it
  3. check the semantic cache — a hit costs $0 and uses no budget
  4. route by complexity, walk the fallback chain until a model answers
  5. charge the real cost, log the usage, cache the response

src/llm_gateway/
  cache.py     semantic cache: in-memory by default, Redis when
               REDIS_URL is set and reachable, in-memory fallback
               when it is not. A cache never takes the gateway down.
  budgets.py   per-key budgets, charge and pre-check.
  router.py    complexity heuristic (length, code, reasoning words)
               and the tier fallback order.
  backends.py  MockBackend for demos and tests; OpenAICompatibleBackend
               for any OpenAI-shaped endpoint.
  cost.py      token estimation (~4 chars per token) and pricing.
  gateway.py   the request pipeline above.
  api.py       FastAPI: chat, usage, health.
```

Routing is a small heuristic, and it says so in the code. Long prompts,
code blocks and reasoning words go to the frontier tier; short factoids
go to the cheap tier. It is not a learned classifier. I would rather have
a routing rule I can explain than a clever one I cannot debug.

## How to run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
PYTHONPATH=src pytest -q
uvicorn llm_gateway.api:app --reload
```

Try it (the demo key has a $5 budget):

```bash
curl -X POST localhost:8000/v1/chat/completions \
  -H 'X-API-Key: demo-key-123' -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}]}'
# first call: model cheap-small, cached false, small cost
# same call again: cached true, cost $0

curl localhost:8000/usage -H 'X-API-Key: demo-key-123'
curl localhost:8000/health
```

With Redis running, set `REDIS_URL=redis://localhost:6379/0` and the
cache becomes shared and persistent. Without it, the gateway uses the
in-memory cache and logs a warning.

## What the numbers mean

Prices in `config/gateway.yaml` are demo rates per 1,000 tokens, not
real provider prices. A short factoid routed to the cheap tier costs
about $0.00001 in the demo; the same prompt on the frontier tier would
cost about $0.0002. The point is not the exact numbers, it is that the
gateway knows the cost of every request and can show it per key.

Token counts are approximate (about 4 characters per token). That is
honest for a demo and for budget enforcement at this scale. A production
gateway would use the provider's tokenizer, and the cost module is the
one place that change would land.

## Failure modes

- **A model is down.** The gateway walks the fallback chain for that
  tier. If every model in the tier fails, the request fails with a 502
  and a clear message instead of a timeout.
- **The budget runs out.** The gateway refuses the request with a 402
  before doing any work. The error says how much is left.
- **Redis is down.** The gateway logs a warning and uses the in-memory
  cache. Requests keep working; the cache just stops being shared.
- **The same question, asked twice.** The second one is a cache hit:
  $0, no budget used, same answer. Near-duplicates (similarity above
  0.85) hit too.
- **An unknown API key.** 401. No key at all is also 401.

## Honest limitations

- The mock backend is a canned responder. It exists so the gateway can
  be demonstrated and tested with no API key. Point
  `GATEWAY_BACKEND=openai-compatible` at a real endpoint for real
  answers.
- Token counting is approximate. Budget enforcement is therefore
  approximate too, and the README says so rather than pretending
  otherwise.
- Budgets live in memory (loaded from `config/api_keys.yaml` at
  startup). Restart the gateway and the spent amounts reset. A real
  deployment needs the budgets in a database.
- The cache similarity is word-set overlap, not embeddings. It catches
  near-duplicates and paraphrases, and it misses rewordings that share
  few words. Embeddings would be the next step.
- There is no streaming, no rate limiting per key, and no per-model
  concurrency control. Those are real gaps for a production gateway.

## What I would do differently with more time

I would move budgets and usage into Postgres, add embedding-based
similarity for the cache, and add per-key rate limits next to the budget
check. The request pipeline — auth, budget, cache, route, fallback, log
— would stay in the same order, because that order is the part that
actually matters.
