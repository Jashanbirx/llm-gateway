# LLM Gateway

One OpenAI-compatible endpoint in front of OpenAI, Claude, Gemini and local models. It picks a
model, caches answers, masks personal data, enforces limits and budgets, and shows what each team spends.

```
app ─▶ API key ─▶ rate limit ─▶ guardrails ─▶ cache ─▶ budget ─▶ router ─▶ provider
                  (Redis+Lua)   (Presidio)    (Redis,            (circuit breaker,
                                               Qdrant)            fallback, hedging)
                                                 └─ hit: reply at once
              every request ─▶ write-behind queue ─▶ Postgres ─▶ dashboard, Grafana
```

## Run it without Docker

Needs [uv](https://docs.astral.sh/uv/). Real Postgres and Redis are installed by pip into `.venv`.
Installing Redis compiles it, so on macOS you also need the Xcode command line tools.

```bash
uv run python -m scripts.dev
```

It prints the dashboard address and an admin key. With no provider keys it uses two demo
providers that echo your question, so every feature can be tried for free. In the dashboard:
create a team, create a key, then use the Playground. **Simulate outage** shows fallback working.

To use real models, copy `.env.example` to `.env`, add one or more provider keys and restart.

## Run the full stack

```bash
docker compose up --build --scale gateway=3
```

Set `ADMIN_KEY`, `POSTGRES_PASSWORD` (letters and digits only: it goes into a URL) and
`GRAFANA_PASSWORD` in `.env` first. Gateway: `localhost:8080`, Grafana: `localhost:3000`, traces in
Jaeger: `localhost:16686`. nginx serves plain HTTP, so add TLS before exposing it.

## Call it

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="gw-...")
client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Hello"}])
```

| Option | Effect |
|---|---|
| `model: "auto"` | The router chooses. Or name any model from `gateway.yaml` |
| `"prompt": {"name": "support", "variables": {...}}` | Adds a stored prompt; versions are A/B tested by weight, sticky per `user` |
| header `x-gateway-cache: off` | Skip the cache |
| header `x-gateway-hedge: on` | If the first model is slow, race a second one (not for streams) |

Reply headers say what happened: `x-gateway-model`, `x-gateway-provider`, `x-gateway-cache`, `x-gateway-request-id`.

## How it works

| File | What to read it for |
|---|---|
| `gateway/pipeline.py` | The path of one request, start to finish |
| `gateway/limits.py` | Token bucket and budget holds, as atomic Lua scripts |
| `gateway/guardrails.py` | PII masking and restoring, also across stream chunks; injection rules |
| `gateway/cache.py` | Exact cache with consistent hashing; semantic cache and its safety checks |
| `gateway/router.py` | Difficulty score, model choice, fallback order |
| `gateway/breaker.py` | Circuit breaker |
| `gateway/providers/` | OpenAI-compatible and Claude adapters |
| `gateway/usage.py` | Write-behind log |

Design decisions:

- **Similar is not the same.** "Is it safe?" and "Is it not safe?" score 0.98 cosine similarity. A semantic
  hit must also agree on numbers, names, negation, opposites and word order.
- **PII is masked before the cache and the provider**, then restored only in the caller's own reply. Two people
  asking the same thing share one cached answer, and each sees their own details.
- **Caches are per team**, so one team can never receive another's answer.
- **Budgets use holds.** The estimated cost is reserved before the call and replaced by the real cost after it, so
  parallel requests cannot overspend together.
- **Redis or Qdrant down: requests still go through**, without limits or cache. That favours uptime over strict spending.
- **A stream can fall back only before its first chunk.** After that the client has already seen text.

## Measure it

```bash
uv run pytest
uv run python -m scripts.replay --admin-key KEY
uv run python -m scripts.loadtest --admin-key KEY --seconds 15 --users 50
```

Results on an Apple M2, one gateway process, simulated providers, load generator on the same machine:

| | |
|---|---|
| Replay of `scripts/query_log.jsonl` (76 requests) | 69% cheaper than sending everything to the strong model; 62% cache hits |
| Load, 50 users, half the questions repeated | 301 requests/s, no errors |
| Time added by the gateway, median | 1.5 ms on an exact hit, 16 ms on a miss |
| Time added by the gateway, p99 | 118 ms |

The bundled query log is synthetic. To measure savings on your own traffic, pass a log with `--log`
(one `{"text": ...}` per line).
`loadtest/k6.js` is the k6 version for the Docker stack.

## Limits

- Prompt injection, toxicity and off-topic checks are pattern lists. They stop common cases, not a determined attacker.
- PII covers email, phone (IN, US, GB), Aadhaar, PAN and card numbers. Names and addresses are not masked, and
  text inside images is not checked.
- Difficulty routing uses rules, not a model. Check it against your own traffic.
- Prices in `gateway.yaml` were copied on 2027-01-01 and are flat rates: long-prompt and provider cache pricing are ignored.
- The losing call of a hedged pair may still be billed by its provider; that cost is not counted.
- Circuit breaker state is per pod, so the dashboard shows the pod that answered it.
- Claude always runs with thinking on, which uses output tokens: a very small `max_tokens` can return an empty reply.
  Forced `tool_choice` is turned into an instruction, and Claude Opus 5.6 requires 30-day data retention.
