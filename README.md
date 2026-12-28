# semantic-cache-proxy

[![CI](https://github.com/911nxt/semantic-cache-proxy/actions/workflows/ci.yml/badge.svg)](https://github.com/911nxt/semantic-cache-proxy/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](./Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

Drop-in, OpenAI-compatible **Semantic Caching & Cost-Optimization Gateway** built with FastAPI, persistent SQLite + in-memory NumPy vector storage, multi-tier lookup (**L1 Exact SHA-256** + **L2 Semantic Cosine Similarity**), TTL/LRU eviction, real-time USD/token savings accounting, and a **built-in interactive Observability Web Dashboard**.

Runs completely **zero-key out of the box** (offline `SemanticFeatureEmbedder` + `SimulatedLLMUpstream`, no `torch` or `sentence-transformers` bloat) and switches seamlessly to any live OpenAI-compatible LLM or embeddings endpoint via environment variables.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / SDK\n(OpenAI-compatible)"] --> Proxy["Semantic Cache Proxy\n(FastAPI POST /v1/chat/completions)"]

    Proxy --> Bypass{"Cache-Control:\nno-cache?"}
    Bypass -- Yes --> Upstream["Upstream LLM\n(OpenAI-Compatible or Simulated)"]
    Bypass -- No --> L1["L1 Exact Lookup\nSHA-256 (O(1))"]

    L1 -- EXACT_HIT --> Response["Response + Telemetry Headers\nX-Cache-Status / Similarity /\nSaved-USD / Latency-Ms"]
    L1 -- Miss --> L2["L2 Semantic Lookup\nNumPy Cosine Matrix\n(Scoped by model + temp bucket)"]

    L2 -- "SEMANTIC_HIT (sim ≥ θ)" --> Response
    L2 -- Miss --> Upstream

    Upstream --> WriteThrough["Write-Through Persistence\nSQLite (WAL) + In-Memory Matrix\n(TTL + LRU Eviction)"]
    WriteThrough --> Response

    Store[("SQLite Store\ndata/semantic_cache.db")] <--> WriteThrough
    Store -. Startup Reload .-> L1
    Store -. Startup Reload .-> L2

    Proxy --> Telemetry["Real-Time Telemetry\n(p50/p95 Latency, USD & Tokens Saved)"]
    Telemetry --> Dashboard["Live Observability Dashboard\n(GET / · Interactive Playground)"]
    Store --> Dashboard
```

### Key Engineering Features
- **Two-Tier Caching:** O(1) SHA-256 exact lookup (`EXACT_HIT`) followed by vectorized NumPy cosine similarity (`SEMANTIC_HIT`) scoped strictly by `(model, temperature_bucket)` to eliminate cross-model and creative-temperature contamination.
- **Persistent SQLite + Vector Matrix:** Entries survive server restarts via WAL-mode SQLite (`embedding_blob`, `hit_count`, `created_at`, `last_accessed_at`, `expires_at`) and automatically enforce TTL expiration and LRU eviction above `MAX_CACHE_ENTRIES`.
- **Pluggable Embedders (No Heavy ML Deps):** Ships with a fast, deterministic `SemanticFeatureEmbedder` combining synonym canonicalization, conservative stemming, order-independent concept bigrams, and character 3–5 gram signed hashing (`blake2b`), plus an optional `OpenAICompatibleEmbedder` for `/v1/embeddings`.
- **Drop-In Proxy Headers:** Emits `X-Cache-Status` (`EXACT_HIT` | `SEMANTIC_HIT` | `MISS` | `BYPASS`), `X-Cache-Similarity`, `X-Cache-Saved-USD`, and `X-Proxy-Latency-Ms`. Supports `Cache-Control: no-cache` and per-request `X-Cache-Threshold` overrides.
- **Real-Time Cost & Token Accounting:** Built-in pricing table (USD per 1M input/output tokens) for `gpt-4o`, `gpt-4o-mini`, `claude-3-5-sonnet`, `gemini-2.5-flash`, and `gemini-2.5-pro`.

---

## Measured Benchmark

Replayed [`data/traffic_workload.json`](./data/traffic_workload.json) (60 realistic enterprise SaaS support & developer Q&A requests: 15 cold seeds, 15 exact repeats, 22 semantic paraphrases, and 8 distinct unrelated prompts across `gpt-4o`, `gpt-4o-mini`, `claude-3-5-sonnet`, and `gemini-2.5-flash`) with **120 ms simulated upstream LLM latency** and **`θ = 0.86`**:

| Mode | Hit Rate | Exact / Semantic / Miss | False-Hit Rate | Cost Reduction | USD Saved | Avg Latency (Speedup) | p95 Latency (Speedup) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Cache** | 0.0% | 0 / 0 / 60 | 0.00% (0) | 0.0% | $0.000000 | 120.46 ms (1.00x) | 120.98 ms (1.00x) |
| **Exact-Only Cache** | 25.0% | 15 / 0 / 45 | 0.00% (0) | 24.5% | $0.008164 | 90.57 ms (1.33x) | 121.94 ms (0.99x) |
| **Semantic Cache** | **58.3%** | **15 / 20 / 25** | **0.00% (0)** | **55.3%** | **$0.018425** | **50.72 ms (2.38x)** | 121.99 ms (0.99x) |

### Takeaways
- **2.33× higher hit rate** than exact-only caching (**58.3%** vs **25.0%**) with **0.00% false collisions** across all distinct prompts (including prompts with superficial word overlap like *"reset my API token"* vs *"reset my staging database schema"* and *"reset my forgotten password"*).
- **2.26× greater cost savings** (**55.3%** cost reduction vs **24.5%** for exact-only) and **2.38× faster average latency** (**50.72 ms** vs **120.46 ms**).
- **Honest p95 tail behavior:** Because 41.7% of requests are genuine misses (15 cold seeds + 8 unrelated queries + 2 conservative paraphrase misses below `θ = 0.86`), p95 latency stays inside the ~122 ms upstream tail until warm-cache traffic dominates (>95% hit ratio).

Reproduce locally:
```bash
python scripts/run_benchmark.py --verbose
```

---

## Quickstart

### Local (Windows PowerShell)
```powershell
git clone https://github.com/911nxt/semantic-cache-proxy.git
cd semantic-cache-proxy

python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Start the proxy + live observability dashboard at http://127.0.0.1:8000
.venv\Scripts\python.exe -m semantic_cache_proxy serve
```

### Local (Linux / macOS)
```bash
git clone https://github.com/911nxt/semantic-cache-proxy.git
cd semantic-cache-proxy

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip && pip install -e ".[dev]"

semantic-cache-proxy serve
```

### Docker
```bash
docker build -t semantic-cache-proxy .
docker run --rm -p 8000:8000 -v cache_data:/app/data semantic-cache-proxy
```

Open **`http://127.0.0.1:8000`** for the built-in dark Observability Dashboard and interactive Prompt Playground, or **`http://127.0.0.1:8000/docs`** for OpenAPI/Swagger documentation.

To connect a real OpenAI-compatible provider, copy `.env.example` to `.env` and set:
```env
UPSTREAM_BASE_URL=https://api.openai.com/v1
UPSTREAM_API_KEY=sk-...
# Optional: swap the offline embedder for live embeddings
EMBEDDING_BASE_URL=https://api.openai.com/v1
EMBEDDING_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small
```

---

## API & Proxy Examples

### PowerShell
```powershell
# 1. Seed request (MISS)
$body = @{
  model = "gpt-4o-mini"
  messages = @(@{ role = "user"; content = "How do I reset my API token?" })
} | ConvertTo-Json -Depth 4
Invoke-WebRequest -Method Post -Uri "http://127.0.0.1:8000/v1/chat/completions" `
  -ContentType "application/json" -Body $body | Select-Object -ExpandProperty Headers

# 2. Semantic paraphrase (SEMANTIC_HIT)
$para = @{
  model = "gpt-4o-mini"
  messages = @(@{ role = "user"; content = "Steps to regenerate my API key" })
} | ConvertTo-Json -Depth 4
Invoke-WebRequest -Method Post -Uri "http://127.0.0.1:8000/v1/chat/completions" `
  -ContentType "application/json" -Body $para | Select-Object -ExpandProperty Headers

# 3. Telemetry snapshot & cache invalidation
Invoke-RestMethod "http://127.0.0.1:8000/v1/metrics"
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/v1/cache/clear?model=gpt-4o-mini"
```

### curl
```bash
# Seed (MISS)
curl -i -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"How do I reset my API token?"}]}'

# Paraphrase (SEMANTIC_HIT)
curl -i -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Steps to regenerate my API key"}]}'

# Bypass cache explicitly
curl -i -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Cache-Control: no-cache" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"How do I reset my API token?"}]}'

# Override similarity threshold per request (values > 1.0 force exact-only)
curl -i -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Cache-Threshold: 0.92" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Steps to regenerate my API key"}]}'
```

---

## Observability Dashboard (`GET /`)

Served directly by FastAPI with zero frontend build step or external CDN dependencies:
- **Live KPI Cards:** Hit Rate % (with Exact vs Semantic stacked bar), USD Saved & Cost Reduction %, Tokens Saved (Prompt/Completion split), and Latency Speedup multiplier.
- **Tier & Latency Telemetry:** Real-time traffic breakdown (`EXACT_HIT`, `SEMANTIC_HIT`, `MISS`, `BYPASS`) plus hit vs miss p50/p95 latency bars.
- **Interactive Prompt Playground:** Select model, temperature, similarity threshold override slider, or `Cache-Control: no-cache` bypass, send one-click seed/paraphrase/unrelated prompts, and inspect returned `X-Cache-*` headers instantly.
- **Recent Cache Entries Table:** Filter persistent SQLite entries by model, inspect hit counts, token counts, and TTL remaining, or purge cache namespaces with one click.

---

## Configuration

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `SIMILARITY_THRESHOLD` | `0.86` | Minimum cosine similarity for L2 `SEMANTIC_HIT` |
| `CACHE_TTL_SECONDS` | `86400` | Entry time-to-live in seconds (24 hours) |
| `MAX_CACHE_ENTRIES` | `5000` | Maximum entries retained before LRU eviction |
| `EMBEDDING_DIM` | `384` | Vector dimensionality for the offline embedder |
| `DB_PATH` | `data/semantic_cache.db` | SQLite persistence file path |
| `UPSTREAM_BASE_URL` | `""` | OpenAI-compatible base URL (empty = offline simulator) |
| `UPSTREAM_API_KEY` | `""` | Bearer token for upstream LLM API |
| `DEFAULT_MODEL` | `gpt-4o-mini` | Fallback model when omitted from request |
| `EMBEDDING_BASE_URL` | `""` | Optional OpenAI-compatible `/embeddings` base URL |
| `EMBEDDING_API_KEY` | `""` | Bearer token for optional embeddings endpoint |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Model name for optional embeddings endpoint |
| `SIMULATED_LATENCY_MS` | `0.0` | Added latency for offline demos/benchmarks |

---

## Testing & Verification

```bash
ruff check .
pytest -v
python scripts/run_benchmark.py
```

## License

MIT © 2026 [911nxt](https://github.com/911nxt)
