# Reproducibility Guide

Every quantitative claim in this repository links to an archived raw JSON/JSONL artifact under `benchmarks/`. Use the pinned model revisions and offline mode (`HF_HUB_OFFLINE=1`) once weights are cached locally.

## Pinned environment and models

- **Target host:** Apple M4 MacBook Air (16 GB unified memory, 10-core GPU, passive cooling), macOS arm64.
- **Default model:** `distilgpt2` revision `2290a62682d06624634c1f46a6ad5be0f47f38aa` (float32, 81,912,576 parameters).
- **Optional GQA model:** `HuggingFaceTB/SmolLM2-135M` revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (float32).
- **Python runtime:** `.venv/bin/python` (Python 3.12, PyTorch 2.15.0, Transformers 5.27.0).

## Verification matrix

| Backend | Status | Verification command / note |
|:---|:---|:---|
| macOS Apple Silicon (`mps`) | Verified | Native inference, cache, paged KV, scheduling, SmolLM2, open-loop load, HF reference |
| macOS CPU (`cpu`) | Verified | Full unit/integration suite, paged KV, SmolLM2, 2-replica routing & kill failover |
| Docker CPU | Verified (earlier baseline) | Single-container CPU serving with `PUBLIC_DEMO=1` (see `README.md#docker-on-cpu`) |
| NVIDIA CUDA / Triton | Deferred | Pending NVIDIA hardware; prep edits preserved in `benchmarks/paged_profile.py` and `tests/test_smollm.py` |
| External engines (`vllm`, `sglang`, `mlx_lm`, `llama_cpp`) | Not installed | Recorded as unavailable; `benchmarks/load.py --server-url` supports compatible HTTP endpoints |

## Test suites

```sh
# Full Python regression suite (offline weights + loopback HTTP + resilience + tracing)
HF_HUB_OFFLINE=1 RUN_MODEL_TESTS=1 RUN_HTTP_TESTS=1 python -m pytest -q

# Frontend tests
node --test frontend/tests/*.test.js
```

## Reproduce benchmarks and charts

All benchmark CLIs refuse to overwrite existing output files; pass a fresh path under `/tmp/`.

```sh
# 1. KV cache baseline (paired MPS)
HF_HUB_OFFLINE=1 python -m benchmarks.cache --device mps --runs 10 --output /tmp/cache-rerun.json

# 2. Paged KV churn & prefix sharing
HF_HUB_OFFLINE=1 python -m benchmarks.paged --device mps --output /tmp/paged-rerun.json
HF_HUB_OFFLINE=1 python -m benchmarks.paged_sharing --device mps --output /tmp/paged-sharing-rerun.json

# 3. Token-budget scheduling & KV-aware admission fairness
HF_HUB_OFFLINE=1 python -m benchmarks.scheduling --device mps --output /tmp/scheduling-rerun.json
HF_HUB_OFFLINE=1 python -m benchmarks.admission --device mps --output /tmp/admission-rerun.json

# 4. SmolLM2 validation & M4 paged GQA decode profile
HF_HUB_OFFLINE=1 python -m benchmarks.smollm_check --device mps --output /tmp/smollm-rerun.json
HF_HUB_OFFLINE=1 python -m benchmarks.paged_profile --device mps --output /tmp/paged-profile-rerun.json

# 5. Open-loop arrival-rate sweep & 30 s sustained load
HF_HUB_OFFLINE=1 python -m benchmarks.load --device mps --model distilgpt2 --kv-backend paged --policy continuous --prefix-cache-mib 0 --arrival poisson --rates 4,8,12,16,20,24,28 --duration 5 --trials 2 --cooldown 1 --slo-ttft-ms 250 --slo-tpot-ms 25 --slo-goodput 0.90 --max-rejection-rate 0.05 --output /tmp/load-rerun.json
HF_HUB_OFFLINE=1 python -m benchmarks.load --device mps --model distilgpt2 --kv-backend paged --policy continuous --prefix-cache-mib 0 --arrival poisson --rates 10 --duration 30 --trials 1 --cooldown 0 --slo-ttft-ms 250 --slo-tpot-ms 25 --slo-goodput 0.90 --max-rejection-rate 0.05 --output /tmp/load-sustained-rerun.json

# 6. Independent 2-replica routing (CPU subprocesses)
HF_HUB_OFFLINE=1 python -m benchmarks.routing --replicas 2 --device cpu --rate 3 --duration 6 --trials 2 --asymmetric-bg 3 --output /tmp/routing-rerun.json

# 7. Hugging Face model.generate() reference comparison
HF_HUB_OFFLINE=1 python -m benchmarks.reference --device mps --trials 6 --output /tmp/reference-rerun.json

# 8. Summarize archived artifacts offline & regenerate SVG charts
python -m benchmarks.load --summarize benchmarks/load-m4-mps.json
python -m benchmarks.reference --summarize benchmarks/reference-m4-mps.json
python -m benchmarks.plots
```

## Timing boundaries

- **Kernel/decode benchmarks** (`cache`, `paged`, `paged_profile`, `reference`): Device-synchronized wall time excluding model loading, tokenization, and HTTP.
- **Open-loop serving & routing benchmarks** (`load`, `routing`): Client wall clock from pre-POST to first complete NDJSON line (`ttft_ms`), mean inter-token spacing (`tpot_ms`), and stream close (`e2e_ms`). Includes HTTP, tokenization, queueing, and prefill.
- **Memory figures:** Pool/cache budgets count retained KV tensor bytes only; process `ru_maxrss` reports total RSS including Python, PyTorch, Uvicorn, and client overhead. Neither measures isolated GPU peak memory on unified-memory Apple Silicon.
