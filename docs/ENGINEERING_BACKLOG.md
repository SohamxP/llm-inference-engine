# Engineering backlog

| Order | Milestone | State and entry points |
|---|---|---|
| 1 | Reproducible baseline | Verified dense KV on native MPS. See evidence below. |
| 2 | Paged KV storage | Allocator implemented in engine/paged.py. Decoder integration, prefix eviction and benchmarks pending. |
| 3 | Scheduling | FIFO admission and continuous batching exist in engine/api.py. Token budgets, chunked prefill, fairness and traces remain. |
| 4 | Modern architecture | DistilGPT2 supported. Add a small GQA/RoPE model and reference checks. |
| 5 | GPU optimization | CPU churn profile exists. Profile paged execution before choosing kernels or quantization. CUDA validation pending hardware. |
| 6 | Serving benchmarks | benchmarks/http.py covers loopback bursts. Add arrival-rate, sustained load, goodput and compatible external baselines. |
| 7 | Distributed serving | Implement independent replicas, routing, drain, recovery and failover tests. |
| 8 | Reliability | Bounded queue, cancellation, Prometheus metrics and CI exist. Extend tracing, dashboards, fault tests and SLO reporting. |
| 9 | Public evidence | README contains architecture and benchmark summaries. Add trace-based visuals and case study as evidence becomes available. |

## Baseline evidence

- The server uses dense model-provided KV tensors. engine/prefix.py reuses prompt prefixes. Neither implements a paged attention kernel.
- [60 raw MPS samples](../benchmarks/cache-m4-mps.json) record revision, dtype, runtime versions, hardware and workload. Run with the pinned requirements and a new output path: `python -m benchmarks.cache --device mps --runs 10 --output /tmp/cache-rerun.json`. For 192 input and 32 output tokens, median total latency was 712.72 ms uncached and 158.73 ms cached. TTFT includes prompt prefill and excludes tokenization and HTTP.
- Replaying `python -m benchmarks.public benchmarks/public-2026-12-13.jsonl` reproduced the README public table from nine archived requests. Historical local batch, churn, prefix, CPU and HTTP summaries lack raw trial artifacts.
- Verified 48 Python tests and 3 frontend tests. Regression commands: `HF_HUB_OFFLINE=1 RUN_MODEL_TESTS=1 RUN_HTTP_TESTS=1 python -m pytest -q` and `node --test frontend/tests/*.test.js`. tests/test_decode.py compares both custom greedy paths to Hugging Face on a deterministic tiny GPT-2.

## Paged KV storage

A single worker owns a preallocated tensor pool and logical block tables. Forks share physical blocks. Appending to a shared partial tail copies its valid positions into a free block. An append checks capacity before writing. Releasing a sequence returns each block to the free list when its last reference drops.

The pool reports reserved tensor bytes, free and occupied blocks, references and unused slots in occupied blocks. Dense reads allocate temporary output outside the pool budget. Three CPU tests cover isolation, boundary-aligned forks, exhaustion, retry and release. The full Python regression suite passed all 51 tests.

**Next task:** Integrate the allocator into continuous decoding behind an opt-in backend. Compare token IDs with dense inference through admissions, cancellations and row replacements, then measure materialization costs on CPU and MPS.
