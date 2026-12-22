# Engineering Case Study: LLM Inference Engine on Apple M4

An end-to-end serving stack built on PyTorch and Hugging Face weights—covering KV caching, paged block storage, KV-aware continuous/chunked scheduling, grouped-query attention (SmolLM2-135M), open-loop SLO goodput benchmarking, multi-replica load-aware routing, graceful draining/failover, and W3C distributed tracing.

All measurements below come from archived raw JSON/JSONL artifacts on an Apple M4 MacBook Air (16 GB unified memory, 10-core GPU, passive cooling). See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for exact commands and backend limits.

Open **Architecture** in the Playground to follow a request through a single replica or a routed cluster. Select a stage to inspect its implementation and measurements. **Scheduler** replays recorded worker turns and **Performance Lab** compares archived trials.

## System Architecture

```mermaid
flowchart LR
    C["Client / Load Generator<br/>(benchmarks/load.py)"] -->|"POST /generate + traceparent"| R["Load-Aware Router<br/>(engine/router.py)"]
    R -->|"least_load / p2c / round_robin<br/>child traceparent + failover"| A["Replica 0<br/>(engine/api.py)"]
    R -->|"GET /health polling<br/>POST /drain"| B["Replica 1<br/>(engine/api.py)"]

    subgraph Replica ["Independent Replica Process"]
        S["Scheduler<br/>(continuous / chunked / fixed / serial)"]
        K["KV Storage<br/>(Dense or PagedKVPool + PrefixCache)"]
        M["PyTorch Model<br/>(DistilGPT2 / SmolLM2-135M)"]
        S --> K --> M
    end

    A -.-> Replica
    R -->|"GET /metrics, /traces"| O["Prometheus + SLO Alerts<br/>(monitoring/slo-alerts.yml)"]
    A -->|"GET /metrics, /traces"| O
```

## Request Lifecycle and Distributed Trace Correlation

```mermaid
sequenceDiagram
    participant Client
    participant Router as Router (engine/router.py)
    participant R0 as Replica 0 (engine/api.py)
    participant R1 as Replica 1 (engine/api.py)

    Client->>Router: POST /generate (traceparent)
    Router->>Router: Start router.generate span, pick least_load
    Router->>R0: POST /generate (child traceparent)
    R0-->>Router: HTTP 503 Server draining
    Router->>Router: Mark R0 draining, failover (<= max_failovers)
    Router->>R1: POST /generate (child traceparent)
    R1-->>Router: 200 NDJSON tokens + X-Trace-Id
    Router-->>Client: Stream tokens (X-Replica-Id: replica-1, X-Failover-Count: 1)
    Note over Router,R1: GET /traces?trace_id=... links router.generate -> replica.generate (no prompts/PII)
```

## Evidence Summary

| Area | Workload / Setup | Result | Artifact |
|:---|:---|:---|:---|
| KV cache reuse | `distilgpt2` MPS, 192 in / 32 out, 10 runs | Total median `712.72` → `158.73` ms | [cache-m4-mps.json](../benchmarks/cache-m4-mps.json) |
| Paged KV storage | Churn workload (CPU / MPS) | Exact output match; `442` vs `384` ms dense (MPS) | [paged-m4-mps.json](../benchmarks/paged-m4-mps.json) |
| Shared pages & CoW | 4-row allocator workload | `4/20` pages occupied after fork, `8/20` after divergent writes | [paged-sharing-m4-mps.json](../benchmarks/paged-sharing-m4-mps.json) |
| GQA decode optimization | SmolLM2-135M M4 paged turnover, 6 trials/mode | KV head expansions `1980` → `600`; median `1084.6` → `980.4` ms | [paged-gqa-m4-mps.json](../benchmarks/paged-gqa-m4-mps.json) |
| Open-loop goodput | Poisson sweep 4–28 req/s, 2 trials × 5 s, MPS | Max passing `12` req/s (`10.90` goodput rps); peak raw `19.50` rps at `20` req/s | [load-m4-mps.json](../benchmarks/load-m4-mps.json) |
| Sustained load | `10` req/s Poisson for 30 s, MPS | `327/327` completed, `10.23` goodput rps (`93.9%` attainment), `0` rejections | [load-sustained-m4-mps.json](../benchmarks/load-sustained-m4-mps.json) |
| Multi-replica routing | 2 independent CPU subprocesses, asymmetric bg load | `least_load` shifted dispatch `16/22` vs `20/18`; TTFT p95 `42.97` vs `158.12` ms | [routing-m4-cpu.json](../benchmarks/routing-m4-cpu.json) |
| HF reference comparison | `distilgpt2` MPS, 6 trials/mode vs `model.generate()` | `batch=1`: HF `115.1` vs `161.8/173.5` ms; `mixed_batch4`: dense `418.7` vs HF `427.5` tok/s | [reference-m4-mps.json](../benchmarks/reference-m4-mps.json) |

## Visualizations (Generated from Raw JSON)

Run `python -m benchmarks.plots` to regenerate all three SVGs deterministically from `benchmarks/*.json`.

![Open-loop arrival-rate sweep showing throughput vs SLO goodput and tail latency](goodput-curve.svg)

![Hugging Face model.generate() vs engine dense and paged continuous decoding](reference-comparison.svg)

![2-replica routing comparison of round_robin vs least_load under asymmetric contention](routing-comparison.svg)

## Key Engineering Lessons and Trade-offs

1. **Queueing under load.** At 12 offered requests/s, median trial goodput reached 10.90 requests/s. At 16 offered, goodput fell to 5.60 and p95 TTFT rose from 186.9 to 745.6 ms. Across the sweep, median trial p95 TPOT stayed between 19.3 and 20.8 ms. That pattern points to time spent before the first token. The client timer includes queueing, tokenization, HTTP and prefill, so this measurement alone cannot isolate queueing delay. [Raw load sweep](../benchmarks/load-m4-mps.json).
2. **Per-token streaming overhead vs static batching:** Against Hugging Face's synchronous `model.generate()`, single-request `hf_generate` is ~1.4–1.6× faster because our engine synchronizes every token to support streaming, cancellation, and dynamic slot refilling. On `mixed_batch4` (`6:32`, `32:24`, `96:16`, `16:32`), `engine_dense` matched total throughput (`418.71` vs `427.45` out tok/s) with *lower* median per-request completion (`235.61` vs `243.74` ms) because shorter rows exit early.
3. **Paged KV without a custom kernel:** Gathering non-contiguous blocks in pure PyTorch trades ~15% median throughput (`357.23` vs `418.71` out tok/s on `mixed_batch4`) for bounded pool allocation, prefix sharing, and copy-on-write safety. Grouping single-position GQA queries removed 1,380 redundant head expansions on SmolLM2-135M (~9.6% speedup on turnover).
4. **Load-aware routing & safe failover:** Using `max(inflight, active + queued)` prevents double counting router-dispatched requests while immediately steering around direct contention observed via `/health`. Bounding retries strictly *before* the first streamed token prevents duplicate output tokens during mid-stream crashes.

## Disclosed Limitations

- **Single passively cooled laptop:** Thermal headroom on the M4 MacBook Air introduces mild trial-to-trial variance (visible on trial-2 reverse-order load sweeps).
- **Default loopback mode shares one event loop:** `benchmarks/load.py` runs client and server in one process by default (pass `--server-url` for process isolation, as `benchmarks/routing.py` does with independent Uvicorn subprocesses).
- **Hardware-dependent work deferred:** NVIDIA CUDA/Triton validation and specialized paged attention kernels remain pending CUDA hardware. External engines (`vllm`, `sglang`, `mlx_lm`, `llama_cpp`) are not installed locally and are not estimated or claimed.
