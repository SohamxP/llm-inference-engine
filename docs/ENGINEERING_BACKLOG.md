# Engineering backlog

| Order | Milestone | State and entry points |
|---|---|---|
| 1 | Reproducible baseline | Verified dense KV on native MPS. See evidence below. |
| 2 | Paged KV storage | Verified opt-in continuous decoding, shared-prefix page retention, eviction and copy-on-write on the M4. |
| 3 | Scheduling | Verified KV-aware admission, bounded bypass, token budgets and four scheduling policies under mixed arrivals. |
| 4 | Modern architecture | Opt-in SmolLM2-135M serving verified on CPU and MPS with both KV backends and scheduling modes. |
| 5 | GPU optimization | M4 paged profile and grouped single-token decode verified. Hardware-dependent CUDA/Triton work deferred until NVIDIA hardware is available (uncommitted prep in `benchmarks/paged_profile.py` and `tests/test_smollm.py` preserved). |
| 6 | Serving benchmarks (Priority 1) | Verified open-loop arrival-rate, sustained-load, saturation and SLO goodput benchmarks (`benchmarks/load.py`) on native M4 MPS. See evidence below. |
| 7 | Distributed replicas & routing (Priority 2) | Verified independent Uvicorn replicas (`engine/replicas.py`), load-aware HTTP router (`engine/router.py`), tests (`tests/test_router.py`), and paired CPU benchmark (`benchmarks/routing.py`). |
| 8 | Drain, failover & fault injection (Priority 3) | Verified graceful draining (`engine/api.py`, `engine/router.py`), pre-first-token failover, cooldown/recovery thresholds, mid-stream fault handling, and `tests/test_resilience.py`. |
| 9 | Tracing & observability (Priority 4) | Verified zero-dependency W3C `traceparent` propagation, bounded span buffer (`engine/tracing.py`), `/traces` endpoints, router latency histograms, `monitoring/slo-alerts.yml`, and `tests/test_tracing.py`. |
| 10 | External reference benchmarks (Priority 5) | Verified apples-to-apples Hugging Face `model.generate()` reference vs engine dense/paged on M4 MPS (`benchmarks/reference.py`, `benchmarks/reference-m4-mps.json`). vLLM/SGLang/MLX/llama.cpp not installed locally. |
| 11 | Architecture visuals & case study (Priority 6) | Verified `docs/CASE_STUDY.md`, `docs/REPRODUCIBILITY.md`, `benchmarks/plots.py`, and generated SVGs (`docs/goodput-curve.svg`, `docs/reference-comparison.svg`, `docs/routing-comparison.svg`). |

## Baseline evidence

- The server uses dense model-provided KV tensors. engine/prefix.py reuses prompt prefixes. Neither implements a paged attention kernel.
- [60 raw MPS samples](../benchmarks/cache-m4-mps.json) record revision, dtype, runtime versions, hardware and workload. Run with the pinned requirements and a new output path: `python -m benchmarks.cache --device mps --runs 10 --output /tmp/cache-rerun.json`. For 192 input and 32 output tokens, median total latency was 712.72 ms uncached and 158.73 ms cached. TTFT includes prompt prefill and excludes tokenization and HTTP.
- Replaying `python -m benchmarks.public benchmarks/public-2026-12-13.jsonl` reproduced the README public table from nine archived requests. Historical local batch, churn, prefix, CPU and HTTP summaries lack raw trial artifacts.
- Verified 48 Python tests and 3 frontend tests. Regression commands: `HF_HUB_OFFLINE=1 RUN_MODEL_TESTS=1 RUN_HTTP_TESTS=1 python -m pytest -q` and `node --test frontend/tests/*.test.js`. tests/test_decode.py compares both custom greedy paths to Hugging Face on a deterministic tiny GPT-2.

## Paged KV storage

A single worker owns a preallocated tensor pool and logical block tables. Forks share physical blocks. Appending to a shared partial tail copies its valid positions into a free block. An append checks capacity before writing. Releasing a sequence returns each block to the free list when its last reference drops.

The pool reports reserved tensor bytes, free and occupied blocks, references and unused slots in occupied blocks. Dense reads allocate temporary output outside the pool budget. Three CPU tests cover isolation, boundary-aligned forks, exhaustion, retry and release. The full Python regression suite passed all 51 tests.

The `KV_BACKEND=paged` server path in engine/continuous.py gathers active pages for each GPT-2 decode and stores only appended positions. All 54 Python regression tests passed, including actual scheduler cancellation/refill and concurrent HTTP token equivalence. The [CPU](../benchmarks/paged-m4-cpu.json) and [MPS](../benchmarks/paged-m4-mps.json) churn trials matched dense output. Paged median total latency was 686 ms on CPU and 442 ms on MPS versus 616 and 384 ms dense. The [benchmark protocol](../README.md#experimental-paged-kv-storage) describes sampling and gather timing.

Paged prefix entries now hold reference-counted block tables in the scheduler-owned pool. Eviction releases the entry under prefix-budget or active-allocation pressure. The full Python suite passed 56 tests, including cross-group hits, cancellation/refill, live references under eviction and token equivalence. A four-row allocator workload occupied 4 of 20 pages after forking and 8 after divergent writes. [Protocol and raw CPU/MPS samples](../README.md#shared-pages-and-copy-on-write).

## Scheduling

`engine/chunked.py` implements decode-first turns and bounded prefill across active requests. The existing continuous batcher remains the default. The [mixed-burst protocol and results](../README.md#token-budget-scheduling) include reproducible commands and raw turn traces. The full offline model and HTTP suite passed 60 tests, including cancellation mid-prefill and cross-request prefix reuse with both KV backends.

KV reservations account for padding or page rounding, with a two-admission bypass limit for a blocked waiter. [Mixed-arrival protocol and results](../README.md#kv-capacity-and-waiting-request-fairness) compare all four policies, including overload and cancellation. Continuous completed 156 of 176 offered requests across four trials. Twelve were rejected and eight cancelled. All 66 Python regression tests passed.

## Modern architecture

`engine/smollm.py` loads pinned pretrained weights and implements grouped-query attention and rotary positions with compact cached KV heads. The [validation protocol and raw results](../README.md#smollm2-decoder-validation) cover real checkpoint logits and greedy predictions on CPU and MPS. A tiny offline Llama fixture checks multi-token cache updates, left padding and the context boundary. Full regression suite: 67 passed.

[Serving configuration and verification](../README.md#serve-smollm2-135m) cover model selection, GQA pool geometry and request turnover. SmolLM2 defaults to 2048 KV slots (90 MiB paged). All four CPU integration cases and the full 71-test native regression suite passed. CUDA remains unverified.

## GPU optimization

The [M4 profile and paired trials](../README.md#m4-paged-decode-profile) cover page reads, padding, KV expansion, appends and host synchronization during row turnover. Grouping single-position queries reduced expansion calls from 1980 to 600 and median workload time from 1084.6 to 980.4 ms across six trials per mode. All output IDs matched and all 71 regression tests passed. The timing comparison covers one local workload.

## Open-loop serving benchmarks

`benchmarks/load.py` implements Poisson and deterministic open-loop arrivals, per-request client telemetry (TTFT, TPOT, ITL, E2E, queue lag), exact greedy output verification, Prometheus counter deltas, SLO goodput over all offered requests (counting rejections, errors and timeouts as failures), empirical saturation estimation and offline summarization (`--summarize`). Five unit and loopback tests live in `tests/test_load.py`.

The [M4 MPS arrival-rate sweep](../benchmarks/load-m4-mps.json) (1,147 offered, 945 completed with exact greedy match, 202 HTTP 503 rejections, 0 errors/timeouts, peak RSS 511.4 MiB) passed up to 12 req/s (10.90 goodput rps, 97.4% attainment, TTFT p95 186.9 ms, TPOT p95 20.8 ms). Raw throughput peaked at 19.50 rps (389.6 out tok/s) at 20 req/s before 503 saturation at 24–28 req/s; TPOT p95 remained 19.3–20.8 ms across all rates. The [30 s sustained run at 10 req/s](../benchmarks/load-sustained-m4-mps.json) (327 offered/completed, 0 rejected/errors/timeouts, peak RSS 394.8 MiB) achieved 10.23 goodput rps (93.9% attainment) with no half-to-half latency drift. [Protocol and limitations](../README.md#open-loop-arrival-rate-and-goodput-benchmarks).

## Independent replicas and load-aware routing

`engine/router.py` provides `round_robin`, `least_inflight`, `least_load` (`max(inflight, active + queued)`), and `p2c` routing across independent HTTP replicas with active `/health` polling, unhealthy replica exclusion/recovery, streaming NDJSON relay, disconnect cleanup, `X-Replica-Id` headers, `/replicas`, and bounded-label Prometheus metrics. `engine/replicas.py` launches independent Uvicorn subprocesses (`ENGINE_DEVICE` added to `engine/decode.py`). Three unit/loopback tests live in `tests/test_router.py`.

The [paired 2-replica CPU benchmark](../benchmarks/routing-m4-cpu.json) (76/76 greedy-verified foreground requests across two counter-balanced trials, 3 direct `96:48` background requests on `replica-0`) showed `least_load` shifted dispatch from `20/18` (`round_robin`) to `16/22`, with median TTFT p95 `42.97` ms (trials `42.29 / 43.65`) vs `158.12` ms (`273.77 / 42.46`) and median E2E p95 `177.32` vs `288.00` ms. [Protocol and limitations](../README.md#independent-replicas-and-load-aware-routing).

## Drain, failover and fault injection

`engine/api.py` adds `Scheduler.start_drain()`, `Scheduler.drain(timeout_s)`, `POST /drain`, optional `DRAIN_TIMEOUT_S` shutdown draining, and HTTP 503 draining responses on `GET /health` and new `POST /generate` calls (with `Connection: close`) while existing jobs finish. `engine/router.py` adds `POST /replicas/{replica_id}/drain`, bounded pre-first-token failover (`ROUTER_MAX_FAILOVERS`, `X-Failover-Count`, `llm_router_failovers_total`), `llm_router_replica_draining`, anti-flapping cooldown and consecutive-success recovery (`ROUTER_COOLDOWN_S`, `ROUTER_RECOVERY_THRESHOLD`), and safe mid-stream error termination without duplicate tokens. Verified by `tests/test_resilience.py`, including abrupt `SIGTERM` kill failover against a real 2-replica DistilGPT2 CPU cluster.

## Distributed tracing and observability

`engine/tracing.py` implements zero-dependency W3C `traceparent` propagation and a thread-safe bounded span ring buffer (`TRACE_MAX_SPANS`, optional `TRACE_JSONL_PATH`). `engine/router.py` and `engine/api.py` correlate parent-child `router.generate` → `replica.generate` spans (recording `queue_ms`, `ttft_ms`, `output_tokens`, `replica`, `failovers`, `outcome` with zero prompt/PII data), echo `traceparent` / `X-Trace-Id`, and expose `GET /traces`. Router exports `llm_router_ttft_seconds` and `llm_router_request_seconds` histograms. `monitoring/slo-alerts.yml` defines Prometheus SLO recording and alert rules linked from `monitoring/prometheus.yml`. Verified by `tests/test_tracing.py`.

## External reference benchmarks

`benchmarks/reference.py` compares `engine_dense` and `engine_paged` (`ContinuousBatch`) against Hugging Face `model.generate()` on identical weights (`distilgpt2` `2290a626`), float32, MPS, prompts, and greedy decoding (`6` counter-balanced trials/mode). In [benchmarks/reference-m4-mps.json](../benchmarks/reference-m4-mps.json), all engine outputs matched HF single-request references; synchronous `hf_generate` led at `batch=1` (`115.11` vs `161.76/173.53` ms on `16x32`), while on `mixed_batch4` `engine_dense` matched total throughput (`418.71` vs `427.45` out tok/s) with lower median per-request latency (`235.61` vs `243.74` ms) and `engine_paged` reached `357.23` out tok/s. `vllm`, `sglang`, `mlx_lm`, and `llama_cpp` are unavailable in this environment and recorded as untested. [Protocol and limitations](../README.md#external-reference-benchmarks).

## Architecture visuals, case study and reproducibility

`benchmarks/plots.py` generates three self-contained SVG charts deterministically from archived raw JSON artifacts (`docs/goodput-curve.svg`, `docs/reference-comparison.svg`, `docs/routing-comparison.svg`) with zero plotting dependencies. `docs/CASE_STUDY.md` documents architecture and distributed-trace sequence diagrams (Mermaid), evidence-linked results, trade-offs, and disclosed limitations. `docs/REPRODUCIBILITY.md` consolidates pinned revisions, backend verification status, test commands, benchmark reproduction steps, and timing boundaries.

## Decisions and next task

**Decision (2026-12-21):** Hardware-dependent CUDA/Triton profiling and kernel work are deferred until NVIDIA hardware is available. The uncommitted CUDA prep edits in `benchmarks/paged_profile.py` and `tests/test_smollm.py` are preserved as-is.

**Backend follow-up:** All prioritized non-CUDA milestones (Priorities 1–6) are complete and verified. When NVIDIA hardware is available, resume Milestone 5 CUDA/Triton profiling and correctness validation using the preserved edits in `benchmarks/paged_profile.py` and `tests/test_smollm.py`.

## Frontend engineering showcase

- [x] 1. Product design and frontend foundation. On `feat/engineering-showcase`, retained Vue 3, Frappe UI, Inter, the Frappe Tailwind preset and Vue Router. Hash routes work with the existing static mount. Documentation and the request lifecycle overview are readable when the inference API is disconnected, with external references linked separately.
- [x] 2. Interactive playground. Verified the streaming lifecycle, stopping, client metric boundaries and tab-local history against the generation API.
- [x] 3. Scheduler visualizer. Replay archived admission turns and allocator snapshots, explore simulated routing failures, and refresh public aggregate telemetry.
- [x] 4. Performance Lab. Drive comparisons and selectors from archived artifacts and identify unmatched workloads.
- [x] 5. Architecture Explorer and case study. Connect the interactive serving path to source, evidence and reproducibility instructions.
- [x] 6. Release audit. Check accessibility, interaction states, regressions, evidence, deployment compatibility and screenshots.

**Milestone 1 evidence (2026-12-22).** Production Vite build passed. All three frontend stream tests passed. Headless Chrome navigated all six views at 320, 768 and 1280 px without document overflow, verified the disconnected Generate control and confirmed the dark theme survived reload. The browser check used the built assets and an unavailable API. Live inference validation belongs to milestone 2.

**Milestone 2 evidence (2026-12-22).** Production build and five frontend tests passed, including interrupted and invalid streams. Headless Chrome against a local public-mode DistilGPT2 CPU server received four output tokens, populated all five browser measurements, restored a run, stopped a longer stream with partial output intact, and verified that reload cleared history. Python reported a semaphore cleanup warning at shutdown. The public stream supplies cumulative text and one ID per token. Input counts and server timings are unavailable. Connection probes time out after 15 seconds and generation after 90 seconds.

**Milestone 3 evidence.** The scheduler view loads both archived MPS artifacts on demand. The admission replay covers four policies, four trials and all 44 request records in each trial. It labels turn work and final outcomes separately. The allocator shows physical occupancy before and after divergent writes. Router incidents are local illustrations. The refresh control reuses the existing public engine, health and cache reads. Production build and five frontend tests passed. A Chrome check exercised turn stepping, policy/trial/request selection, a cancelled request, allocator modes, routing and a fixture-backed snapshot at desktop/tablet/mobile widths. No production resources were used.

**Milestone 4 evidence.** Nine on-demand JSON assets match their committed archives byte for byte. The lab shows cache trials, policy completion counts and latency, dense/paged churn on CPU and MPS, GQA, reference generation, load/sustained distributions and routing. Prefix TTFT and historical batch throughput have README summaries only. Production build and all 14 frontend tests passed, including checks against archived reference medians and sweep goodput. Chrome exercised selectors and checked layouts at 320, 768 and 1280 px. No inference benchmarks were rerun.

**Milestone 5 evidence.** Architecture Explorer connects the direct and routed request paths to implementation files, archived comparisons and monitoring rules. The case study clarifies what client timing can establish about queueing. The production build and 14 frontend tests passed. Chrome exercised all six stage controls by keyboard at 320, 768 and 1280 px, switched topologies and followed the Performance Lab link. All 19 pinned source, documentation and evidence paths resolve in the local release commit.

**Milestone 6 evidence (2026-12-22).** Added ESLint (`frontend/eslint.config.js`), `vue-tsc` typechecking (`frontend/tsconfig.json`, `frontend/frappe-ui.d.ts`), and CI gates in `.github/workflows/checks.yml`. Tightened WCAG contrast tokens in `frontend/src/style.css`, `frontend/src/Scheduler.vue`, `frontend/src/Benchmarks.vue`, and `frontend/src/App.vue` (solid gray primary buttons, `-7`/`-8` ink accents verified in both light and dark CSS themes). Hid `/drain`, `/traces`, `/replicas`, and `/replicas/{replica_id}/drain` from OpenAPI schemas in public mode (`engine/api.py`, `engine/router.py`, verified by `tests/test_tracing.py`). Updated `README.md` showcase table and captured five local release screenshots (`docs/playground.png`, `docs/benchmarks.png`, `docs/scheduler.png`, `docs/architecture.png`, `docs/documentation.png`). Verified: `npm --prefix frontend run lint` (pass), `npm --prefix frontend run typecheck` (pass), `npm --prefix frontend run build` (pass), `node --test frontend/tests/*.test.js` (14/14 pass), `HF_HUB_OFFLINE=1 RUN_MODEL_TESTS=1 RUN_HTTP_TESTS=1 .venv/bin/python -m pytest -q` (83 passed, 4 skipped), `package-lock.json` sync, Docker/ignore globs, pinned `7ca3c61` GitHub targets, and local Markdown links (0 broken). Headless Chrome verified all 7 hash routes at 320, 768 and 1280 px with 0 overflow, 0 unlabeled buttons, 0 JS exceptions, dark/light reload persistence, disabled Generate while disconnected, Performance Lab archive loading, Scheduler turn stepping, and Architecture topology switching. The two `<a href>` hits flagged under `#/performance` were collapsed inside `<details>` (`innerText` empty until expanded).

**Next task.** Confirm and commit Milestone 6 changes, then proceed to release/deployment review when authorized. Hardware-dependent CUDA/Triton profiling remains deferred until NVIDIA hardware is available.
