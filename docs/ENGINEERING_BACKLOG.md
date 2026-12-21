# Engineering backlog

| Order | Milestone | State and entry points |
|---|---|---|
| 1 | Reproducible baseline | Verified dense KV on native MPS. See evidence below. |
| 2 | Paged KV storage | Verified opt-in continuous decoding, shared-prefix page retention, eviction and copy-on-write on the M4. |
| 3 | Scheduling | Verified KV-aware admission, bounded bypass, token budgets and four scheduling policies under mixed arrivals. |
| 4 | Modern architecture | Opt-in SmolLM2-135M serving verified on CPU and MPS with both KV backends and scheduling modes. |
| 5 | GPU optimization | M4 paged profile and grouped single-token decode verified. CUDA validation pending hardware. |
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

**Next task:** Prepare a reproducible CUDA profile and conditional correctness checks for compact GQA decode against the expanded reference. Record backend and memory measurements when NVIDIA hardware is available. Use hardware evidence to decide whether a specialized kernel merits implementation.
