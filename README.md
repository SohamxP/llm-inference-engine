# LLM inference engine

[Open the live demo](https://inference.sohampanchal.dev/) · [API docs](https://inference.sohampanchal.dev/docs) · [Public measurements](#preliminary-public-http-measurements)

A text completion server that batches requests between tokens, reuses attention keys and values, and streams results over HTTP. The generation loop runs in PyTorch on Apple Silicon or CPU. DistilGPT2 is the default. The server also supports the pinned SmolLM2-135M decoder.

[Run locally](#run-locally) · [Docker](#docker-on-cpu) · [Architecture](#architecture) · [Benchmarks](#reproduce-measurements) · [Tests](#verify-the-build)

![Inference Lab showing a completed prompt and per-request timings](docs/playground.png)

## Local measurements

On an M4 MacBook Air using MPS and float32 DistilGPT2, the biggest gains depended on the workload.

| Change | Workload | Before | After |
|---|---|---:|---:|
| [Reuse KV tensors](#reproduce-measurements) | Median time to generate 32 tokens after a 192-token prompt | 713 ms | 159 ms |
| [Batch four prompts](#reproduce-measurements) | Median aggregate generation throughput | 201 tok/s | 603 tok/s |
| [Refill slots between tokens](#continuous-batching) | Median request completion in a mixed burst of eight | 371 ms | 134 ms |

These measurements exclude HTTP. The [loopback benchmark](#loopback-http-measurements) includes queueing and network delivery. DistilGPT2 predicts continuations and may repeat itself or produce inaccurate text.

## Public demo

The HTTPS domain routes to a Google Cloud Run service in us-central1. One container serves the Vite build, FastAPI and one Uvicorn worker. The Docker build downloads the tokenizer and pretrained weights into the image. Runtime model loading uses the offline cache. The service listens on Cloud Run's `PORT`, defaulting to 8000 locally.

The intended deployment is request-based CPU allocation, two vCPUs, 2 GiB RAM and zero to one instance. Verify these provider settings separately. In December 2026 the live API reported CPU, 81,912,576 parameters, a 1,024-token context and zero prefix cache budget. The numbers below describe the deployed service before the local review changes.

| Route | Purpose |
|---|---|
| `POST /generate` | Stream one completion as newline-delimited JSON |
| `GET /health` | Active and waiting counts |
| `GET /engine` | Model, parameter count, device and context |
| `GET /cache` | Aggregate prefix usage, hits and evictions |
| `GET /metrics` | Prometheus counters, gauges and histograms |
| `GET /docs`, `GET /openapi.json` | Interactive API and schema |

**Public mode in this checkout.** Set `PUBLIC_DEMO=1` and `PREFIX_CACHE_MIB=0`. The scheduler forces cross-request prefix storage off and limits PyTorch to two CPU threads. The KV cache for active requests remains enabled. Each process allows 24 generation attempts per rolling 60 seconds across all clients. Both streaming formats use this gate before tokenization. Context and queue rejections can consume quota. Headers never select a different bucket. The browser load test is local only. There is no separate inference path for benchmarks.

- HTTP 413 means the body exceeds 64 KiB. HTTP 422 covers schema or context violations. HTTP 429 includes a Retry-After delay in seconds. HTTP 503 indicates capacity pressure. Clients must also handle an error event after HTTP 200.
- The shared quota resets on restart and is independent per worker or revision. One visitor can exhaust it. It cannot cap spending, stop all traffic or guarantee capacity. Status, static assets and schema requests are outside the generation quota.
- The demo is unauthenticated. Avoid private input. History lives in tab memory. Idle periods may add startup latency, including before the page loads. Cloud and browser buffering can change when tokens become visible.
- On a local Docker run limited to two CPUs and 2 GiB, four simultaneous 896-token inputs each generated 128 tokens. The container memory high-water mark was 1,098 MiB, including the test client. The scheduler returned to idle with zero retained prefix bytes. This single check does not establish a production memory ceiling.

### Preliminary public HTTP measurements

**December 13, 2026.** Nine sequential HTTPS requests from one client. Each cell shows median / nearest-rank p95. With three observations per case, p95 is simply the largest observation. Higher throughput percentiles describe faster runs. These samples cannot establish sustained capacity or tail reliability.

| Prompt / output tokens | n | First token ms | End-to-end ms | Overall tok/s | Post-first-token tok/s |
|---|---:|---:|---:|---:|---:|
| 6 / 8 | 3 | 124.51 / 171.36 | 581.58 / 593.54 | 13.76 / 15.48 | 17.18 / 17.51 |
| 6 / 32 | 3 | 118.43 / 124.49 | 1956.30 / 2017.70 | 16.36 / 16.64 | 16.88 / 17.15 |
| 96 / 16 | 3 | 320.04 / 338.49 | 1227.28 / 1243.27 | 13.04 / 13.99 | 16.59 / 17.33 |

The [client](benchmarks/public.py) rotates the three cases three times, waiting two seconds between responses and the next request. It uses the default token stream, temperature 0.8 and seed 42. The longer prompt repeats the six-token input 16 times. Final text hashes matched within each case. Both lengths change in the third case, so it does not isolate prompt cost.

First-token time ends at the first complete JSON line. Total time runs through response close. Overall rate divides output tokens by total seconds. The decode proxy divides the remaining tokens by seconds between first and last events, omitting spans under 10 ms. This includes client and network effects. No server trace or startup logs were available to attribute a slow response to cold start.

Summarize the [saved samples](benchmarks/public-2026-12-13.jsonl) offline first. The optional live command consumes shared quota. Run it once only with permission, and stop on errors.

```sh
python -m benchmarks.public benchmarks/public-2026-12-13.jsonl
# Optional live measurement, nine requests at most
python -m benchmarks.public --run > /tmp/inference-sample.jsonl
python -m benchmarks.public /tmp/inference-sample.jsonl
```

## Inference Lab

FastAPI serves the Vue 3 and Frappe UI showcase alongside Swagger. After starting the server, open a view directly.

| View | What to explore |
|---|---|
| [Playground](http://localhost:8000/#/playground) | Generate or stop a completion. Inspect browser-observed TTFT, TPOT, end-to-end latency and output rate. Run history holds the last 50 successful completions in tab memory until reload. |
| [Performance Lab](http://localhost:8000/#/performance) | Select an experiment and workload, inspect timing boundaries and trial ranges, and download the archived observations. Local servers also support a small live burst. |
| [Scheduler](http://localhost:8000/#/scheduler) | Step through recorded admission and cache activity, compare replica scenarios, or refresh the public aggregate snapshot. Routing scenarios are simulated. |
| [Architecture](http://localhost:8000/#/architecture) | Follow a direct or routed request. Each stage links to its implementation and evidence. |
| [Documentation](http://localhost:8000/#/documentation) | Open the API contract, engineering case study and reproduction instructions. |

Generate also accepts Cmd/Ctrl + Enter. The public demo reserves its shared quota for individual requests. Archive exploration works when the inference API is disconnected and the static assets are available.

Local release screenshots: [Performance Lab](docs/benchmarks.png) · [Scheduler](docs/scheduler.png) · [Architecture](docs/architecture.png) · [Documentation](docs/documentation.png).

## Run locally

Use Python 3.12 and Node.js 22.12 or newer. The first model load downloads weights from Hugging Face. Native macOS uses MPS when available, with CPU as the default on other hosts.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn engine.api:app --limit-concurrency 64
```

Open [the playground](http://localhost:8000/). For frontend development, keep FastAPI on port 8000 and run `npm --prefix frontend run dev` in a second terminal. Vite proxies API calls to FastAPI. To run only the API, skip the npm commands.

To check readiness and stream a completion from another terminal, run

```sh
curl http://127.0.0.1:8000/health
curl -N http://127.0.0.1:8000/generate -H 'Content-Type: application/json' \
  -d '{"prompt":"The future of artificial intelligence is","max_new_tokens":32,"temperature":0}'
```

Each newline-delimited JSON event includes a token ID. The playground requests `POST /generate?stream_text=true` for cumulative decoded text on each event. Replace the displayed text with each snapshot. The default API returns text only on the final event. The last event gives the completion text without the prompt or special tokens and a finish reason of `length` or `eos`. Decoding the full completion preserves characters split across tokens. Check for an `error` event if generation fails after streaming begins. Zero temperature selects greedy decoding. Positive values up to 2 sample from scaled logits.

## Verify the build

Run these commands from the repository root with the virtual environment active. Tests start and stop their own server on a temporary loopback port.

```sh
python -m pytest -q
RUN_HTTP_TESTS=1 RUN_MODEL_TESTS=1 python -m pytest -q
npm --prefix frontend run lint
npm --prefix frontend run typecheck
node --test frontend/tests/*.test.js
npm --prefix frontend run build
```

The first command runs offline with a randomly initialized tiny GPT-2 and simulated requests. [CI](.github/workflows/checks.yml) builds the frontend and also runs the loopback tests that use simulated model outputs. The second adds DistilGPT2 and real HTTP connections. The Node tests check error messages and stream parsing without a browser. For a quick end-to-end check, append `tests/test_http.py::test_live_server` to the second command. It compares eight concurrent streams with a single-request reference, checks token counts in Prometheus and verifies that the scheduler returns to idle.

## Replay a sampled completion

Pass an integer `seed` from 0 through 4294967295 with a positive temperature. For example, run this command twice and compare the streamed token IDs.

```sh
curl -N http://127.0.0.1:8000/generate -H 'Content-Type: application/json' \
  -d '{"prompt":"The future of artificial intelligence is","temperature":0.8,"seed":42,"max_new_tokens":16}'
```

Each seeded request owns a PyTorch random generator on the model device. It follows the request as rows enter and leave the batch. Other requests cannot consume its random draws. Omitting the seed or passing `null` uses the default generator. Temperature zero always uses greedy decoding.

Replay is best effort. Keep the model, prompt, settings, device and library versions fixed. Numerical differences across batch shapes or hardware can change token probabilities and subsequent output. A batch containing seeded sampling selects tokens per row, which can add overhead. The model forward pass stays batched.

## Architecture

```mermaid
flowchart TD
    Client["Vue playground or HTTP client"] -->|POST /generate| API["FastAPI validation and tokenization"]
    API --> Queue["FIFO queue · 16 waiting"]
    Queue --> Batch["Continuous batching · 4 active"]
    Batch -->|New prompts| Prefill["Prefill uncached suffix"]
    Prefix["Bounded prefix cache"] <--> Prefill
    Prefill --> Model["DistilGPT2 · MPS or CPU"]
    Batch -->|Surviving rows| Decode["One-token decode with KV cache"]
    Decode --> Model
    Model --> Pick["Greedy selection or sampling"]
    Pick -->|NDJSON token event| Client
    Pick -->|Unfinished requests| Batch
```

Follow a request through [admission and streaming](engine/api.py), [batch updates](engine/continuous.py), [prefix reuse](engine/prefix.py) and [token selection](engine/decode.py). The [learning scripts](learning/) build up from tensors to a small GPT and an uncached reference implementation.

## Scheduling and limits

One process loads one model. By default a FIFO queue holds 16 waiting requests. An idle worker waits 5 ms after taking the first request, then takes up to three more and runs inference off the event loop. Between tokens it admits waiting requests into free slots. The health endpoint reports active and queued counts. A full queue returns HTTP 503. FastAPI caps request bodies at 64 KiB before JSON parsing. Larger bodies return HTTP 413, including chunked uploads. The byte count includes JSON escaping, whitespace and all fields.

Prompts allow 1–4096 characters. Each request reserves its own output budget of 1–128 tokens. The prompt token count plus `max_new_tokens` must fit the 1,024-token context. A request for one token can use 1,023 prompt tokens, the default 32 allows 992, and 128 allows 896. Invalid lengths return HTTP 422 before queue admission.

Left padding aligns the last real token in each prompt. Attention masks hide padding and cumulative masks assign positions starting at zero. After prefill, each step sends one new token per row with the previous cache. When rows finish or disconnect, the worker selects the remaining cache rows and trims shared left padding. It prefills arrivals separately, then left-pads and combines the two KV caches for the next step. Copying cache tensors and prefilling long arrivals can delay active streams. Use the default mode only on trusted local networks.

## Token-budget scheduling

Set `SCHED_TOKEN_BUDGET` to a positive number of model input tokens per worker turn to enable chunked prefill. Zero selects the default continuous batcher. The worker admits up to the smaller of four rows and the token budget. Each decoding row gets one token first. Prefilling rows split the remaining budget, passing unused allowance to later rows. Each admitted row advances every turn. Cached prefix positions consume no forward-token allowance. The existing context, queue and prefix-memory limits apply independently.

Each chunked row keeps its own position and uses an unpadded model forward. Partial prompts produce no stream event and consume no sampling RNG. The worker publishes completed predictions after the turn and drops cancelled rows before the next turn. Both dense and paged KV backends support this mode.

On an M4 MacBook Air, an eight-request mixed burst produced these median times across four measured trials per policy after warm-up. Inputs ranged from 6 to 256 tokens. The first request had 6 input tokens and requested 12 output tokens.

| Scheduler | First prediction ready for first request | Whole burst complete (observed range) | Most input tokens in a turn |
|---|---:|---:|---:|
| Continuous batching | 52.75 ms | 187.35 ms (184.89–188.80) | 306 |
| 32-token budget | 29.24 ms | 480.08 ms (475.53–503.57) | 32 |

Chunking delivered the first short prompt's prediction earlier, while separate row forwards increased burst completion time. Timings start before submission, include tokenization and the worker's initial collection window, and end at synchronized model-turn boundaries. They exclude HTTP. The benchmark uses pinned float32 DistilGPT2, dense KV, disabled prefix reuse and alternating policy order. Every output matched independent greedy decoding. The [raw MPS traces](benchmarks/scheduling-m4-mps.json) record request index, phase, input token count and emitted rows per turn.

Reproduce with `python -m benchmarks.scheduling --device mps --output /tmp/scheduling-mps.json` using a fresh output path.

### KV capacity and waiting-request fairness

Set `SCHED_KV_TOKENS` to a positive number of KV token slots to bound active admissions. Zero preserves the default capacity. A row reserves its input length plus its output limit minus one. Paged reservations round each row up to 16-token pages and limit the physical pool to the configured number of whole pages. Dense continuous batches reserve the longest projected row times the row count for padding. Dense chunked mode sums unpadded row reservations. Temporary forward tensors, model weights and dense prefix snapshots are outside this limit.

An individually oversized request returns 422 before queueing. Requests that fit alone can wait for active rows to finish. When an older waiter cannot fit, at most two younger requests may pass it before admission pauses to let active rows drain. Cancellation and early completion remove the row from the next admission calculation. This bounds overtaking by admission count. Wall-clock wait still depends on model service time.

`SCHED_POLICY=serial` runs one FIFO request at a time. `fixed` fills a cohort and waits for it to finish before admitting another. The default `continuous` refills between turns and supports `SCHED_TOKEN_BUDGET` for chunking.

On the M4, each policy received the same 44 offered requests per trial: 20 at startup and one every 25 ms for the next 600 ms. The workload selected one active and one queued request for cancellation. Four measured trials followed one warm-up per policy, rotating execution order. All policies used float32 DistilGPT2, a 192-slot paged pool, disabled prefix reuse, a 16-request queue and identical greedy reference outputs. Chunked used 32 forward tokens per turn.

| Policy | Completed / 176 offered | Queue-full rejections | Median wait, long / short (ms) | p95 wait (ms) | Median final turn (ms) |
|---|---:|---:|---:|---:|---:|
| Serial FIFO | 105 | 63 | 786 / 794 | 1177 | 1627 |
| Fixed batch | 152 | 16 | 378 / 306 | 432 | 1028 |
| Continuous | 156 | 12 | 251 / 216 | 341 | 884 |
| Chunked | 121 | 47 | 606 / 493 | 784 | 1304 |

Each policy also cancelled eight requests across the four trials. Waits pool completed requests from enqueue to worker admission. Long prompts had 96 or 112 tokens and short prompts had 6–32. The p95 uses nearest rank. Final-turn time starts at the first submission and includes tokenization and GPU synchronization. Overload changes which requests complete, so the latency columns describe different accepted subsets. These are local worker timings over a short overload window.

Reproduce with `python -m benchmarks.admission --device mps --output /tmp/admission.json` using a new output path. The [raw admission traces](benchmarks/admission-m4-mps.json) include scheduled and actual arrivals, outcomes, wait times, bypass counts, turn timestamps and KV reservations.

## Experimental paged KV storage

Set `KV_BACKEND=paged` when starting the server to store active sequences in 16-token pages. The default is `dense`. The default DistilGPT2 pool holds four full contexts (144 MiB in float32). The worker releases departed rows and appends only new KV positions for survivors. Before each decode it gathers and left-pads live rows for the model’s dense attention operation. Temporary dense tensors consume additional memory. In paged mode the prefix LRU retains references in the same pool across request groups. Its byte budget charges full pages per entry, including shared pages. Active appends can evict prefix entries early when the pool fills. Cancellation releases the active row while other owners retain their references. Public mode disables cross-request retention.

The M4 churn benchmark generates 24 tokens for one long request alongside 12 shorter requests. All output IDs matched across backends. Times below are median milliseconds with observed ranges across four alternating trials per backend after warm-up. Total time includes initial prefill and group construction and excludes tokenization and HTTP. A separate instrumented pass timed 23 cache gathers, synchronizing MPS at both boundaries.

| Device and samples | Dense total ms | Paged total ms | Median gather ms |
|---|---:|---:|---:|
| [CPU](benchmarks/paged-m4-cpu.json) | 616 (613–630) | 686 (682–701) | 4.78 |
| [MPS](benchmarks/paged-m4-mps.json) | 384 (379–400) | 442 (436–450) | 3.73 |

Run `python -m benchmarks.paged --device mps --output /tmp/paged-mps.json` or substitute `cpu` and a new output path. This backend measures the cost of paged storage with dense attention. Both devices completed this workload faster with the dense backend.

### Shared pages and copy-on-write

An allocator microbenchmark uses synthetic float32 DistilGPT2 KV tensors on the M4. Four rows fork a retained 63-token sequence in a 20-page pool, then each appends one token. The independent-row comparison duplicates the same prefix before timing. Sharing occupied 4 physical pages before append and 8 afterward, versus 20 in both phases for independent rows. Unused token slots in occupied pages went from 1 to 1 with sharing and from 5 to 1 with independent rows. The pool reserved 11.25 MiB throughout.

Four partial-tail copies moved 2,211,840 additional tensor bytes. Median / nearest-rank p95 time for all four appends was 122 / 127 µs shared and 27 / 34 µs independent on [CPU](benchmarks/paged-sharing-m4-cpu.json), and 524 / 739 µs shared and 316 / 490 µs independent on [MPS](benchmarks/paged-sharing-m4-mps.json). Each mode had one warm-up and 20 alternating measured trials. MPS synchronized before and after the timed appends. Timings exclude prefix construction, verification and model execution. The workload exercises a partial tail deliberately. Actual copying depends on how many prefix positions each batch can skip.

Run `python -m benchmarks.paged_sharing --device mps --output /tmp/paged-sharing.json` with a new output path.

## Serve SmolLM2-135M

Start the local server from the repository root. The loader selects MPS when available and otherwise uses CPU. The first start downloads the pinned checkpoint and tokenizer. The stock offline Docker image bundles DistilGPT2.

```sh
ENGINE_MODEL=smollm2-135m KV_BACKEND=paged python -m uvicorn engine.api:app
```

`GET /engine` reports the loaded model, device, parameter count and architectural context (8192 for SmolLM2). On the 16 GB M4, the default SmolLM2 admission limit is 2048 KV token slots across active requests. Its float32 paged pool reserves exactly 90 MiB using three KV heads per layer. Model weights, attention temporaries and runtime allocations consume additional memory. Set `SCHED_KV_TOKENS` to override the reservation limit. Explicit zero permits four full contexts and raises paged storage to 1440 MiB. The default continuous scheduler and opt-in chunked scheduler both support prefix reuse.

With the checkpoint cached, run `HF_HUB_OFFLINE=1 RUN_SMOLLM_TESTS=1 python -m pytest -q tests/test_integration.py -k smollm`. Each case checks HTTP streaming, then admits a fifth request while earlier rows are still decoding. Greedy outputs match independent Hugging Face generation with full-history recomputation across both KV backends and both scheduling modes.

## SmolLM2 decoder validation

The decoder uses the Apache-2.0 SmolLM2-135M base checkpoint. Weights and tokenizer share the pinned revision. Hugging Face supplies projections, normalization, MLPs, embeddings and the output head. The engine applies rotary positions, builds the causal and padding mask, updates each layer's cache and maps query heads to KV heads for PyTorch attention. [Pinned model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/README.md) · [Checkpoint configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/config.json)

Each of 30 layers stores rotated keys and unrotated values shaped `[batch, 3, cached positions, 64]`. Nine query heads share those three KV heads. Multi-token prefill temporarily expands KV heads. Single-token decode groups the three query heads that share each KV head along the query-position axis of PyTorch attention. All three queries have the same causal and padding mask for that position. RoPE positions count valid tokens from zero per row. Causality follows physical cache columns, and the key mask hides left padding. This also supports multi-token chunks following an existing cache.

Run `python -m benchmarks.smollm_check --device cpu --output /tmp/smollm-cpu.json` with a fresh output path, or select `mps` on Apple Silicon. The first run downloads the pinned checkpoint. Two unequal prompts generated eight greedy predictions each in float32. Every prediction matched an independent unpadded Hugging Face forward on the full history. Maximum absolute last-token logit differences were 0.00004244 on [CPU](benchmarks/smollm-m4-cpu.json) and 0.00002766 on [MPS](benchmarks/smollm-m4-mps.json). These checks cover short sequences. CUDA verification is pending.

### M4 paged decode profile

One 576-token prompt remained active while 12 shorter requests turned over. Both variants used the same pinned float32 SmolLM2 weights, a 2048-slot paged pool and four batch slots. Across six alternating paired trials after warm-up, median workload time fell from **1084.6 to 980.4 ms** (9.6%) when single-token decode used grouped queries directly. The observed ranges were 1068.9–1102.9 and 974.9–1166.7 ms. The grouped path was slower in one pair. All 60 output IDs matched dense greedy decoding in every run.

A separate diagnostic run fenced MPS before and after each selected operation. The table shows cumulative host-call time plus the trailing fence, in milliseconds for one workload. The initial fence drains earlier work and is recorded separately in the artifact. Per-operation fences change command batching, so these times cannot be added to predict the uninstrumented speedup.

| Operation | Expanded KV | Grouped decode |
|---|---:|---:|
| Read active pages | 28.6 | 28.4 |
| Left-pad gathered rows | 33.6 | 37.2 |
| Expand KV heads | 542.6 (1980 calls) | 143.3 (600 calls) |
| Pack and append new KV | 40.1 | 33.8 |
| Return token IDs to host | 4.8 | 4.4 |

Across the 24 token transfers the initial fence waited 5.0 ms with expanded KV and 4.9 ms with grouped decode. Other fences had already drained much of the pending work. End-to-end trials fence only at workload boundaries, include pool construction and prefill, and exclude loading, tokenization and HTTP. Run `python -m benchmarks.paged_profile --output /tmp/paged-gqa.json` on native MPS using a fresh output path. [Raw paired samples, per-step timings and fence breakdown](benchmarks/paged-gqa-m4-mps.json)

## Reproduce measurements

```sh
python learning/07_pretrained_inference.py
python -m benchmarks.cache --device mps --runs 10 --output /tmp/cache-rerun.json
python -m benchmarks.cache --device cpu --runs 3
python -m benchmarks.batch
```

The [paired MPS samples and environment](benchmarks/cache-m4-mps.json) support the cache table below. Other local benchmark summaries are historical measurements without archived per-run samples.

Apple M4 MacBook Air, float32 DistilGPT2, 81,912,576 parameters (312.47 MiB of weights). The original six-token baseline generated 32 tokens beginning with “ not yet clear.” followed by newlines. One MPS run measured 8.34 ms to first token, 469 ms total and 68.25 tokens/s.

The paired benchmark repeats the six-token prompt 1, 8 or 32 times, warms each mode with four tokens, alternates order and verifies all 32 output IDs. MPS synchronizes at timing boundaries. Times exclude loading, tokenization and HTTP. Throughput includes prefill. Decode time averages the remaining 31 steps. Values are medians except the nearest-rank p95, which is the sample maximum for ten runs.

| MPS prompt tokens | Cache | First token ms | Decode ms/token | Total ms | p95 total ms | Tokens/s |
|---:|:---|---:|---:|---:|---:|---:|
| 6 | off | 6.80 | 10.63 | 336.46 | 477.89 | 95.11 |
| 6 | on | 6.72 | 4.37 | 142.22 | 154.61 | 225.01 |
| 48 | off | 10.76 | 11.68 | 372.82 | 529.70 | 85.84 |
| 48 | on | 11.16 | 4.23 | 142.26 | 158.41 | 224.95 |
| 192 | off | 20.14 | 22.32 | 712.72 | 932.63 | 44.90 |
| 192 | on | 21.02 | 4.44 | 158.73 | 175.00 | 201.61 |

For 192 input tokens, CPU median total time fell from 1199 to 224 ms in three runs. The last cache contains 223 positions because the final prediction has yet to be fed back. Each of six layers stores keys and values shaped (1, 12, 223, 64), totaling 8,220,672 bytes. MPS allocation readings are snapshots after runs. Neither these readings nor weight or KV sizes measure peak memory.

The batch benchmark times four simultaneous requests with 6, 12, 24 and 48 input tokens and up to 32 generated tokens each. It checks token equality against serial cached decoding and alternates six runs per mode after warm-up. Completion time includes waiting behind earlier requests. These are local generation measurements without HTTP or scheduler overhead.

| Device | Batch size | Median aggregate tokens/s | Median completion ms |
|:---|---:|---:|---:|
| MPS | 1 | 201 | 392 |
| MPS | 4 | 603 | 212 |
| CPU | 1 | 167 | 486 |
| CPU | 4 | 376 | 340 |

### Continuous batching

Run `python -m benchmarks.continuous` to compare refilling slots after each token with waiting for all four requests to finish. Both policies use the same decoder and remove finished rows. Eight requests arrive together with output limits of 64, 4, 8, 12, 4, 8, 12 and 4 tokens. Each policy runs once for warm-up and six times in alternating order. All token IDs must match independent greedy decoding.

| Device | Refill slots | Median request completion ms | Median time for all eight ms |
|:---|:---|---:|---:|
| MPS | No | 371 | 441 |
| MPS | Yes | 134 | 388 |
| CPU | No | 481 | 596 |
| CPU | Yes | 203 | 553 |

This burst favors early admission because one long request starts alongside three short ones. Timings exclude HTTP, tokenization and the initial 5 ms wait. The earlier batch-size comparison uses the fixed batch decoder in `engine/decode.py`.

## Docker on CPU

Build with network access. The image includes the model. Add `-e PUBLIC_DEMO=1 -e PREFIX_CACHE_MIB=0` before the image name to exercise the public settings locally.

```sh
docker build -t llm-inference-engine:local .
docker run --rm -p 127.0.0.1:8000:8000 llm-inference-engine:local
```

## Loopback HTTP measurements

Run `python -m benchmarks.http` to start a temporary Uvicorn server on 127.0.0.1. The client uses a shared HTTP connection pool and the same event loop as the server. Each request uses the six-token baseline prompt and generates 32 tokens. The benchmark checks every stream against a single-request reference and discards one warm-up burst per size.

| Concurrent requests | First token median / p95 ms | Last token median / p95 ms | Median aggregate tokens/s |
|---:|---:|---:|---:|
| 1 | 13 / 14 | 180 / 195 | 178 |
| 4 | 19 / 20 | 208 / 223 | 613 |
| 8 | 132 / 475 | 446 / 885 | 448 |

These MPS results include HTTP, tokenization, queueing and streaming. The timer starts just before each POST and records when the client reads each complete JSON line. Latency pools individual requests from ten bursts per size, using nearest-rank p95. Throughput divides all generated tokens by the elapsed time for each burst. At eight simultaneous requests only four can run at once, so the median can fall between the first and second groups. The small sample and local connection limit how well these numbers predict remote performance.

Run `RUN_HTTP_TESTS=1 RUN_MODEL_TESTS=1 python -m pytest -q` for the full suite. The socket test pauses inference, fills all 16 waiting slots, checks HTTP 503 and closes a queued connection. Its replacement must be admitted before inference resumes. Waiting jobs leave the FIFO when the server detects a disconnect. Active jobs can finish the current model step before removal.

## Cross-request prefix caching

The scheduler keeps a process-local LRU cache of prompt keys and values. Set `PREFIX_CACHE_MIB=0` before starting Uvicorn to disable storage. The default 64 MiB budget counts retained KV tensors only. Active batches, temporary copies, token IDs, Python metadata and allocator overhead use additional memory. The cache is shared across all clients and retains prompt token IDs until eviction or shutdown. Use this feature only within a trusted local environment.

The engine stores one snapshot per eligible prompt, ending at the last complete 64-token block before the final input token. It searches for matching blocks from the start and evaluates the remaining suffix to get fresh logits. New arrivals share one suffix width. A long miss can reduce or eliminate reuse for other arrivals. Snapshots with overlapping prefixes may duplicate tensors.

`GET /cache` reports prefill requests, hits that actually skipped work, total reused tokens, retained tensor bytes, budget bytes and evictions. Counters reset on restart.

Run `python -m benchmarks.prefix` for single-request prefill timings. Each prompt has a repeated prefix plus one changing token. Disabled, empty and primed caches rotate order across three warm-ups and nine measured runs. All three must predict the same first token. Times include cache lookup, snapshot creation where applicable and copying the predicted ID to the host. They exclude tokenization, queueing and HTTP.

| Device | Prefix tokens | Disabled ms | Cold miss ms | Warm hit ms |
|---|---:|---:|---:|---:|
| MPS | 64 | 7.58 | 7.67 | 5.35 |
| MPS | 256 | 17.11 | 17.38 | 6.07 |
| MPS | 768 | 42.51 | 43.23 | 6.94 |
| CPU | 64 | 17.62 | 17.84 | 7.33 |
| CPU | 256 | 37.18 | 37.17 | 7.07 |
| CPU | 768 | 95.35 | 98.53 | 8.66 |

These medians describe an intentionally high-reuse workload. A 768-token snapshot occupies 27 MiB. Benefits depend on how often similar prompts arrive before eviction.

## Prometheus metrics

With the API running, use `curl -s http://127.0.0.1:8000/metrics` to inspect a snapshot. For time series, run `prometheus --config.file=monitoring/prometheus.yml` on the same host if Prometheus is installed. The sample configuration scrapes every five seconds. Metrics reset on server restart. No prompt, output text, token IDs or client identifiers appear in labels.

| Question | PromQL |
|---|---|
| How many tokens per second reach stream queues? | `rate(llm_generated_tokens_total[5m])` |
| How many requests are waiting or active? | `llm_waiting + llm_active` |
| What is p95 time to first token in seconds? | `histogram_quantile(0.95, rate(llm_first_token_seconds_bucket[5m]))` |
| How often does the scheduler reject requests? | `rate(llm_requests_total{outcome="rejected"}[5m])` |
| What fraction of prompt rows reuse cached tokens? | `rate(llm_prefix_hits_total[5m]) / rate(llm_prefix_requests_total[5m])` |
| How much of the prefix budget is in use? | `llm_prefix_bytes / llm_prefix_budget_bytes` |

Latency starts at scheduler admission after tokenization. Queue time ends at first batch selection. First-token time ends when the worker queues its first event. Completion time covers successful generations through their final queued event. These histograms exclude network delivery. Use the loopback benchmark for client latency. Ratios need a nonzero denominator.

Each scheduler request has one terminal outcome. A full waiting queue counts as `rejected`. Disconnects before completion count as `cancelled`. Worker failures count as `error`. Successful generation ends with `length` or `eos`. Validation errors and connections rejected by Uvicorn never reach this counter.

## KV copies during batch changes

Run `python -m benchmarks.churn --device mps` or substitute `cpu`. One 576-token prompt generates 24 tokens while 12 shorter prompts (6–24 input tokens) rotate through the other three slots, generating 2–4 tokens each. The benchmark disables prefix reuse and ignores EOS to hold the workload fixed. It checks every output against independent cached decoding before eight timed runs. Each step returns token IDs to the host.

The previous implementation rebuilt a Transformers DynamicCache after selecting or merging rows. Its constructor concatenated each assembled tensor with an empty tensor. The revised scheduler reuses the initialized dense layers and slices adjacent surviving rows as views until the next decode. Nonadjacent rows still need an indexed copy. This relies on the pinned Transformers version and GPT-2 dense layer layout.

| Device | Implementation | Stable step ms | Replacement step ms | Shrink step ms | Total ms |
|---|---|---:|---:|---:|---:|
| MPS | Original | 5.46 | 22.35 | 10.14 | 298.20 |
| MPS | Revised | 5.39 | 18.05 | 7.90 | 251.80 |
| CPU | Original | 7.07 | 32.18 | 14.24 | 425.00 |
| CPU | Revised | 6.63 | 26.69 | 11.15 | 349.99 |

Step medians pool each category across runs. Total is the median sum of 23 steps per run, excluding initial prefill and HTTP. Replacement includes prefill for new arrivals. Shrink means rows left without replacements. Separate before and after runs used the same workload. A second revised MPS run measured 256.73 ms total. To reproduce the original, run the same benchmark file with the engine from commit `57c1695`.

`python -m benchmarks.churn --profile` profiles one full CPU run including initial prefill. Cumulative allocations attributed to all `aten::cat` calls fell from 3,208 to 1,796 MiB and `aten::index_select` from 690 to 567 MiB. These totals include model operations and repeated allocations. They do not measure peak memory or GPU traffic.

## Open-loop arrival-rate and goodput benchmarks

`benchmarks/load.py` sends requests on an open-loop schedule (`poisson` or `deterministic`) independent of prior completions to avoid coordinated omission. It supports `--server-url` for external endpoints or an in-process loopback server by default. After warming up and collecting single-request greedy token references, it verifies exact output IDs on completed responses, records per-request client timings and Prometheus counter deltas, evaluates SLO goodput over *all* offered requests (rejections, errors, and timeouts count as SLO failures), and estimates the empirical passing ceiling across the tested grid.

Reproduce the archived native M4 MPS runs (`distilgpt2` revision `2290a62682d06624634c1f46a6ad5be0f47f38aa`, float32, `KV_BACKEND=paged`, `SCHED_POLICY=continuous`, `PREFIX_CACHE_MIB=0`, mixed shapes `16:16`, `32:24`, `64:16`, `24:24`, temperature `0`, seed `42`):

```sh
# Arrival-rate sweep (2 counter-balanced trials × 7 rates × 5 s, 1 s cooldown)
HF_HUB_OFFLINE=1 python -m benchmarks.load --device mps --model distilgpt2 --kv-backend paged --policy continuous --prefix-cache-mib 0 --arrival poisson --rates 4,8,12,16,20,24,28 --duration 5 --trials 2 --cooldown 1 --slo-ttft-ms 250 --slo-tpot-ms 25 --slo-goodput 0.90 --max-rejection-rate 0.05 --output /tmp/load-m4-mps.json

# 30 s sustained run below the knee
HF_HUB_OFFLINE=1 python -m benchmarks.load --device mps --model distilgpt2 --kv-backend paged --policy continuous --prefix-cache-mib 0 --arrival poisson --rates 10 --duration 30 --trials 1 --cooldown 0 --slo-ttft-ms 250 --slo-tpot-ms 25 --slo-goodput 0.90 --max-rejection-rate 0.05 --output /tmp/load-sustained-m4-mps.json

# Offline summary from saved raw JSON
python -m benchmarks.load --summarize benchmarks/load-m4-mps.json
```

Target SLOs: TTFT ≤ 250 ms, TPOT ≤ 25 ms/token, attainment ≥ 90%, rejection ≤ 5%. TTFT runs from pre-POST to the first complete NDJSON event (includes HTTP, tokenization, queueing, and prefill). TPOT is the mean inter-event spacing between the first and last tokens. Goodput divides SLO-compliant completions by the scheduled arrival window (`duration_s`).

From [1,147 offered requests across 14 stages](benchmarks/load-m4-mps.json) (945 completed with exact greedy match, 202 HTTP 503 rejections, 0 errors, 0 timeouts; process peak RSS 511.4 MiB; open-loop queue lag p95 0.97–2.28 ms, max 7.28 ms; Prometheus deltas matched client counts on every stage):

| Target RPS | Trials | Median goodput RPS | Median completed RPS | Median out tok/s | Median SLO attainment | Median rejection | Median TTFT p95 ms | Median TPOT p95 ms | Pass |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 4 | 2 | 3.80 | 3.90 | 78.4 | 97.8% | 0.0% | 92.3 | 20.8 | yes |
| 8 | 2 | 7.10 | 7.60 | 152.0 | 93.0% | 0.0% | 264.2 | 20.1 | yes |
| 12 | 2 | 10.90 | 11.20 | 224.8 | 97.4% | 0.0% | 186.9 | 20.8 | yes |
| 16 | 2 | 5.60 | 15.20 | 304.0 | 37.1% | 0.0% | 745.6 | 20.3 | no |
| 20 | 2 | 7.10 | 19.50 | 389.6 | 36.6% | 0.0% | 700.3 | 19.3 | no |
| 24 | 2 | 1.70 | 18.20 | 367.2 | 6.4% | 31.0% | 1282.7 | 19.7 | no |
| 28 | 2 | 1.00 | 18.90 | 374.4 | 3.2% | 38.2% | 1190.6 | 19.7 | no |

Raw throughput peaked at 19.50 rps (389.6 out tok/s) at 20 req/s, whereas SLO goodput peaked at 10.90 rps at 12 req/s before TTFT queueing pushed attainment below 40% at 16 req/s and the 16-slot waiting queue rejected 31–38% of requests at 24–28 req/s. TPOT p95 stayed between 19.3 and 20.8 ms across all rates because active execution stays bounded at four slots. Right at the knee (20 req/s), Poisson burstiness caused wide trial-to-trial variance (6.1% vs 67.0% attainment).

In the [30 s sustained run at 10 req/s](benchmarks/load-sustained-m4-mps.json) (327 offered, 327 completed, 0 rejected/errors/timeouts, peak RSS 394.8 MiB, queue lag p95 1.14 ms, max 4.10 ms), goodput was 10.23 rps (218.1 out tok/s) at 93.9% SLO attainment. TTFT p50/p95/p99 was 35.7/283.1/451.7 ms; TPOT p50/p95/p99 was 9.8/18.4/20.8 ms; E2E p50/p95/p99 was 259.4/506.8/700.0 ms. First-half versus second-half medians showed no latency drift (TTFT p50 42.0→31.9 ms, TPOT p50 10.37→9.46 ms).

Limitations: the default mode shares one Python process and event loop between client and server (pass `--server-url` to isolate processes); RSS includes client, Uvicorn, and model memory rather than isolated GPU tensor storage; passive cooling on the M4 MacBook Air can nudge trial-2 TPOT slightly higher; and two 5 s trials per rate provide an empirical bound for this workload rather than a production capacity guarantee.

## Independent replicas and load-aware routing

`engine/router.py` routes streaming `POST /generate` requests across N independent `engine/api.py` replica processes configured via `REPLICA_URLS` (or `create_router_app`). Supported `ROUTING_POLICY` modes are `round_robin`, `least_inflight`, `least_load` (default), and `p2c` (power of two choices). `least_load` scores each healthy replica as `max(inflight, active + queued)`: router-tracked `inflight` counts burst requests immediately before the next `/health` poll, while polled `active + queued` reflects direct or external contention without double counting.

- `GET /health` aggregates `healthy_replicas`, `total_replicas`, `queued`, `active`, and `inflight` for compatibility with `benchmarks/load.py --server-url`.
- `GET /replicas` exposes per-replica health, load score, and dispatched/completed/rejected/error counts.
- `GET /metrics` exports bounded-label Prometheus series (`llm_router_healthy_replicas`, `llm_router_requests_total{replica,outcome}`, `llm_router_replica_inflight`, `llm_router_replica_active`, `llm_router_replica_queued`).
- Responses include `X-Replica-Id`. Transport failures and non-200 `/health` responses mark a replica unhealthy until the next passing poll; zero healthy replicas returns HTTP 503. Client disconnects close the upstream stream and release `inflight`.

Launch two independent CPU replicas behind a local router or run the paired routing comparison (`distilgpt2` revision `2290a62682d06624634c1f46a6ad5be0f47f38aa`, `KV_BACKEND=paged`, `PREFIX_CACHE_MIB=0`, `3` req/s deterministic arrivals for `6` s × `2` counter-balanced trials, shapes `16:8` and `24:10`, plus `3` direct background `96:48` requests sent to `replica-0` at stage start):

```sh
# Interactive local cluster
HF_HUB_OFFLINE=1 python -m engine.replicas --replicas 2 --policy least_load --device cpu

# Paired round_robin vs least_load benchmark
HF_HUB_OFFLINE=1 python -m benchmarks.routing --replicas 2 --device cpu --rate 3 --duration 6 --trials 2 --asymmetric-bg 3 --output /tmp/routing-m4-cpu.json
```

From the [archived 2-replica CPU run](benchmarks/routing-m4-cpu.json) (all 76 foreground requests matched every replica's single-request greedy reference, 0 rejections/errors):

| Policy | Trials | Dispatched `replica-0` / `replica-1` | Median TTFT p50 ms | Median TTFT p95 ms | Trial 1 / 2 TTFT p95 ms | Median E2E p95 ms | Median TPOT p95 ms |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `round_robin` | 2 | 20 / 18 | 31.76 | 158.12 | 273.77 / 42.46 | 288.00 | 17.85 |
| `least_load` | 2 | 16 / 22 | 31.04 | 42.97 | 42.29 / 43.65 | 177.32 | 20.31 |

`least_load` shifted requests away from the contended replica (`16/22` vs `20/18`) and held TTFT p95 at 42.3–43.6 ms across both trials. Limitations: replicas are independent Uvicorn subprocesses sharing one M4 MacBook Air CPU; sample size is two 6 s trials per policy; and the background burst cleared early enough for `round_robin` trial 2 to avoid queueing.

## Graceful draining, failover and fault-injection tests

- **Replica draining (`engine/api.py`):** `POST /drain` marks the scheduler as draining so new `POST /generate` requests immediately return HTTP 503 (`Connection: close`, counted as `rejected`) and `GET /health` returns HTTP 503 with `{"draining": true}`, while existing active and waiting jobs finish normally. Normal non-draining `GET /health` stays HTTP 200 with `{"queued", "active"}`. Optional `DRAIN_TIMEOUT_S` lets lifespan shutdown wait for in-flight work before cancelling the worker. In `PUBLIC_DEMO=1` mode, `POST /drain`, `GET /traces`, `GET /replicas`, and `POST /replicas/{replica_id}/drain` return HTTP 404.
- **Router draining (`engine/router.py`):** `POST /replicas/{replica_id}/drain` stops dispatching new requests to that replica, sends a best-effort `POST /drain` upstream, and lets active streams finish cleanly. Polling also recognizes HTTP 503 draining bodies without triggering error backoff.
- **Bounded pre-first-token failover:** Before streaming begins, transport errors and HTTP 502/503/504 responses release `inflight`, mark the replica unhealthy or draining, and retry another healthy replica up to `ROUTER_MAX_FAILOVERS` (default `1`). Responses carry `X-Failover-Count`, and Prometheus exposes `llm_router_failovers_total` and `llm_router_replica_draining{replica}`. Mid-stream faults never retry or duplicate emitted tokens; the router emits `{"error": "Replica stream interrupted"}`, marks the replica unhealthy, and releases `inflight`.
- **Cooldown and recovery threshold:** `ROUTER_COOLDOWN_S` (default `0.0`) and `ROUTER_RECOVERY_THRESHOLD` (default `1`) keep failed replicas out of rotation until cooldown expires and consecutive `/health` checks succeed, preventing flapping.

`tests/test_resilience.py` exercises graceful replica drain, router drain with live stream completion, stale-state 503 draining failover, cooldown/recovery-threshold anti-flapping, mid-stream drop without duplicate tokens, and abrupt `SIGTERM` termination of a real DistilGPT2 CPU replica subprocess behind the router.

## Distributed tracing and observability

`engine/tracing.py` implements zero-dependency W3C Trace Context (`traceparent` / `X-Trace-Id`) propagation and a thread-safe bounded span ring buffer (`TRACE_MAX_SPANS`, default `512`, optional `TRACE_JSONL_PATH` export). Prompts, generated text, token IDs, and client identifiers are never recorded in span attributes or metric labels.

- **Router (`engine/router.py`):** Emits `router.generate` spans (`policy`, `replica`, `failovers`, `status_code`, `outcome`, `ttft_ms`), forwards a child `traceparent` to the selected replica, returns `traceparent` and `X-Trace-Id` headers, exposes `GET /traces?trace_id=...&limit=...`, and exports `llm_router_ttft_seconds` and `llm_router_request_seconds` histograms.
- **Replica (`engine/api.py`):** Links incoming `traceparent` headers to `replica.generate` spans (`kv_backend`, `policy`, `prompt_tokens`, `output_tokens`, `queue_ms`, `ttft_ms`, `bypasses`, `outcome`) and exposes `GET /traces?trace_id=...&limit=...`.
- **Alerting and recording rules (`monitoring/slo-alerts.yml`):** Adds Prometheus recording rules for error/rejection ratio and p95 TTFT (`llm:request_error_ratio:5m`, `llm:ttft_p95_seconds:5m`, `llm:router_ttft_p95_seconds:5m`) plus alerts for `NoHealthyReplicas`, `HighRejectionRate`, `HighTTFTLatency`, and `FrequentRouterFailovers`, linked from `monitoring/prometheus.yml`.

`tests/test_tracing.py` verifies W3C parsing/fallback, bounded eviction, YAML rule parsing, parent-child `router.generate` → `replica.generate` trace correlation over loopback HTTP, prompt redaction, and router latency histograms.

## External reference benchmarks

`benchmarks/reference.py` compares our dense and paged `ContinuousBatch` decoders against the independent Hugging Face `transformers` `model.generate()` reference on matched model weights (`distilgpt2` revision `2290a62682d06624634c1f46a6ad5be0f47f38aa`), dtype (`torch.float32`), device, prompts, output lengths, and greedy decoding (`do_sample=False`), with warm-up, counter-balanced trial order, and MPS synchronization at timing boundaries. External engines not installed in this environment (`vllm`, `sglang`, `mlx_lm`, `llama_cpp`) are recorded as unavailable rather than estimated; `benchmarks/load.py --server-url` can measure any compatible external HTTP server when available.

```sh
HF_HUB_OFFLINE=1 python -m benchmarks.reference --device mps --trials 6 --output /tmp/reference-m4-mps.json
python -m benchmarks.reference --summarize benchmarks/reference-m4-mps.json
```

From the [archived M4 MPS run](benchmarks/reference-m4-mps.json) (`transformers 5.27.0`, `torch 2.15.0`, 6 trials/mode after warm-up; `engine_dense` and `engine_paged` matched Hugging Face single-request greedy outputs on every workload and trial):

| Workload | Mode | Trials | Total p50 / p95 ms | Req p50 / p95 ms | First p50 ms | Out tok/s |
|:---|:---|---:|---:|---:|---:|---:|
| `single_16x32` | `hf_generate` | 6 | 115.11 / 119.72 | 115.11 / 119.72 | n/a | 277.99 |
| `single_16x32` | `engine_dense` | 6 | 161.76 / 216.08 | 161.75 / 216.07 | 6.99 | 197.88 |
| `single_16x32` | `engine_paged` | 6 | 173.53 / 187.71 | 173.53 / 187.71 | 6.58 | 184.85 |
| `single_192x32` | `hf_generate` | 6 | 129.92 / 153.85 | 129.92 / 153.85 | n/a | 246.34 |
| `single_192x32` | `engine_dense` | 6 | 188.71 / 227.62 | 188.71 / 227.61 | 14.07 | 169.93 |
| `single_192x32` | `engine_paged` | 6 | 206.90 / 255.47 | 206.89 / 255.47 | 13.66 | 154.85 |
| `mixed_batch4` | `hf_generate` | 6 | 243.74 / 260.12 | 243.74 / 260.12 | n/a | 427.45 |
| `mixed_batch4` | `engine_dense` | 6 | 248.52 / 391.73 | 235.61 / 391.73 | 28.08 | 418.71 |
| `mixed_batch4` | `engine_paged` | 6 | 291.12 / 314.80 | 264.50 / 314.79 | 28.45 | 357.23 |

Takeaway: at `batch=1`, synchronous `hf_generate` is ~1.4–1.6× faster because our engine synchronizes each token to support streaming, cancellation, and continuous refilling. On the mixed batch of 4 (`6:32`, `32:24`, `96:16`, `16:32`), `engine_dense` nearly matched `hf_generate` on median total throughput (`418.71` vs `427.45` out tok/s) with lower median per-request completion (`235.61` vs `243.74` ms) because shorter rows exit early; `engine_paged` trailed dense by ~15% on median throughput due to Python page-gather overhead. Limitations: EOS is disabled for fixed output lengths; HTTP/tokenization are excluded; `hf_generate` returns synchronously (no streaming/TTFT); and only 6 trials per mode were collected on a passively cooled M4.

## Architecture, case study and reproducibility

- [Engineering case study](docs/CASE_STUDY.md): Mermaid architecture and distributed-trace sequence diagrams, evidence-linked benchmark summary, generated SVG visualizations, trade-offs, and disclosed limitations.
- [Reproducibility guide](docs/REPRODUCIBILITY.md): Pinned model revisions, backend verification matrix, test suites, exact benchmark reproduction commands, and timing boundaries.
- Run `python -m benchmarks.plots` to regenerate [goodput-curve.svg](docs/goodput-curve.svg), [reference-comparison.svg](docs/reference-comparison.svg), and [routing-comparison.svg](docs/routing-comparison.svg) directly from archived raw JSON files.
