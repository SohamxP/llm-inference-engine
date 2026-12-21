"""Open-loop arrival-rate, sustained-load, saturation and SLO goodput benchmark."""
import argparse
import asyncio
import json
import math
import os
import platform
import random
import resource
import statistics
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import httpx
import torch
import transformers

from benchmarks.http import local_server

DEFAULT_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
DEFAULT_PROMPT_SHAPES = ((16, 16), (32, 24), (64, 16), (24, 24))
METRIC_COUNTERS = (
    "llm_generated_tokens_total",
    'llm_requests_total{outcome="length"}',
    'llm_requests_total{outcome="eos"}',
    'llm_requests_total{outcome="cancelled"}',
    'llm_requests_total{outcome="error"}',
    'llm_requests_total{outcome="rejected"}',
    "llm_prefix_requests_total",
    "llm_prefix_hits_total",
    "llm_prefix_reused_tokens_total",
    "llm_prefix_evictions_total",
)


@dataclass(frozen=True)
class SLO:
    ttft_ms: float = 500.0
    tpot_ms: float = 50.0
    e2e_ms: float | None = None
    goodput_fraction: float = 0.90
    max_rejection_rate: float = 0.05

    def as_dict(self):
        return {
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
            "e2e_ms": self.e2e_ms,
            "goodput_fraction": self.goodput_fraction,
            "max_rejection_rate": self.max_rejection_rate,
        }


def percentile(values, p):
    """Nearest-rank percentile matching existing repository benchmarks."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(p * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def distribution(values):
    if not values:
        return None
    return {
        "n": len(values),
        "min": round(min(values), 3),
        "p50": round(statistics.median(values), 3),
        "p95": round(percentile(values, 0.95), 3),
        "p99": round(percentile(values, 0.99), 3),
        "max": round(max(values), 3),
    }


def build_schedule(rate_rps, duration_s, arrival="poisson", seed=42, max_requests=None):
    """Generate open-loop arrival offsets (seconds) independent of service completion."""
    if rate_rps <= 0:
        raise ValueError("rate_rps must be positive")
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    rng = random.Random(seed)
    offsets = []
    if arrival == "deterministic":
        interval = 1.0 / rate_rps
        t = 0.0
        while t < duration_s:
            offsets.append(t)
            t += interval
            if max_requests and len(offsets) >= max_requests:
                break
    elif arrival == "poisson":
        t = 0.0
        while True:
            t += rng.expovariate(rate_rps)
            if t >= duration_s:
                break
            offsets.append(t)
            if max_requests and len(offsets) >= max_requests:
                break
    else:
        raise ValueError("arrival must be poisson or deterministic")
    return offsets


def build_workload(count, prompt_shapes=DEFAULT_PROMPT_SHAPES, seed=42, prompt_unit=" a"):
    """Build deterministic prompt/output pairs cycling through shuffled shapes."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    rng = random.Random(seed)
    pool = list(prompt_shapes)
    items = []
    for i in range(count):
        if i % len(pool) == 0:
            rng.shuffle(pool)
        prompt_tokens, max_new_tokens = pool[i % len(pool)]
        items.append({
            "prompt": prompt_unit * prompt_tokens,
            "prompt_tokens_target": prompt_tokens,
            "max_new_tokens": max_new_tokens,
        })
    return items


def parse_shapes(spec):
    shapes = []
    for part in spec.split(","):
        pair = part.strip().split(":")
        if len(pair) != 2:
            raise argparse.ArgumentTypeError("Shapes must be prompt:output pairs separated by commas")
        prompt_len, out_len = int(pair[0]), int(pair[1])
        if prompt_len < 1 or out_len < 1:
            raise argparse.ArgumentTypeError("Prompt and output token counts must be positive")
        shapes.append((prompt_len, out_len))
    if not shapes:
        raise argparse.ArgumentTypeError("At least one shape is required")
    return tuple(shapes)


def parse_rates(spec):
    rates = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if not rates or any(r <= 0 for r in rates):
        raise argparse.ArgumentTypeError("Rates must be positive comma-separated numbers")
    return rates


def parse_prometheus_counters(text):
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        name, raw = parts
        if name in METRIC_COUNTERS or name in ("llm_waiting", "llm_active",
                                                "llm_prefix_bytes", "llm_prefix_budget_bytes"):
            values[name] = float(raw)
    return values


def metrics_delta(before, after):
    if not before or not after:
        return None
    delta = {}
    for key in METRIC_COUNTERS:
        if key in before and key in after:
            delta[key] = round(after[key] - before[key], 3)
    return delta


def check_slo(record, slo):
    """Evaluate a single request record against the SLO thresholds."""
    if record.get("outcome") != "complete":
        return False
    ttft = record.get("ttft_ms")
    if ttft is None or ttft > slo.ttft_ms:
        return False
    tpot = record.get("tpot_ms")
    if tpot is not None and tpot > slo.tpot_ms:
        return False
    if slo.e2e_ms is not None:
        e2e = record.get("e2e_ms")
        if e2e is None or e2e > slo.e2e_ms:
            return False
    return True


def summarize_stage(requests, window_s, slo):
    """Aggregate one open-loop stage without dropping rejected or failed requests."""
    offered = len(requests)
    completed = [r for r in requests if r["outcome"] == "complete"]
    rejected = [r for r in requests if r["outcome"] == "rejected"]
    errors = [r for r in requests if r["outcome"] in ("stream_error", "request_error", "client_error")]
    timeouts = [r for r in requests if r["outcome"] == "timeout"]
    good = [r for r in completed if check_slo(r, slo)]

    total_output_tokens = sum(r.get("output_tokens", 0) for r in completed)
    good_output_tokens = sum(r.get("output_tokens", 0) for r in good)

    ttfts = [r["ttft_ms"] for r in completed if r.get("ttft_ms") is not None]
    tpots = [r["tpot_ms"] for r in completed if r.get("tpot_ms") is not None]
    e2es = [r["e2e_ms"] for r in completed if r.get("e2e_ms") is not None]
    lags = [r["queue_lag_ms"] for r in requests if r.get("queue_lag_ms") is not None]

    # Use elapsed span of actual sends/completions as a separate wall reference.
    if requests:
        send_span_s = max((r["sent_ms"] - requests[0]["sent_ms"]) / 1000.0 for r in requests)
        completion_ends = [r["end_ms"] for r in requests if r.get("end_ms") is not None]
        drain_s = (max(completion_ends) - requests[0]["sent_ms"]) / 1000.0 if completion_ends else window_s
    else:
        send_span_s = 0.0
        drain_s = 0.0

    safe_window = max(window_s, 1e-9)
    slo_attainment = len(good) / offered if offered else 0.0
    completed_slo_attainment = len(good) / len(completed) if completed else 0.0
    rejection_rate = len(rejected) / offered if offered else 0.0
    meets_slo = (offered > 0 and slo_attainment >= slo.goodput_fraction
                 and rejection_rate <= slo.max_rejection_rate)

    return {
        "offered": offered,
        "completed": len(completed),
        "rejected": len(rejected),
        "errors": len(errors),
        "timeouts": len(timeouts),
        "good": len(good),
        "window_s": round(window_s, 4),
        "send_span_s": round(send_span_s, 4),
        "drain_s": round(drain_s, 4),
        "offered_rps": round(offered / safe_window, 3),
        "completed_rps": round(len(completed) / safe_window, 3),
        "goodput_rps": round(len(good) / safe_window, 3),
        "output_tok_s": round(total_output_tokens / safe_window, 2),
        "goodput_tok_s": round(good_output_tokens / safe_window, 2),
        "drain_output_tok_s": round(total_output_tokens / max(drain_s, 1e-9), 2),
        "slo_attainment": round(slo_attainment, 4),
        "completed_slo_attainment": round(completed_slo_attainment, 4),
        "rejection_rate": round(rejection_rate, 4),
        "meets_slo": meets_slo,
        "ttft_ms": distribution(ttfts),
        "tpot_ms": distribution(tpots),
        "e2e_ms": distribution(e2es),
        "queue_lag_ms": distribution(lags),
    }


def find_saturation(stage_summaries):
    """Estimate empirical saturation bound from tested rate summaries.

    Groups repeated trials per target rate and evaluates median attainment and
    rejection rate so a single noisy trial does not misclassify the knee.
    """
    if not stage_summaries:
        return None
    by_rate = {}
    for entry in stage_summaries:
        by_rate.setdefault(entry["target_rps"], []).append(entry)

    per_rate = []
    for rate in sorted(by_rate):
        runs = by_rate[rate]
        per_rate.append({
            "target_rps": rate,
            "trials": len(runs),
            "median_goodput_rps": round(statistics.median(r["goodput_rps"] for r in runs), 3),
            "median_completed_rps": round(statistics.median(r["completed_rps"] for r in runs), 3),
            "median_output_tok_s": round(statistics.median(r["output_tok_s"] for r in runs), 2),
            "median_slo_attainment": round(statistics.median(r["slo_attainment"] for r in runs), 4),
            "median_rejection_rate": round(statistics.median(r["rejection_rate"] for r in runs), 4),
            "all_trials_meet_slo": all(r["meets_slo"] for r in runs),
            "median_meets_slo": (
                statistics.median(r["slo_attainment"] for r in runs) >= runs[0]["slo_goodput_fraction"]
                and statistics.median(r["rejection_rate"] for r in runs) <= runs[0]["slo_max_rejection_rate"]
            ),
            "median_ttft_p95_ms": (
                round(statistics.median(r["ttft_ms"]["p95"] for r in runs if r["ttft_ms"]), 3)
                if any(r["ttft_ms"] for r in runs) else None
            ),
            "median_tpot_p95_ms": (
                round(statistics.median(r["tpot_ms"]["p95"] for r in runs if r["tpot_ms"]), 3)
                if any(r["tpot_ms"] for r in runs) else None
            ),
        })

    passing = [row["target_rps"] for row in per_rate if row["median_meets_slo"]]
    peak_goodput = max(per_rate, key=lambda r: r["median_goodput_rps"])
    peak_completed = max(per_rate, key=lambda r: r["median_completed_rps"])
    first_fail = next((row["target_rps"] for row in per_rate if not row["median_meets_slo"]), None)
    return {
        "max_passing_rps": max(passing) if passing else None,
        "first_failing_rps": first_fail,
        "peak_goodput_rps": peak_goodput["median_goodput_rps"],
        "peak_goodput_at_rps": peak_goodput["target_rps"],
        "peak_completed_rps": peak_completed["median_completed_rps"],
        "peak_completed_at_rps": peak_completed["target_rps"],
        "per_rate": per_rate,
    }


def peak_rss_bytes():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    return int(raw if sys.platform == "darwin" else raw * 1024)


async def fetch_optional(client, path):
    try:
        response = await client.get(path)
        if response.status_code == 200:
            return response.text
    except httpx.HTTPError:
        return None
    return None


async def send_request(client, req_id, item, scheduled_s, t0, timeout_s, slo, expected_tokens=None):
    """Send one streaming POST /generate request and record client-side timings."""
    delay = t0 + scheduled_s - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
    sent = time.perf_counter()
    scheduled_ms = scheduled_s * 1000.0
    sent_ms = (sent - t0) * 1000.0
    record = {
        "id": req_id,
        "scheduled_ms": round(scheduled_ms, 3),
        "sent_ms": round(sent_ms, 3),
        "queue_lag_ms": round(sent_ms - scheduled_ms, 3),
        "prompt_tokens_target": item["prompt_tokens_target"],
        "max_new_tokens": item["max_new_tokens"],
        "status_code": None,
        "outcome": None,
        "finish_reason": None,
        "output_tokens": 0,
        "ttft_ms": None,
        "tpot_ms": None,
        "e2e_ms": None,
        "itl_p50_ms": None,
        "itl_p95_ms": None,
        "itl_max_ms": None,
        "end_ms": None,
        "error": None,
    }
    payload = {
        "prompt": item["prompt"],
        "max_new_tokens": item["max_new_tokens"],
        "temperature": 0,
    }
    token_times = []
    try:
        async with asyncio.timeout(timeout_s):
            async with client.stream("POST", "/generate", json=payload) as response:
                record["status_code"] = response.status_code
                if response.status_code in (429, 503):
                    record["outcome"] = "rejected"
                    record["error"] = f"http_{response.status_code}"
                elif response.status_code >= 400:
                    record["outcome"] = "client_error"
                    record["error"] = f"http_{response.status_code}"
                else:
                    last_event = None
                    received_tokens = [] if expected_tokens is not None else None
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        now = time.perf_counter()
                        event = json.loads(line)
                        if "error" in event:
                            record["outcome"] = "stream_error"
                            record["error"] = str(event["error"])
                            break
                        token_times.append((now - sent) * 1000.0)
                        if received_tokens is not None:
                            received_tokens.append(event["token_id"])
                        last_event = event
                    if record["outcome"] is None:
                        if last_event and last_event.get("finish_reason") in ("eos", "length"):
                            if expected_tokens is not None and received_tokens != expected_tokens:
                                record["outcome"] = "stream_error"
                                record["error"] = "output_mismatch"
                            else:
                                record["outcome"] = "complete"
                                record["finish_reason"] = last_event["finish_reason"]
                        else:
                            record["outcome"] = "stream_error"
                            record["error"] = "incomplete_stream"
    except TimeoutError:
        record["outcome"] = "timeout"
        record["error"] = "timeout"
    except httpx.HTTPError as exc:
        record["outcome"] = "request_error"
        record["error"] = type(exc).__name__

    end = time.perf_counter()
    record["end_ms"] = round((end - t0) * 1000.0, 3)
    record["e2e_ms"] = round((end - sent) * 1000.0, 3)
    record["output_tokens"] = len(token_times)
    if token_times:
        record["ttft_ms"] = round(token_times[0], 3)
        if len(token_times) > 1:
            itls = [b - a for a, b in zip(token_times, token_times[1:])]
            record["tpot_ms"] = round((token_times[-1] - token_times[0]) / (len(token_times) - 1), 3)
            record["itl_p50_ms"] = round(statistics.median(itls), 3)
            record["itl_p95_ms"] = round(percentile(itls, 0.95), 3)
            record["itl_max_ms"] = round(max(itls), 3)
    record["slo_met"] = check_slo(record, slo)
    return record


async def run_stage(client, rate_rps, duration_s, arrival, seed, prompt_shapes,
                    timeout_s, slo, trial, max_requests=None, drain_timeout_s=30.0, references=None):
    offsets = build_schedule(rate_rps, duration_s, arrival=arrival, seed=seed,
                             max_requests=max_requests)
    workload = build_workload(len(offsets), prompt_shapes=prompt_shapes, seed=seed)
    metrics_before_raw = await fetch_optional(client, "/metrics")
    cache_before_raw = await fetch_optional(client, "/cache")
    metrics_before = parse_prometheus_counters(metrics_before_raw) if metrics_before_raw else None
    cache_before = json.loads(cache_before_raw) if cache_before_raw else None

    t0 = time.perf_counter()
    tasks = [
        (i, offset, item, asyncio.create_task(send_request(
            client, i, item, offset, t0, timeout_s, slo,
            expected_tokens=(references.get((item["prompt_tokens_target"], item["max_new_tokens"]))
                             if references else None),
        )))
        for i, (offset, item) in enumerate(zip(offsets, workload, strict=True))
    ]
    _, pending = await asyncio.wait([t for _, _, _, t in tasks], timeout=duration_s + drain_timeout_s)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    results = []
    for req_id, offset, item, task in tasks:
        if task.done() and not task.cancelled():
            results.append(task.result())
        else:
            results.append({
                "id": req_id,
                "scheduled_ms": round(offset * 1000.0, 3),
                "sent_ms": round(offset * 1000.0, 3),
                "queue_lag_ms": 0.0,
                "prompt_tokens_target": item["prompt_tokens_target"],
                "max_new_tokens": item["max_new_tokens"],
                "status_code": None,
                "outcome": "timeout",
                "finish_reason": None,
                "output_tokens": 0,
                "ttft_ms": None,
                "tpot_ms": None,
                "e2e_ms": None,
                "itl_p50_ms": None,
                "itl_p95_ms": None,
                "itl_max_ms": None,
                "end_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "error": "drain_timeout",
                "slo_met": False,
            })
    results.sort(key=lambda r: r["id"])

    metrics_after_raw = await fetch_optional(client, "/metrics")
    cache_after_raw = await fetch_optional(client, "/cache")
    metrics_after = parse_prometheus_counters(metrics_after_raw) if metrics_after_raw else None
    cache_after = json.loads(cache_after_raw) if cache_after_raw else None

    summary = summarize_stage(results, duration_s, slo)
    summary.update({
        "trial": trial,
        "target_rps": rate_rps,
        "arrival": arrival,
        "seed": seed,
        "slo_goodput_fraction": slo.goodput_fraction,
        "slo_max_rejection_rate": slo.max_rejection_rate,
    })
    cache_delta = None
    if cache_before is not None and cache_after is not None:
        cache_delta = {
            k: cache_after[k] - cache_before[k]
            for k in ("requests", "hits", "reused_tokens", "evictions")
            if k in cache_before and k in cache_after
        }
        cache_delta["bytes_after"] = cache_after.get("bytes")
        cache_delta["budget_bytes"] = cache_after.get("budget_bytes")

    return {
        "summary": summary,
        "server_metrics_delta": metrics_delta(metrics_before, metrics_after),
        "cache_delta": cache_delta,
        "requests": results,
    }


async def wait_for_idle(client, timeout_s=10.0):
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        raw = await fetch_optional(client, "/health")
        if raw is None:
            return
        data = json.loads(raw)
        if data.get("active", 0) == 0 and data.get("queued", 0) == 0:
            return
        await asyncio.sleep(0.05)


async def verify_greedy_references(client, prompt_shapes):
    """Collect single-request greedy token IDs for each workload shape."""
    refs = {}
    for prompt_tokens, max_new_tokens in prompt_shapes:
        payload = {"prompt": " a" * prompt_tokens, "max_new_tokens": max_new_tokens, "temperature": 0}
        tokens = []
        async with client.stream("POST", "/generate", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise RuntimeError(f"Warmup reference failed: {event['error']}")
                tokens.append(event["token_id"])
        refs[(prompt_tokens, max_new_tokens)] = tokens
    return refs


async def run_benchmark(args):
    slo = SLO(
        ttft_ms=args.slo_ttft_ms,
        tpot_ms=args.slo_tpot_ms,
        e2e_ms=args.slo_e2e_ms,
        goodput_fraction=args.slo_goodput,
        max_rejection_rate=args.max_rejection_rate,
    )
    stack = ExitStack()
    revision = None
    if args.server_url:
        server_mode = "external_url"
        ctx = httpx.AsyncClient(base_url=args.server_url, trust_env=False, timeout=args.timeout)
    else:
        from engine import api
        from engine.decode import load_model
        from engine.smollm import REVISION as SMOLLM_REVISION, load_smollm

        server_mode = "in_process_loopback"
        os.environ["ENGINE_MODEL"] = args.model
        os.environ["KV_BACKEND"] = args.kv_backend
        os.environ["SCHED_POLICY"] = args.policy
        os.environ["SCHED_KV_TOKENS"] = str(args.kv_tokens)
        os.environ["SCHED_TOKEN_BUDGET"] = str(args.token_budget)
        os.environ["PREFIX_CACHE_MIB"] = str(args.prefix_cache_mib)
        os.environ["PUBLIC_DEMO"] = "0"
        if args.model == "distilgpt2":
            revision = DEFAULT_REVISION
            stack.enter_context(patch.object(
                api, "load_model", lambda: load_model(device=args.device, revision=DEFAULT_REVISION)
            ))
        else:
            revision = SMOLLM_REVISION
            stack.enter_context(patch.object(
                api, "load_smollm", lambda: load_smollm(device=args.device)
            ))
        ctx = local_server()

    stages = []
    engine_info = None
    model_dtype = None
    device_str = "unknown"
    prompt_token_counts = None
    with stack:
        async with ctx as client:
            raw_info = await fetch_optional(client, "/engine")
            engine_info = json.loads(raw_info) if raw_info else None
            references = await verify_greedy_references(client, args.shapes)
            if args.no_verify_outputs:
                references = None
            await wait_for_idle(client)

            if server_mode == "in_process_loopback":
                from engine.api import app
                scheduler = app.state.scheduler
                device_str = str(scheduler.model.device)
                model_dtype = str(scheduler.model.dtype)
                if args.device and scheduler.model.device.type != args.device:
                    raise RuntimeError(
                        f"Requested device {args.device} but scheduler loaded on {scheduler.model.device.type}"
                    )
                prompt_token_counts = {
                    f"{p}:{o}": len(scheduler.tokenizer.encode(" a" * p))
                    for p, o in args.shapes
                }
            else:
                device_str = engine_info.get("device") if engine_info else "unknown"

            for trial in range(1, args.trials + 1):
                order = list(args.rates)
                if trial % 2 == 0:
                    order.reverse()
                for rate in order:
                    seed = args.seed + trial * 1000 + int(rate * 10)
                    stage = await run_stage(
                        client,
                        rate_rps=rate,
                        duration_s=args.duration,
                        arrival=args.arrival,
                        seed=seed,
                        prompt_shapes=args.shapes,
                        timeout_s=args.timeout,
                        slo=slo,
                        trial=trial,
                        max_requests=args.max_requests,
                        references=references,
                    )
                    stages.append(stage)
                    s = stage["summary"]
                    ttft_p95 = s["ttft_ms"]["p95"] if s["ttft_ms"] else None
                    tpot_p95 = s["tpot_ms"]["p95"] if s["tpot_ms"] else None
                    print(
                        f"trial={trial} rate={rate:g} rps offered={s['offered']} completed={s['completed']} "
                        f"rejected={s['rejected']} good={s['good']} goodput={s['goodput_rps']:.2f} rps "
                        f"attain={s['slo_attainment']*100:.1f}% ttft_p95={ttft_p95} ms tpot_p95={tpot_p95} ms",
                        flush=True,
                    )
                    await wait_for_idle(client)
                    if args.cooldown > 0:
                        await asyncio.sleep(args.cooldown)

    saturation = find_saturation([st["summary"] for st in stages])
    return {
        "benchmark": "open_loop_load",
        "server_mode": server_mode,
        "engine": engine_info,
        "model": args.model if server_mode == "in_process_loopback" else (
            engine_info.get("model") if engine_info else None
        ),
        "revision": revision,
        "device": device_str,
        "dtype": model_dtype,
        "kv_backend": args.kv_backend if server_mode == "in_process_loopback" else None,
        "sched_policy": args.policy if server_mode == "in_process_loopback" else None,
        "sched_kv_tokens": args.kv_tokens if server_mode == "in_process_loopback" else None,
        "sched_token_budget": args.token_budget if server_mode == "in_process_loopback" else None,
        "prefix_cache_mib": args.prefix_cache_mib if server_mode == "in_process_loopback" else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "httpx": httpx.__version__,
        "peak_rss_bytes": peak_rss_bytes(),
        "workload": {
            "arrival": args.arrival,
            "rates_rps": args.rates,
            "duration_s": args.duration,
            "trials": args.trials,
            "cooldown_s": args.cooldown,
            "seed": args.seed,
            "prompt_unit": " a",
            "prompt_shapes": [list(s) for s in args.shapes],
            "actual_prompt_tokens": prompt_token_counts,
            "temperature": 0,
            "greedy_output_verified": not args.no_verify_outputs,
            "max_requests_per_stage": args.max_requests,
        },
        "slo": slo.as_dict(),
        "timing_boundaries": {
            "ttft_ms": "Client pre-POST to first complete NDJSON line (includes HTTP, tokenization, queueing, prefill).",
            "tpot_ms": "Mean client spacing between first and last token events (excludes first token).",
            "e2e_ms": "Client pre-POST to response stream close.",
            "goodput_rps": "Requests meeting all SLO thresholds divided by scheduled arrival window (duration_s).",
            "slo_attainment": "Good requests divided by all offered requests (rejections, errors, and timeouts count as failures).",
        },
        "saturation": saturation,
        "stages": stages,
    }


def format_summary(report):
    lines = []
    device = report.get("device") or "unknown"
    model = report.get("model") or "unknown"
    backend = report.get("kv_backend") or "external"
    slo = report.get("slo", {})
    lines.append(
        f"Model: {model} | Device: {device} | KV backend: {backend} | "
        f"Arrival: {report['workload']['arrival']} | Trials/rate: {report['workload']['trials']}"
    )
    lines.append(
        f"SLO: TTFT <= {slo.get('ttft_ms')} ms, TPOT <= {slo.get('tpot_ms')} ms, "
        f"attainment >= {slo.get('goodput_fraction', 0)*100:.0f}%, "
        f"rejection <= {slo.get('max_rejection_rate', 0)*100:.0f}%"
    )
    lines.append("")
    lines.append(
        "| Target RPS | Trials | Median goodput RPS | Median completed RPS | Median out tok/s | "
        "Median SLO attainment | Median rejection | Median TTFT p95 ms | Median TPOT p95 ms | Pass |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    sat = report.get("saturation") or {}
    for row in sat.get("per_rate", []):
        ttft = f"{row['median_ttft_p95_ms']:.1f}" if row["median_ttft_p95_ms"] is not None else "n/a"
        tpot = f"{row['median_tpot_p95_ms']:.1f}" if row["median_tpot_p95_ms"] is not None else "n/a"
        lines.append(
            f"| {row['target_rps']:g} | {row['trials']} | {row['median_goodput_rps']:.2f} | "
            f"{row['median_completed_rps']:.2f} | {row['median_output_tok_s']:.1f} | "
            f"{row['median_slo_attainment']*100:.1f}% | {row['median_rejection_rate']*100:.1f}% | "
            f"{ttft} | {tpot} | {'yes' if row['median_meets_slo'] else 'no'} |"
        )
    lines.append("")
    lines.append(
        f"Empirical bound: max_passing_rps={sat.get('max_passing_rps')}, "
        f"first_failing_rps={sat.get('first_failing_rps')}, "
        f"peak_goodput_rps={sat.get('peak_goodput_rps')} at {sat.get('peak_goodput_at_rps')} rps, "
        f"peak_completed_rps={sat.get('peak_completed_rps')} at {sat.get('peak_completed_at_rps')} rps."
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", type=Path, help="Summarize an existing raw JSON report offline")
    parser.add_argument("--server-url", help="Target an already-running inference server")
    parser.add_argument("--model", default="distilgpt2", choices=["distilgpt2", "smollm2-135m"])
    parser.add_argument("--device", choices=["cpu", "mps"], default=None)
    parser.add_argument("--kv-backend", choices=["dense", "paged"], default="paged")
    parser.add_argument("--policy", choices=["continuous", "fixed", "serial"], default="continuous")
    parser.add_argument("--kv-tokens", type=int, default=0)
    parser.add_argument("--token-budget", type=int, default=0)
    parser.add_argument("--prefix-cache-mib", type=int, default=0)
    parser.add_argument("--arrival", choices=["poisson", "deterministic"], default="poisson")
    parser.add_argument("--rates", type=parse_rates, default=[2.0, 5.0, 8.0, 12.0, 16.0])
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--cooldown", type=float, default=1.0)
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--shapes", type=parse_shapes, default=DEFAULT_PROMPT_SHAPES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-verify-outputs", action="store_true",
                        help="Skip exact greedy token equality checks against single-request warmup")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--slo-ttft-ms", type=float, default=500.0)
    parser.add_argument("--slo-tpot-ms", type=float, default=50.0)
    parser.add_argument("--slo-e2e-ms", type=float, default=None)
    parser.add_argument("--slo-goodput", type=float, default=0.90)
    parser.add_argument("--max-rejection-rate", type=float, default=0.05)
    parser.add_argument("--output", type=Path, help="Write raw JSON report to a new file path")
    args = parser.parse_args()

    if args.summarize:
        report = json.loads(args.summarize.read_text())
        print(format_summary(report))
        return

    if args.output and args.output.exists():
        parser.error("Choose a new output path")

    report = asyncio.run(run_benchmark(args))
    print("\n" + format_summary(report))
    if args.output:
        with args.output.open("x") as stream:
            json.dump(report, stream, separators=(",", ":"))
            stream.write("\n")


if __name__ == "__main__":
    main()
