"""Compare engine dense/paged continuous decoding against Hugging Face model.generate()."""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
import transformers

from engine.continuous import ContinuousBatch
from engine.decode import load_model
from engine.paged import PagedBatchStorage
from engine.prefix import PrefixCache

DEFAULT_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
SINGLE_SHAPES = ((16, 32), (192, 32))
MIXED_BATCH = ((6, 32), (32, 24), (96, 16), (16, 32))


def sync_device(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(p * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def run_hf_single(model, tokenizer, prompt_ids: list[int], max_new_tokens: int):
    """Independent Hugging Face generate() baseline for one request (excluding tokenization)."""
    device = model.device
    ids = torch.tensor([prompt_ids], device=device)
    mask = torch.ones_like(ids)
    sync_device(device)
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=None,
        )
    sync_device(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    tokens = output[0, len(prompt_ids):].tolist()
    return tokens, elapsed_ms


def run_hf_batch(model, tokenizer, prompts: list[list[int]], limits: list[int]):
    """Independent Hugging Face static padded batch generate() baseline.

    Uses left padding and runs all rows to max(limits), trimming each row to its
    requested output limit for output verification and throughput accounting.
    """
    device = model.device
    width = max(len(p) for p in prompts)
    eos = tokenizer.eos_token_id
    ids = torch.tensor([[eos] * (width - len(p)) + p for p in prompts], device=device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    max_limit = max(limits)
    sync_device(device)
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=max_limit,
            do_sample=False,
            use_cache=True,
            pad_token_id=eos,
            eos_token_id=None,
        )
    sync_device(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    rows = [output[i, width:width + limit].tolist() for i, limit in enumerate(limits)]
    # In static batched generate(), every row waits until max_limit finishes.
    return rows, elapsed_ms, [elapsed_ms] * len(limits)


def run_engine_group(model, prompts: list[list[int]], limits: list[int], *, paged: bool):
    """Run our engine ContinuousBatch decoder (dense or paged) on identical prompt IDs."""
    device = model.device
    storage = PagedBatchStorage(model, len(prompts), token_capacity=0) if paged else None
    prefixes = PrefixCache(0)
    group = ContinuousBatch(model, prefixes, storage=storage)
    active = [(i, prompts[i], limits[i]) for i in range(len(prompts))]
    outputs = [[] for _ in prompts]
    finished_ms = [0.0] * len(prompts)
    first_ms = [None] * len(prompts)

    sync_device(device)
    start = time.perf_counter()
    keep = []
    new_prompts = [p for _, p, _ in active]
    while active:
        temps = [0.0] * len(active)
        gens = [None] * len(active)
        tokens = group.advance(keep, new_prompts, temps, gens)
        sync_device(device)
        now_ms = (time.perf_counter() - start) * 1000.0
        next_active = []
        next_keep = []
        for slot, ((req_idx, prompt, limit), token) in enumerate(zip(active, tokens, strict=True)):
            outputs[req_idx].append(token)
            if first_ms[req_idx] is None:
                first_ms[req_idx] = now_ms
            if len(outputs[req_idx]) >= limit:
                finished_ms[req_idx] = now_ms
            else:
                next_active.append((req_idx, prompt, limit))
                next_keep.append(slot)
        active = next_active
        keep = next_keep
        new_prompts = []
    total_ms = (time.perf_counter() - start) * 1000.0
    return outputs, total_ms, finished_ms, first_ms


def summarize_samples(samples: list[dict]) -> dict:
    by_case = {}
    for s in samples:
        by_case.setdefault((s["workload"], s["mode"]), []).append(s)
    summary = []
    for (workload, mode), rows in sorted(by_case.items()):
        totals = [r["total_ms"] for r in rows]
        tok_rates = [r["output_tokens"] / (r["total_ms"] / 1000.0) for r in rows]
        req_completions = [ms for r in rows for ms in r["per_request_ms"]]
        first_times = [ms for r in rows for ms in (r.get("first_token_ms") or []) if ms is not None]
        summary.append({
            "workload": workload,
            "mode": mode,
            "trials": len(rows),
            "total_p50_ms": round(statistics.median(totals), 2),
            "total_p95_ms": round(percentile(totals, 0.95), 2),
            "req_p50_ms": round(statistics.median(req_completions), 2),
            "req_p95_ms": round(percentile(req_completions, 0.95), 2),
            "first_p50_ms": round(statistics.median(first_times), 2) if first_times else None,
            "throughput_p50_tok_s": round(statistics.median(tok_rates), 2),
            "output_tokens": rows[0]["output_tokens"],
        })
    return {"rows": summary}


def format_table(report: dict) -> str:
    lines = [
        f"Model: {report['model']} ({report['revision'][:8]}) | Device: {report['device']} | Dtype: {report['dtype']}",
        f"Transformers: {report['transformers']} | PyTorch: {report['torch']} | Trials/mode: {report['trials']}",
        "",
        "| Workload | Mode | Trials | Total p50 / p95 ms | Req p50 / p95 ms | First p50 ms | Out tok/s |",
        "|:---|:---|---:|---:|---:|---:|---:|",
    ]
    for row in report["summary"]["rows"]:
        first = f"{row['first_p50_ms']:.2f}" if row["first_p50_ms"] is not None else "n/a"
        lines.append(
            f"| {row['workload']} | {row['mode']} | {row['trials']} | "
            f"{row['total_p50_ms']:.2f} / {row['total_p95_ms']:.2f} | "
            f"{row['req_p50_ms']:.2f} / {row['req_p95_ms']:.2f} | {first} | "
            f"{row['throughput_p50_tok_s']:.2f} |"
        )
    return "\n".join(lines)


def run_benchmark(device: str, trials: int, revision: str = DEFAULT_REVISION) -> dict:
    model, tokenizer = load_model(device=device, revision=revision)
    modes = ("hf_generate", "engine_dense", "engine_paged")
    samples = []

    # 1. Single-request baselines matching exact tokenized prompts and output lengths.
    for prompt_len, out_len in SINGLE_SHAPES:
        prompt_ids = tokenizer.encode(" a" * prompt_len)
        assert len(prompt_ids) == prompt_len
        label = f"single_{prompt_len}x{out_len}"
        ref_tokens, _ = run_hf_single(model, tokenizer, prompt_ids, out_len)
        # Warm up every mode once.
        for mode in modes:
            if mode == "hf_generate":
                toks, _ = run_hf_single(model, tokenizer, prompt_ids, out_len)
            else:
                out, _, _, _ = run_engine_group(model, [prompt_ids], [out_len], paged=(mode == "engine_paged"))
                toks = out[0]
            if toks != ref_tokens:
                raise RuntimeError(f"Greedy mismatch for {label} in {mode}")

        for trial in range(1, trials + 1):
            order = modes[trial % len(modes):] + modes[:trial % len(modes)]
            for mode in order:
                if mode == "hf_generate":
                    toks, elapsed = run_hf_single(model, tokenizer, prompt_ids, out_len)
                    per_req, first = [elapsed], None
                else:
                    out, elapsed, per_req, first = run_engine_group(
                        model, [prompt_ids], [out_len], paged=(mode == "engine_paged")
                    )
                    toks = out[0]
                if toks != ref_tokens:
                    raise RuntimeError(f"Greedy mismatch for {label} in {mode} trial {trial}")
                samples.append({
                    "workload": label,
                    "mode": mode,
                    "trial": trial,
                    "total_ms": round(elapsed, 3),
                    "per_request_ms": [round(x, 3) for x in per_req],
                    "first_token_ms": [round(x, 3) for x in first] if first else None,
                    "output_tokens": out_len,
                })

    # 2. Mixed batch of 4: HF static padded batch vs engine continuous dense/paged.
    prompts = [tokenizer.encode(" a" * p) for p, _ in MIXED_BATCH]
    limits = [o for _, o in MIXED_BATCH]
    total_out = sum(limits)
    label = "mixed_batch4"
    # Verify HF batch matches independent single-request HF greedy outputs.
    single_refs = [run_hf_single(model, tokenizer, p, o)[0] for p, o in zip(prompts, limits, strict=True)]
    batch_refs, _, _ = run_hf_batch(model, tokenizer, prompts, limits)
    # Use engine dense/paged equality check against HF single-request reference (left-padded batch
    # generate in transformers can match or occasionally tie-break on float32 rounding).
    for mode in modes:
        if mode == "hf_generate":
            out, _, _ = run_hf_batch(model, tokenizer, prompts, limits)
        else:
            out, _, _, _ = run_engine_group(model, prompts, limits, paged=(mode == "engine_paged"))
        if mode != "hf_generate" and out != single_refs:
            raise RuntimeError(f"Greedy mismatch vs HF single reference for {label} in {mode}")

    hf_batch_matches_single = batch_refs == single_refs

    for trial in range(1, trials + 1):
        order = modes[trial % len(modes):] + modes[:trial % len(modes)]
        for mode in order:
            if mode == "hf_generate":
                out, elapsed, per_req = run_hf_batch(model, tokenizer, prompts, limits)
                first = None
                if out != batch_refs:
                    raise RuntimeError(f"HF batch output non-deterministic in trial {trial}")
            else:
                out, elapsed, per_req, first = run_engine_group(
                    model, prompts, limits, paged=(mode == "engine_paged")
                )
                if out != single_refs:
                    raise RuntimeError(f"Greedy mismatch for {label} in {mode} trial {trial}")
            samples.append({
                "workload": label,
                "mode": mode,
                "trial": trial,
                "total_ms": round(elapsed, 3),
                "per_request_ms": [round(x, 3) for x in per_req],
                "first_token_ms": [round(x, 3) for x in first] if first else None,
                "output_tokens": total_out,
            })

    summary = summarize_samples(samples)
    return {
        "benchmark": "external_reference_comparison",
        "reference_engine": "huggingface_transformers_generate",
        "unavailable_engines": {
            "vllm": "not_installed (typically requires Linux + CUDA)",
            "sglang": "not_installed (typically requires Linux + CUDA)",
            "mlx_lm": "not_installed",
            "llama_cpp": "not_installed",
        },
        "model": "distilgpt2",
        "revision": revision,
        "device": str(model.device),
        "dtype": str(model.dtype),
        "trials": trials,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "workloads": {
            "single_shapes": [list(s) for s in SINGLE_SHAPES],
            "mixed_batch4": [list(s) for s in MIXED_BATCH],
            "prompt_unit": " a",
            "eos_disabled_for_fixed_length": True,
            "greedy_match_engine_vs_hf_single": True,
            "greedy_match_hf_batch_vs_hf_single": hf_batch_matches_single,
        },
        "timing_boundaries": {
            "total_ms": "Device-synchronized wall time from call start to last output token (excludes loading, tokenization, HTTP).",
            "per_request_ms": "Request completion time inside batch; HF static generate blocks all rows until max(limits).",
            "first_token_ms": "Engine-only time to first step output (HF generate returns full sequence synchronously).",
        },
        "summary": summary,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", type=Path, help="Summarize an existing raw JSON report offline")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--output", type=Path, help="Write raw JSON report to a new file path")
    args = parser.parse_args()

    if args.summarize:
        report = json.loads(args.summarize.read_text())
        print(format_table(report))
        return

    if args.output and args.output.exists():
        parser.error("Choose a new output path")

    report = run_benchmark(device=args.device, trials=args.trials)
    print(format_table(report))
    if args.output:
        with args.output.open("x") as stream:
            json.dump(report, stream, separators=(",", ":"))
            stream.write("\n")


if __name__ == "__main__":
    main()
