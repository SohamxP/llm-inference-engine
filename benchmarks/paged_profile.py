"""Attribute MPS cache operations during the 13-request SmolLM2 turnover workload."""
import argparse
import json
import platform
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import transformers

from benchmarks.churn import workload
from engine.paged import PagedBatchStorage, PagedKVPool
from engine.smollm import MODEL_ID, REVISION, load_smollm


def profile(run):
    totals = {}

    def instrument(owner, name, label):
        original = getattr(owner, name)
        stats = totals[label] = dict(calls=0, prior_wait_ms=0., call_ms=0., trailing_wait_ms=0.)

        def measured(*args, **kwargs):
            start = time.perf_counter()
            torch.mps.synchronize()
            ready = time.perf_counter()
            output = original(*args, **kwargs)
            returned = time.perf_counter()
            torch.mps.synchronize()
            done = time.perf_counter()
            stats["calls"] += 1
            stats["prior_wait_ms"] += (ready - start) * 1000
            stats["call_ms"] += (returned - ready) * 1000
            stats["trailing_wait_ms"] += (done - returned) * 1000
            return output

        return patch.object(owner, name, measured)

    with ExitStack() as stack:
        for owner, name, label in (
            (PagedKVPool, "read", "gather"), (torch.nn.functional, "pad", "padding"),
            (torch.Tensor, "repeat_interleave", "kv_expansion"),
            (PagedBatchStorage, "append_cache", "append"), (torch.Tensor, "tolist", "host_read"),
        ):
            stack.enter_context(instrument(owner, name, label))
        run()
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    model, tokenizer = load_smollm("mps")
    base = tokenizer.encode("The future of artificial intelligence is")
    prompts = [base * 96] + [base * (i % 4 + 1) for i in range(12)]
    expected, _ = workload(model, prompts)

    def run():
        torch.mps.synchronize()
        start = time.perf_counter()
        storage = PagedBatchStorage(model, 4, token_capacity=2048)
        outputs, steps = workload(model, prompts, storage=storage)
        torch.mps.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        if outputs != expected:
            raise RuntimeError("Dense reference mismatch")
        return dict(total_ms=elapsed, step_ms=steps)

    def expanded(query, key, value, allowed, groups):
        # Reference execution from 0a7d757.
        return torch.nn.functional.scaled_dot_product_attention(
            query, key.repeat_interleave(groups, dim=1), value.repeat_interleave(groups, dim=1),
            attn_mask=allowed)

    profiles, samples = {}, []
    for trial in range(7):
        for baseline in (bool(trial % 2), not bool(trial % 2)):
            mode = "expanded" if baseline else "grouped_decode"
            override = patch("engine.smollm.grouped_attention", expanded) if baseline else nullcontext()
            with override:
                measured = run()
                if trial:
                    samples.append(dict(trial=trial, mode=mode, **measured))
                else:
                    profiles[mode] = profile(run)
    report = dict(model=MODEL_ID, revision=REVISION, torch=str(torch.__version__),
                  transformers=transformers.__version__, platform=platform.platform(),
                  device="mps", dtype=str(model.dtype), prompt_ids=base, kv_slots=2048,
                  input_lengths=list(map(len, prompts)), output_ids=expected, profiles=profiles, samples=samples)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
