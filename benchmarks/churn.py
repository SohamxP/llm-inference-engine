"""Time a steady long request sharing a batch with short-lived neighbors."""
import argparse
import statistics
import time

import torch

from engine.continuous import ContinuousBatch
from engine.decode import load_model, steps


def workload(model, prompts, *, paged_rows=0, storage=None):
    group = ContinuousBatch(model, paged_rows=paged_rows, storage=storage)
    histories = [[] for _ in prompts]
    active = []
    keep = []
    cursor = previous = 0
    timings = {"stable": [], "replace": [], "shrink": []}
    for step in range(24):
        end = min(cursor + 4 - len(active), len(prompts))
        active.extend(range(cursor, end))
        start = time.perf_counter()
        tokens = group.advance(keep, prompts[cursor:end], [0.] * len(active))
        elapsed = (time.perf_counter() - start) * 1000
        if step:
            mode = "replace" if cursor < end else "shrink" if len(keep) < previous else "stable"
            timings[mode].append(elapsed)
        cursor = end
        previous = len(active)
        keep = []
        for row, (idx, token) in enumerate(zip(active, tokens, strict=True)):
            histories[idx].append(token)
            if len(histories[idx]) < (24 if idx == 0 else 2 + idx % 3):
                keep.append(row)
        active = [active[i] for i in keep]
    return histories, timings


def profile_cpu(model, prompts):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True) as trace:
        workload(model, prompts)
    for op in ("aten::cat", "aten::index_select"):
        events = [e for e in trace.events() if e.name == op]
        print(op, len(events), "calls", sum(e.cpu_memory_usage for e in events) / 2**20, "MiB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"])
    parser.add_argument("--profile", action="store_true", help="Profile CPU tensor allocations")
    args = parser.parse_args()
    if args.profile and args.device == "mps":
        parser.error("Allocation profiling requires CPU")
    model, tokenizer = load_model("cpu" if args.profile else args.device)
    base = tokenizer.encode("The future of artificial intelligence is")
    prompts = [base * 96] + [base * (i % 4 + 1) for i in range(12)]
    if args.profile:
        profile_cpu(model, prompts)
        return
    outputs, _ = workload(model, prompts)
    if list(map(len, outputs)) != [24] + [2 + i % 3 for i in range(1, 13)]:
        raise RuntimeError("Incomplete request")
    for prompt, row in zip(prompts, outputs, strict=True):
        ids = torch.tensor([prompt], device=model.device)
        expected = [token.item() for token, _ in steps(model, ids, len(row))]
        if row != expected:
            raise RuntimeError("Token mismatch")
    runs = []
    for _ in range(8):
        actual, times = workload(model, prompts)
        if actual != outputs:
            raise RuntimeError("Unstable output")
        runs.append(times)
    print(model.device, "median ms excluding initial prefill")
    for mode in runs[0]:
        print(mode, statistics.median(t for run in runs for t in run[mode]))
    print("total", statistics.median(sum(map(sum, run.values())) for run in runs))


if __name__ == "__main__":
    main()
