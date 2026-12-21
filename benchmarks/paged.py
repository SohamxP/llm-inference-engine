"""Compare persistent cache storage under the churn benchmark's 13-request workload."""
import argparse
import json
import platform
import time
from pathlib import Path
from unittest.mock import patch

import torch
import transformers

from benchmarks.churn import workload
from engine.decode import load_model
from engine.paged import PagedBatchStorage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    revision = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
    model, tokenizer = load_model(args.device, revision=revision)
    base = tokenizer.encode("The future of artificial intelligence is")
    prompts = [base * 96] + [base * (i % 4 + 1) for i in range(12)]
    reference, _ = workload(model, prompts)
    samples = []
    for trial in range(5):  # Discard trial zero as warm-up for both modes.
        for paged in (bool(trial % 2), not bool(trial % 2)):
            start = time.perf_counter()
            actual, steps = workload(model, prompts, paged_rows=4 if paged else 0)
            elapsed = (time.perf_counter() - start) * 1000
            if actual != reference:
                raise RuntimeError("Paged/dense reference mismatch")
            if trial:
                samples.append(dict(trial=trial, paged=paged, total_ms=elapsed, step_ms=steps))

    # Separate instrumented pass so synchronization cannot skew paired timings.
    materialize_ms = []
    original = PagedBatchStorage.materialize

    def timed(storage, lengths):
        if args.device == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        result = original(storage, lengths)
        if args.device == "mps":
            torch.mps.synchronize()
        materialize_ms.append((time.perf_counter() - start) * 1000)
        return result

    with patch.object(PagedBatchStorage, "materialize", timed):
        actual, _ = workload(model, prompts, paged_rows=4)
        if actual != reference:
            raise RuntimeError("Profiled output mismatch")
    report = dict(device=args.device, platform=platform.platform(), python=platform.python_version(),
                  model="distilgpt2", revision=revision, dtype=str(model.dtype),
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  threads=torch.get_num_threads(), prompt_ids=base, input_lengths=list(map(len, prompts)),
                  output_lengths=list(map(len, reference)), block_size=16, samples=samples,
                  materialize_ms=materialize_ms)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
