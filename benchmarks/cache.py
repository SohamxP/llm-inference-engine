import argparse
import json
import math
import platform
import subprocess
from pathlib import Path
import statistics
import time

import torch
import transformers

from engine.decode import load_model, steps


def run(model, ids, count, cached):
    def now():
        if ids.device.type == "mps":
            torch.mps.synchronize()
        return time.perf_counter()

    tokens = []
    start = now()
    for token, cache in steps(model, ids, count, cached=cached):
        tokens.append(token)
        if len(tokens) == 1:
            first = now()
    end = now()
    return torch.cat(tokens, 1), cache, (
        (first - start) * 1000, (end - first) * 1000 / (count - 1),
        (end - start) * 1000, count / (end - start),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"])
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--output", type=Path, help="New JSON file for raw samples")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("output already exists")
    if args.runs < 1:
        parser.error("runs must be positive")
    revision = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
    model, tokenizer = load_model(args.device, revision=revision)
    samples = []
    prompt_text = "The future of artificial intelligence is"
    print(model.device, model.dtype, args.runs, "runs per mode, 32 new tokens")
    prompt = tokenizer.encode(prompt_text)
    for repeats in (1, 8, 32):
        ids = torch.tensor([prompt * repeats], device=model.device)
        results = {False: [], True: []}
        reference = None
        for cached in results:
            run(model, ids, 4, cached)
        for i in range(args.runs):
            for cached in (bool(i % 2), not bool(i % 2)):
                tokens, cache, metrics = run(model, ids, 32, cached)
                if reference is None:
                    reference = tokens
                if not torch.equal(tokens, reference):
                    raise RuntimeError(f"Token mismatch for {ids.size(1)} prompt tokens")
                results[cached].append(metrics)
                samples.append(dict(trial=i + 1, cached=cached, prompt_tokens=ids.size(1),
                                    ttft_ms=metrics[0], decode_ms_per_token=metrics[1],
                                    total_ms=metrics[2], tokens_per_second=metrics[3]))
                if cached and i == 0:
                    tensors = [t for layer in cache.layers for t in (layer.keys, layer.values)]
                    print(ids.size(1), "prompt tokens, KV shape", tuple(tensors[0].shape),
                          "bytes", sum(t.nbytes for t in tensors))
                del cache
        for cached, rows in results.items():
            print("cached" if cached else "uncached", "median/p95")
            for name, values in zip(("TTFT ms", "decode ms/token", "total ms", "tokens/s"), zip(*rows)):
                print(name, f"{statistics.median(values):.2f}/{sorted(values)[math.ceil(.95 * len(values))-1]:.2f}")
        if model.device.type == "mps":
            print("MPS allocated bytes after runs", torch.mps.current_allocated_memory())

    if args.output:
        hardware = platform.machine()
        if platform.system() == "Darwin":
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True)
            hardware = chip.stdout.strip() or hardware
        report = dict(model="distilgpt2", revision=revision, hardware=hardware,
                      platform=platform.platform(), python=platform.python_version(),
                      torch=str(torch.__version__), transformers=transformers.__version__,
                      threads=torch.get_num_threads(), device=str(model.device), dtype=str(model.dtype),
                      prompt=prompt_text, prompt_ids=prompt, repeats=[1, 8, 32], batch_size=1,
                      new_tokens=32, warmup_tokens_per_mode=4, runs_per_mode=args.runs,
                      samples=samples)
        with args.output.open("x") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
