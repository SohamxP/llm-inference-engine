"""Measure single-token appends to shared and exclusive DistilGPT2-sized KV tails."""
import argparse
import json
import platform
import time
from pathlib import Path

import torch

from engine.paged import PagedKVPool


def measure(device):
    pool = PagedKVPool(20, 16, 6, 12, 64, dtype=torch.float32, device=device)
    prefix = torch.ones((6, 2, 12, 63, 64), device=device)
    suffix = torch.zeros_like(prefix[..., :1, :])

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    samples = []
    for trial in range(21):
        for shared in (bool(trial % 2), not bool(trial % 2)):
            pool.create("retained")
            pool.append("retained", prefix)
            for row in range(4):
                pool.create(row, share_from="retained" if shared else None)
                if not shared:
                    pool.append(row, prefix)
            before = pool.stats()
            copied = pool.cow_bytes
            sync()
            start = time.perf_counter_ns()
            for row in range(4):
                pool.append(row, suffix)
            sync()
            elapsed = (time.perf_counter_ns() - start) / 1000
            after = pool.stats()
            expected = torch.cat([prefix, suffix], dim=-2)
            for row in range(4):
                if not torch.equal(pool.read(row), expected):
                    raise RuntimeError("Divergent KV after append")
                pool.release(row)
            if not torch.equal(pool.read("retained"), prefix):
                raise RuntimeError("Retained prefix changed")
            pool.release("retained")
            if trial:
                samples.append(dict(trial=trial, shared=shared, four_appends_us=elapsed,
                                    cow_bytes=pool.cow_bytes - copied,
                                    before=before, after=after))
    return dict(device=device, platform=platform.platform(), torch=str(torch.__version__),
                python=platform.python_version(), dtype="float32", layout=[6, 2, 12, 63, 64],
                threads=torch.get_num_threads(), page_tokens=16, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    report = measure(args.device)
    with args.output.open("x") as stream:
        json.dump(report, stream, separators=(",", ":"))
        stream.write("\n")
