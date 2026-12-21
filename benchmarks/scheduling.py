"""Replay a mixed burst through the real worker, excluding HTTP and model loading."""
import argparse
import asyncio
import json
import os
import platform
import time
from pathlib import Path

import torch
import transformers

from engine.api import Generation, Scheduler
from engine.decode import load_model, steps


async def burst(model, tokenizer, prompts, limits, budget, expected):
    os.environ["SCHED_TOKEN_BUDGET"] = str(budget)
    scheduler = Scheduler(model, tokenizer)
    if model.device.type == "mps":
        torch.mps.synchronize()
    start = time.perf_counter()
    jobs = [scheduler.submit(Generation(prompt=p, max_new_tokens=n))
            for p, n in zip(prompts, limits, strict=True)]
    indices = {job: i for i, job in enumerate(jobs)}
    trace = []

    def record(active, work, tokens):
        if model.device.type == "mps":
            torch.mps.synchronize()
        trace.append(dict(ms=(time.perf_counter() - start) * 1000,
                          work=[[indices[active[i]], phase, count] for i, phase, count in work],
                          emitted=[indices[j] for j, t in zip(active, tokens) if t is not None]))
    scheduler.trace = record
    worker = asyncio.create_task(scheduler.run())
    try:
        for job, reference in zip(jobs, expected):
            for token in reference:
                event = await asyncio.wait_for(job.events.get(), 30)
                if event.get("token_id") != token:
                    raise RuntimeError("Output differs from independent greedy decoding")
            if job.generated != reference or not job.finished:
                raise RuntimeError("Incomplete stream")
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
    return dict(budget=budget, trace=trace)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    os.environ.update(PREFIX_CACHE_MIB="0", KV_BACKEND="dense", PUBLIC_DEMO="0",
                      SCHED_POLICY="continuous", SCHED_KV_TOKENS="0")
    revision = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
    model, tokenizer = load_model(args.device, revision=revision)
    prompts = [" a" * n for n in (6, 192, 12, 96, 256, 8, 48, 16)]
    limits = [12, 4, 8, 6, 4, 8, 6, 8]
    expected = []
    for prompt, limit in zip(prompts, limits):
        ids = torch.tensor([tokenizer.encode(prompt)], device=model.device)
        row = []
        for token, _ in steps(model, ids, limit):
            row.append(token.item())
            if row[-1] == tokenizer.eos_token_id:
                break
        expected.append(row)
    samples = []
    for trial in range(5):
        for budget in ((32, 0) if trial % 2 else (0, 32)):
            sample = await burst(model, tokenizer, prompts, limits, budget, expected)
            if trial:
                samples.append(dict(trial=trial, **sample))
    report = dict(model="distilgpt2", revision=revision, device=str(model.device), dtype=str(model.dtype),
                  python=platform.python_version(), platform=platform.platform(), torch=str(torch.__version__),
                  transformers=transformers.__version__, prompt_unit=" a", input_tokens=[
                      len(tokenizer.encode(p)) for p in prompts], limits=limits, samples=samples)
    with args.output.open("x") as stream:
        json.dump(report, stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    asyncio.run(main())
