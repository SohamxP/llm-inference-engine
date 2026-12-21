"""Open-loop local admission comparison with identical offered arrivals."""
import argparse
import asyncio
import json
import os
import platform
import time
from pathlib import Path

import torch
import transformers
from fastapi import HTTPException

from engine.api import Generation, Scheduler
from engine.decode import load_model, steps


async def replay(model, tokenizer, policy, cases, expected):
    os.environ["SCHED_POLICY"] = "continuous" if policy == "chunked" else policy
    os.environ["SCHED_TOKEN_BUDGET"] = "32" if policy == "chunked" else "0"
    scheduler = Scheduler(model, tokenizer)
    records, indices, turns = [], {}, []
    start = time.perf_counter()

    def trace(active, work, tokens):
        if model.device.type == "mps":
            torch.mps.synchronize()
        reserved = scheduler.reserved_slots(active)
        assert reserved <= scheduler.kv_limit
        turns.append(dict(ms=(time.perf_counter() - start) * 1000, reserved=reserved,
                          work=[[indices[active[i]], phase, n] for i, phase, n in work]))
        if indices[active[0]] == 0 and not active[0].cancelled.is_set():
            scheduler.cancel(active[0])

    scheduler.trace = trace
    worker = asyncio.create_task(scheduler.run())
    try:
        for i, (due, length, count) in enumerate(cases):
            delay = start + due / 1000 - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            record = dict(id=i, submitted_ms=(time.perf_counter() - start) * 1000)
            records.append(record)
            try:
                job = scheduler.submit(Generation(prompt=" a" * length, max_new_tokens=count))
            except HTTPException as exc:
                if exc.status_code != 503:
                    raise
                record["outcome"] = "overload"
                continue
            indices[job] = i
            if i == 15:
                scheduler.cancel(job)
        async with asyncio.timeout(30):
            while not all(job.finished for job in indices):
                await asyncio.sleep(.002)
        for job, i in indices.items():
            record = records[i]
            if job.started is not None:
                record.update(wait_ms=(job.started - job.admitted) * 1000, bypasses=job.bypasses)
            if job.cancelled.is_set():
                record["outcome"] = "cancelled"
            else:
                if job.generated != expected[i]:
                    raise RuntimeError(f"Incorrect output for request {i}")
                record["outcome"] = "complete"
        assert {i for job, i in indices.items() if job.cancelled.is_set()} == {0, 15}
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
    return dict(policy=policy, requests=records, turns=turns)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    os.environ.update(PREFIX_CACHE_MIB="0", KV_BACKEND="paged", SCHED_KV_TOKENS="192", PUBLIC_DEMO="0")
    revision = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
    model, tokenizer = load_model(args.device, revision=revision)
    shapes = [(96, 6), (112, 5), (6, 8), (16, 4), (32, 6), (8, 4)]
    cases = [(max(0, i - 19) * 25, *shapes[i % len(shapes)]) for i in range(44)]
    refs = {}
    for length, limit in shapes:
        ids = torch.tensor([tokenizer.encode(" a" * length)], device=model.device)
        assert ids.size(1) == length
        refs[length, limit] = []
        for token, _ in steps(model, ids, limit):
            refs[length, limit].append(token.item())
            if token.item() == tokenizer.eos_token_id:
                break
    expected = [refs[n, k] for _, n, k in cases]
    policies = ["serial", "fixed", "continuous", "chunked"]
    samples = []
    for trial in range(5):
        order = policies[trial % 4:] + policies[:trial % 4]
        for policy in order:
            run = await replay(model, tokenizer, policy, cases, expected)
            if trial:
                samples.append(dict(trial=trial, **run))
    data = dict(model="distilgpt2", revision=revision, device=str(model.device), dtype=str(model.dtype),
                python=platform.python_version(), platform=platform.platform(), torch=str(torch.__version__),
                transformers=transformers.__version__, prompt_unit=" a", kv_slots=192, page_size=16,
                cases=cases, samples=samples)
    with args.output.open("x") as stream:
        json.dump(data, stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    asyncio.run(main())
