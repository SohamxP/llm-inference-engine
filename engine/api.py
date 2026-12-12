import asyncio
import json
import logging
import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from threading import Event
from time import perf_counter

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from engine.continuous import ContinuousBatch
from engine.decode import load_model
from engine.prefix import PrefixCache
from engine.metrics import Metrics


class Generation(BaseModel):
    prompt: str = Field(min_length=1, max_length=4096)
    max_new_tokens: int = Field(default=32, ge=1, le=128)
    temperature: float = Field(default=0, ge=0, le=2)
    seed: int | None = Field(default=None, strict=True, ge=0, le=2**32 - 1)


@dataclass(eq=False)
class Job:
    ids: list[int]
    options: Generation
    generator: torch.Generator | None = None
    admitted: float = field(default_factory=perf_counter)
    finished: bool = False
    generated: list[int] = field(default_factory=list)
    events: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(129))
    cancelled: Event = field(default_factory=Event)


class Scheduler:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.prefixes = PrefixCache(budget=int(os.getenv("PREFIX_CACHE_MIB", "64")) * 1024**2)
        self.waiting = OrderedDict()
        self.ready = asyncio.Event()
        self.active = 0
        self.metrics = Metrics(self)

    def submit(self, options):
        ids = self.tokenizer.encode(options.prompt)
        # Continuous batching trims shared padding as longer rows finish.
        available = self.model.config.n_positions - options.max_new_tokens
        if not ids or len(ids) > available:
            raise HTTPException(422, f"Prompt must contain 1 to {available} tokens for this output limit")
        job = Job(ids, options)
        if len(self.waiting) >= 16:
            self.metrics.outcomes.labels("rejected").inc()
            raise HTTPException(503, "Generation queue full")
        if options.seed is not None and options.temperature > 0:
            job.generator = torch.Generator(device=self.model.device).manual_seed(options.seed)
        self.waiting[job] = None
        self.ready.set()
        return job

    def finish(self, job, outcome):
        if job.finished:
            return
        job.finished = True
        self.metrics.outcomes.labels(outcome).inc()
        if outcome in ("eos", "length"):
            self.metrics.duration.observe(perf_counter() - job.admitted)

    def cancel(self, job):
        self.finish(job, "cancelled")
        job.cancelled.set()
        self.waiting.pop(job, None)
        if not self.waiting:
            self.ready.clear()

    async def run(self):
        survivors = []
        while True:
            survivors = [(i, j) for i, j in survivors if not j.cancelled.is_set()]
            keep = [i for i, _ in survivors]
            jobs = [j for _, j in survivors]
            if not jobs:
                group = ContinuousBatch(self.model, self.prefixes)
                self.active = 0
                await self.ready.wait()
                await asyncio.sleep(.005)
            while len(jobs) < 4 and self.waiting:
                arrival, _ = self.waiting.popitem(last=False)
                self.metrics.wait.observe(perf_counter() - arrival.admitted)
                jobs.append(arrival)
            if not self.waiting:
                self.ready.clear()
            if not jobs:
                continue
            self.active = len(jobs)
            survivors = []
            try:
                tokens = await asyncio.to_thread(
                    group.advance, keep, [j.ids for j in jobs[len(keep):]],
                    [j.options.temperature for j in jobs], [j.generator for j in jobs],
                )
                for i, (job, token) in enumerate(zip(jobs, tokens, strict=True)):
                    if job.cancelled.is_set():
                        continue
                    job.generated.append(token)
                    reason = None
                    if token == self.tokenizer.eos_token_id:
                        reason = "eos"
                    elif len(job.generated) == job.options.max_new_tokens:
                        reason = "length"
                    event = {"token_id": token, "finish_reason": reason}
                    if reason:
                        event["text"] = self.tokenizer.decode(job.generated, skip_special_tokens=True)
                    else:
                        survivors.append((i, job))
                    job.events.put_nowait(event)
                    self.metrics.tokens.inc()
                    if len(job.generated) == 1:
                        self.metrics.first.observe(perf_counter() - job.admitted)
                    if reason:
                        self.finish(job, reason)
            except Exception:
                logging.exception("Batch generation failed")
                survivors = []
                for job in jobs:
                    if not job.finished and not job.cancelled.is_set():
                        self.finish(job, "error")
                        job.events.put_nowait({"error": "Generation failed"})


@asynccontextmanager
async def lifespan(app):
    scheduler = Scheduler(*load_model())
    app.state.scheduler = scheduler
    worker = asyncio.create_task(scheduler.run())
    try:
        yield
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


# Allow 4096 JSON-escaped supplementary characters plus request fields.
MAX_BODY_BYTES = 64 * 1024
app = FastAPI(lifespan=lifespan, max_body_size=MAX_BODY_BYTES)


@app.get("/health")
async def health():
    scheduler = app.state.scheduler
    return {"queued": len(scheduler.waiting), "active": scheduler.active}


@app.get("/metrics", response_class=Response)
async def metrics():
    data = generate_latest(app.state.scheduler.metrics.registry)
    return Response(data, headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.get("/cache")
async def cache_stats():
    cache = app.state.scheduler.prefixes
    return {"requests": cache.requests, "hits": cache.hits, "reused_tokens": cache.reused,
            "bytes": cache.bytes, "budget_bytes": cache.budget, "evictions": cache.evictions}


@app.post("/generate")
async def generate(options: Generation, request: Request):
    scheduler = app.state.scheduler
    job = scheduler.submit(options)

    async def events():
        try:
            while not await request.is_disconnected():
                try:
                    event = await asyncio.wait_for(job.events.get(), timeout=.1)
                except TimeoutError:
                    continue
                yield json.dumps(event) + "\n"
                if event.get("finish_reason") or "error" in event:
                    return
        finally:
            scheduler.cancel(job)

    return StreamingResponse(events(), media_type="application/x-ndjson")
