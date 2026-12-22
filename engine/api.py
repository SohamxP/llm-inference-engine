import asyncio
import json
import logging
import math
import os
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from time import perf_counter

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from engine.chunked import ChunkedBatch
from engine.continuous import ContinuousBatch
from engine.decode import load_model
from engine.smollm import SmolLMDecoder, load_smollm
from engine.prefix import PrefixCache
from engine.paged import PagedBatchStorage, PagedPrefixCache
from engine.metrics import Metrics
from engine.tracing import SpanBuffer, TraceContext, start_context


class Generation(BaseModel):
    prompt: str = Field(min_length=1, max_length=4096)
    max_new_tokens: int = Field(default=32, strict=True, ge=1, le=128)
    temperature: float = Field(default=0, strict=True, allow_inf_nan=False, ge=0, le=2)
    seed: int | None = Field(default=None, strict=True, ge=0, le=2**32 - 1)


@dataclass(eq=False)
class Job:
    ids: list[int]
    options: Generation
    generator: torch.Generator | None = None
    admitted: float = field(default_factory=perf_counter)
    started: float | None = None
    bypasses: int = 0
    finished: bool = False
    generated: list[int] = field(default_factory=list)
    events: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(129))
    cancelled: Event = field(default_factory=Event)
    first_token_at: float | None = None
    outcome: str | None = None
    trace_ctx: TraceContext | None = None


class Scheduler:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.public = os.getenv("PUBLIC_DEMO") == "1"
        backend = os.getenv("KV_BACKEND", "dense")
        if backend not in ("dense", "paged"):
            raise ValueError("KV_BACKEND must be dense or paged")
        self.kv_limit = int(os.getenv("SCHED_KV_TOKENS", "2048" if isinstance(model, SmolLMDecoder) else "0"))
        if self.kv_limit < 0 or (backend == "paged" and 0 < self.kv_limit < 16):
            raise ValueError("KV capacity must be nonnegative and hold at least one page")
        self.storage = (PagedBatchStorage(model, 4, token_capacity=self.kv_limit)
                        if backend == "paged" else None)
        self.policy = os.getenv("SCHED_POLICY", "continuous")
        if self.policy not in ("continuous", "fixed", "serial"):
            raise ValueError("Unknown scheduler policy")
        self.token_budget = int(os.getenv("SCHED_TOKEN_BUDGET", "0"))
        if self.token_budget < 0:
            raise ValueError("SCHED_TOKEN_BUDGET must be nonnegative")
        if self.token_budget and self.policy != "continuous":
            raise ValueError("Chunked prefill requires continuous admission")
        self.trace = None
        self.admissions = deque()
        budget = 0 if self.public else int(os.getenv("PREFIX_CACHE_MIB", "64"))
        budget *= 1024**2
        self.prefixes = PagedPrefixCache(self.storage, budget) if self.storage else PrefixCache(budget)
        self.waiting = OrderedDict()
        self.ready = asyncio.Event()
        self.active = 0
        self.draining = False
        self.metrics = Metrics(self)
        self.spans = SpanBuffer()

    def start_drain(self):
        self.draining = True

    async def drain(self, timeout_s: float):
        self.start_drain()
        deadline = perf_counter() + timeout_s
        while (self.active or self.waiting) and perf_counter() < deadline:
            await asyncio.sleep(0.05)

    def check_capacity(self):
        # Shared by all clients and stream formats in this single-worker demo.
        now = perf_counter()
        while self.admissions and now - self.admissions[0] >= 60:
            self.admissions.popleft()
        if len(self.admissions) >= 24:
            retry = max(1, math.ceil(60 - (now - self.admissions[0])))
            raise HTTPException(429, "Public demo busy", headers={"Retry-After": str(retry)})
        self.admissions.append(now)

    def submit(self, options, trace_ctx: TraceContext | None = None):
        if self.draining:
            self.metrics.outcomes.labels("rejected").inc()
            raise HTTPException(503, "Server draining", headers={"Connection": "close"})
        if self.public:
            self.check_capacity()
        ids = self.tokenizer.encode(options.prompt)
        # Continuous batching trims shared padding as longer rows finish.
        available = self.model.config.max_position_embeddings - options.max_new_tokens
        if not ids or len(ids) > available:
            raise HTTPException(422, f"Prompt must contain 1 to {available} tokens for this output limit")
        job = Job(ids, options, trace_ctx=trace_ctx)
        if self.kv_limit and self.reserved_slots([job]) > self.kv_limit:
            self.metrics.outcomes.labels("rejected").inc()
            raise HTTPException(422, "Request exceeds KV capacity")
        if len(self.waiting) >= 16:
            self.metrics.outcomes.labels("rejected").inc()
            raise HTTPException(503, "Generation queue full")
        if options.seed is not None and options.temperature > 0:
            job.generator = torch.Generator(device=self.model.device).manual_seed(options.seed)
        self.waiting[job] = 0
        self.ready.set()
        return job

    def reserved_slots(self, jobs):
        # The final predicted token never enters the cache.
        lengths = [len(j.ids) + j.options.max_new_tokens - 1 for j in jobs]
        if self.storage:
            page = self.storage.pool.block_size
            return sum((n + page - 1) // page * page for n in lengths)
        if self.token_budget:
            return sum(lengths)
        return len(lengths) * max(lengths, default=0)

    def admit(self, jobs):
        if jobs and self.policy == "fixed":
            return
        slots = 1 if self.policy == "serial" else min(4, self.token_budget or 4)
        while len(jobs) < slots and self.waiting:
            skipped = []
            for candidate, bypasses in self.waiting.items():
                if not self.kv_limit or self.reserved_slots([*jobs, candidate]) <= self.kv_limit:
                    break
                # After two younger admissions, drain capacity for this waiter.
                if bypasses >= 2 or self.policy == "serial":
                    return
                skipped.append(candidate)
            else:
                return
            for older in skipped:
                self.waiting[older] += 1
            candidate.bypasses = self.waiting.pop(candidate)
            candidate.started = perf_counter()
            self.metrics.wait.observe(candidate.started - candidate.admitted)
            jobs.append(candidate)

    def finish(self, job, outcome):
        if job.finished:
            return
        job.finished = True
        job.outcome = outcome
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
                if self.storage:
                    self.storage.retain([])
                group = None
                self.active = 0
                await self.ready.wait()
                await asyncio.sleep(.005)
            self.admit(jobs)
            if not self.waiting:
                self.ready.clear()
            if not jobs:
                continue
            self.active = len(jobs)
            survivors = []
            try:
                if group is None:
                    if self.token_budget:
                        group = ChunkedBatch(self.model, self.prefixes, self.storage, self.token_budget)
                    else:
                        group = ContinuousBatch(self.model, self.prefixes, storage=self.storage)
                tokens = await asyncio.to_thread(
                    group.advance, keep, [j.ids for j in jobs[len(keep):]],
                    [j.options.temperature for j in jobs], [j.generator for j in jobs],
                )
                if self.trace:
                    work = group.work if self.token_budget else [
                        (i, "decode", 1) if i < len(keep) else (i, "prefill", len(job.ids))
                        for i, job in enumerate(jobs)
                    ]
                    self.trace(jobs, work, tokens)
                for i, (job, token) in enumerate(zip(jobs, tokens, strict=True)):
                    if job.cancelled.is_set():
                        continue
                    if token is None:
                        survivors.append((i, job))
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
                        job.first_token_at = perf_counter()
                        self.metrics.first.observe(job.first_token_at - job.admitted)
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
    if os.getenv("PUBLIC_DEMO") == "1":
        torch.set_num_threads(2)
    selected = os.getenv("ENGINE_MODEL", "distilgpt2")
    if selected == "distilgpt2":
        loaded = load_model()
    elif selected == "smollm2-135m":
        loaded = load_smollm()
    else:
        raise ValueError("ENGINE_MODEL must be distilgpt2 or smollm2-135m")
    scheduler = Scheduler(*loaded)
    app.state.scheduler = scheduler
    # Swagger uses the same public surface as the running replica.
    for route in app.routes:
        if route.path in {"/drain", "/traces"}:
            route.include_in_schema = not scheduler.public
    app.openapi_schema = None
    worker = asyncio.create_task(scheduler.run())
    try:
        yield
    finally:
        drain_s = float(os.getenv("DRAIN_TIMEOUT_S", "0"))
        if drain_s > 0:
            await scheduler.drain(drain_s)
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


# Allow 4096 JSON-escaped supplementary characters plus request fields.
MAX_BODY_BYTES = 64 * 1024
app = FastAPI(lifespan=lifespan, max_body_size=MAX_BODY_BYTES)


@app.get("/engine")
async def engine_info():
    scheduler = app.state.scheduler
    model = scheduler.model
    name = "SmolLM2-135M" if isinstance(model, SmolLMDecoder) else "DistilGPT2"
    return {"model": name, "device": model.device.type.upper(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "context": model.config.max_position_embeddings, "public_demo": scheduler.public}


@app.get("/health")
async def health():
    scheduler = app.state.scheduler
    if scheduler.draining:
        return JSONResponse(
            status_code=503,
            content={"queued": len(scheduler.waiting), "active": scheduler.active, "draining": True},
        )
    return {"queued": len(scheduler.waiting), "active": scheduler.active}


@app.post("/drain")
async def drain_endpoint():
    scheduler = app.state.scheduler
    if scheduler.public:
        raise HTTPException(404, "Not found")
    scheduler.start_drain()
    return {"draining": True, "queued": len(scheduler.waiting), "active": scheduler.active}


@app.get("/metrics", response_class=Response)
async def metrics():
    data = generate_latest(app.state.scheduler.metrics.registry)
    return Response(data, headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.get("/traces")
async def traces(trace_id: str | None = None, limit: int = 100):
    if app.state.scheduler.public:
        raise HTTPException(404, "Not found")
    return {"spans": app.state.scheduler.spans.recent(trace_id=trace_id, limit=limit)}


@app.get("/cache")
async def cache_stats():
    cache = app.state.scheduler.prefixes
    return {"requests": cache.requests, "hits": cache.hits, "reused_tokens": cache.reused,
            "bytes": cache.bytes, "budget_bytes": cache.budget, "evictions": cache.evictions}


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    # Never serialize raw prompts, non-finite numbers or malformed Unicode.
    return JSONResponse(status_code=422, content={"detail": "Invalid request. Check JSON and parameter limits."})


@app.post("/generate")
async def generate(options: Generation, request: Request, stream_text: bool = False):
    scheduler = app.state.scheduler
    trace_ctx = start_context(request.headers.get("traceparent"))
    span = scheduler.spans.new_span(
        trace_ctx,
        name="replica.generate",
        service="replica",
        attributes={
            "kv_backend": "paged" if scheduler.storage else "dense",
            "policy": scheduler.policy,
            "stream_text": stream_text,
        },
    )
    try:
        job = scheduler.submit(options, trace_ctx=trace_ctx)
    except HTTPException as exc:
        span.finish(
            status="error",
            attributes={"status_code": exc.status_code, "outcome": "rejected"},
        )
        scheduler.spans.record(span)
        raise

    span.attributes["prompt_tokens"] = len(job.ids)
    response_headers = {
        "traceparent": trace_ctx.to_traceparent(),
        "X-Trace-Id": trace_ctx.trace_id,
    }

    async def events():
        tokens = []
        status = "ok"
        try:
            while not await request.is_disconnected():
                try:
                    event = await asyncio.wait_for(job.events.get(), timeout=.1)
                except TimeoutError:
                    continue
                if stream_text and "token_id" in event and not event["finish_reason"]:
                    tokens.append(event["token_id"])
                    # A byte-level token can end inside a Unicode character.
                    text = scheduler.tokenizer.decode(tokens, skip_special_tokens=True)
                    event["text"] = text.rstrip("\ufffd")
                if "error" in event:
                    status = "error"
                yield json.dumps(event) + "\n"
                if event.get("finish_reason") or "error" in event:
                    return
        finally:
            scheduler.cancel(job)
            attrs = {
                "output_tokens": len(job.generated),
                "outcome": job.outcome or "cancelled",
                "bypasses": job.bypasses,
            }
            if job.started is not None:
                attrs["queue_ms"] = round((job.started - job.admitted) * 1000.0, 3)
            if job.first_token_at is not None:
                attrs["ttft_ms"] = round((job.first_token_at - job.admitted) * 1000.0, 3)
            span.finish(status=status, attributes=attrs)
            scheduler.spans.record(span)

    return StreamingResponse(events(), media_type="application/x-ndjson", headers=response_headers)


frontend = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if (frontend / "index.html").is_file():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="playground")
