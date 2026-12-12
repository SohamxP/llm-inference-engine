import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from threading import Event

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from engine.continuous import ContinuousBatch
from engine.decode import load_model


class Generation(BaseModel):
    prompt: str = Field(min_length=1, max_length=4096)
    max_new_tokens: int = Field(default=32, ge=1, le=128)
    temperature: float = Field(default=0, ge=0, le=2)


@dataclass
class Job:
    ids: list[int]
    options: Generation
    generated: list[int] = field(default_factory=list)
    events: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(129))
    cancelled: Event = field(default_factory=Event)


class Scheduler:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.queue = asyncio.Queue(16)
        self.active = 0

    def submit(self, options):
        ids = self.tokenizer.encode(options.prompt)
        # Reserve space for the longest possible decode in a padded batch.
        if not ids or len(ids) > self.model.config.n_positions - 128:
            raise HTTPException(422, "Prompt must contain 1 to 896 tokens")
        job = Job(ids, options)
        try:
            self.queue.put_nowait(job)
        except asyncio.QueueFull:
            raise HTTPException(503, "Generation queue full")
        return job

    async def run(self):
        survivors = []
        while True:
            survivors = [(i, j) for i, j in survivors if not j.cancelled.is_set()]
            keep = [i for i, _ in survivors]
            jobs = [j for _, j in survivors]
            if not jobs:
                group = ContinuousBatch(self.model)
                self.active = 0
                first = await self.queue.get()
                await asyncio.sleep(.005)
                if not first.cancelled.is_set():
                    jobs.append(first)
            while len(jobs) < 4 and not self.queue.empty():
                arrival = self.queue.get_nowait()
                if not arrival.cancelled.is_set():
                    jobs.append(arrival)
            if not jobs:
                continue
            self.active = len(jobs)
            survivors = []
            try:
                tokens = await asyncio.to_thread(
                    group.advance, keep, [j.ids for j in jobs[len(keep):]],
                    [j.options.temperature for j in jobs],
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
            except Exception:
                logging.exception("Batch generation failed")
                survivors = []
                for job in jobs:
                    if not job.cancelled.is_set():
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


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    scheduler = app.state.scheduler
    return {"queued": scheduler.queue.qsize(), "active": scheduler.active}


@app.post("/generate")
async def generate(options: Generation, request: Request):
    job = app.state.scheduler.submit(options)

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
            job.cancelled.set()

    return StreamingResponse(events(), media_type="application/x-ndjson")
