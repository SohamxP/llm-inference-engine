import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from threading import Event

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from engine.decode import batch, load_model


class Generation(BaseModel):
    prompt: str = Field(min_length=1, max_length=4096)
    max_new_tokens: int = Field(default=32, ge=1, le=128)
    temperature: float = Field(default=0, ge=0, le=2)


@dataclass
class Job:
    ids: list[int]
    options: Generation
    events: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(129))
    cancelled: Event = field(default_factory=Event)


class Scheduler:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.queue = asyncio.Queue(16)
        self.loop = asyncio.get_running_loop()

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
        while True:
            jobs = [await self.queue.get()]
            await asyncio.sleep(.005)
            while len(jobs) < 4 and not self.queue.empty():
                jobs.append(self.queue.get_nowait())
            await asyncio.to_thread(self.generate, jobs)

    def generate(self, jobs):
        generated = [[] for _ in jobs]
        finished = set()
        try:
            stream = batch(self.model, [j.ids for j in jobs],
                           [j.options.max_new_tokens for j in jobs],
                           self.tokenizer.eos_token_id,
                           [j.options.temperature for j in jobs],
                           lambda i: jobs[i].cancelled.is_set())
            for i, token, reason in stream:
                generated[i].append(token)
                event = {"token_id": token, "finish_reason": reason}
                if reason:
                    event["text"] = self.tokenizer.decode(generated[i], skip_special_tokens=True)
                    finished.add(i)
                self.loop.call_soon_threadsafe(jobs[i].events.put_nowait, event)
        except Exception:
            logging.exception("Batch generation failed")
            for i, job in enumerate(jobs):
                if i not in finished:
                    self.loop.call_soon_threadsafe(job.events.put_nowait, {"error": "Generation failed"})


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
    return {"queued": app.state.scheduler.queue.qsize()}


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
