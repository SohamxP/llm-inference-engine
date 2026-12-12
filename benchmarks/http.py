"""Start a private loopback server and time NDJSON delivery over TCP."""
import asyncio
import json
import math
import socket
import statistics
import time
from contextlib import asynccontextmanager

import httpx
import uvicorn

from engine.api import app


@asynccontextmanager
async def local_server():
    config = uvicorn.Config(app, log_level="warning", limit_concurrency=64)
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Server failed to start")
                await asyncio.sleep(.01)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",
                                         trust_env=False, timeout=30) as client:
                yield client
        finally:
            server.should_exit = True
            await task


async def generate(client):
    payload = {"prompt": "The future of artificial intelligence is", "max_new_tokens": 32}
    tokens = []
    times = []
    start = time.perf_counter()
    async with client.stream("POST", "/generate", json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            times.append((time.perf_counter() - start) * 1000)
            event = json.loads(line)
            if "error" in event:
                raise RuntimeError(event["error"])
            tokens.append(event["token_id"])
    if len(tokens) != 32 or event["finish_reason"] != "length":
        raise RuntimeError("Incomplete stream")
    return tokens, times[0], times[-1]


def summary(values):
    return round(statistics.median(values), 2), round(sorted(values)[math.ceil(.95*len(values))-1], 2)


async def main():
    async with local_server() as client:
        print(app.state.scheduler.model.device, "median/p95 ms")
        reference, _, _ = await generate(client)
        for size in (1, 4, 8):
            first, last, rates = [], [], []
            for run in range(11):
                start = time.perf_counter()
                rows = await asyncio.gather(*(generate(client) for _ in range(size)))
                elapsed = time.perf_counter() - start
                if any(tokens != reference for tokens, _, _ in rows):
                    raise RuntimeError("Stream differs from single request")
                if run:
                    first.extend(row[1] for row in rows)
                    last.extend(row[2] for row in rows)
                    rates.append(size * 32 / elapsed)
            print(size, "first", summary(first), "last", summary(last),
                  "median tokens/s", round(statistics.median(rates), 2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
