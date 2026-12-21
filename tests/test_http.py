import asyncio
import os
from contextlib import AsyncExitStack
from threading import Event
from types import SimpleNamespace

import pytest

from engine import api


@pytest.mark.skipif(not os.getenv("RUN_HTTP_TESTS"), reason="requires a loopback socket")
def test_disconnect_releases_capacity(monkeypatch):
    from benchmarks.http import local_server

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    tokenizer = SimpleNamespace(encode=list, eos_token_id=0, decode=lambda *a, **kw: "")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    release = Event()
    entered = Event()
    calls = []

    def advance(self, keep, prompts, temperatures, generators):
        calls.append(prompts)
        entered.set()
        assert release.wait(10)
        return [0] * len(temperatures)

    monkeypatch.setattr(api.ContinuousBatch, "advance", advance)

    async def check():
        async with local_server() as client:
            async def wait_for_queue(size):
                async with asyncio.timeout(3):
                    while (await client.get("/health")).json()["queued"] != size:
                        await asyncio.sleep(.01)

            async with AsyncExitStack() as stack:
                async def open_stream(prompt):
                    response = await stack.enter_async_context(
                        client.stream("POST", "/generate", json={"prompt": prompt}))
                    assert response.status_code == 200
                    return response

                try:
                    active = await open_stream("active")
                    assert await asyncio.to_thread(entered.wait, 3)
                    queued = [await open_stream(str(i)) for i in range(16)]
                    rejected = await client.post("/generate", json={"prompt": "overflow"})
                    assert rejected.status_code == 503
                    metrics = (await client.get("/metrics")).text
                    assert "llm_waiting 16.0" in metrics
                    assert "llm_active 1.0" in metrics
                    assert 'llm_requests_total{outcome="rejected"} 1.0' in metrics
                    await queued[0].aclose()
                    await wait_for_queue(15)
                    replacement = await open_stream("replacement")
                    await active.aclose()
                    await wait_for_queue(16)
                    async with asyncio.timeout(3):
                        while 'llm_requests_total{outcome="cancelled"} 2.0' not in (
                            await client.get("/metrics")
                        ).text:
                            await asyncio.sleep(.01)
                    release.set()
                    await replacement.aread()
                    assert replacement.json()["finish_reason"] == "eos"
                    assert ["0"] not in [p for batch in calls for p in batch]
                    await wait_for_queue(0)
                    metrics = (await client.get("/metrics")).text
                    assert 'llm_requests_total{outcome="eos"} 16.0' in metrics
                    assert "llm_generated_tokens_total 16.0" in metrics
                finally:
                    release.set()

    asyncio.run(check())


@pytest.mark.skipif(not os.getenv("RUN_HTTP_TESTS"), reason="requires a loopback socket")
def test_chunked_body_limit(monkeypatch):
    from benchmarks.http import local_server

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    tokenizer = SimpleNamespace(encode=list, eos_token_id=0, decode=lambda *a, **kw: "")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    monkeypatch.setattr(api.ContinuousBatch, "advance", lambda *args: [0])

    async def chunks(extra):
        body = b'{"prompt":"hi"}'.ljust(api.MAX_BODY_BYTES + extra)
        for start in range(0, len(body), 4096):
            yield body[start:start+4096]

    async def check():
        async with local_server() as client:
            for extra, expected in [(1, 413), (0, 200)]:
                response = await client.post("/generate", content=chunks(extra),
                                             headers={"Content-Type": "application/json"})
                assert response.request.headers["transfer-encoding"] == "chunked"
                assert response.status_code == expected
            metrics = (await client.get("/metrics")).text
            assert "llm_queue_seconds_count 1.0" in metrics

    asyncio.run(check())


@pytest.mark.skipif(
    not (os.getenv("RUN_HTTP_TESTS") and os.getenv("RUN_MODEL_TESTS")),
    reason="requires a loopback socket and DistilGPT2 weights",
)
def test_live_server():
    from benchmarks.http import generate, local_server

    async def check():
        async with local_server() as client:
            idle = {"active": 0, "queued": 0}
            assert (await client.get("/health")).json() == idle
            reference, _, _ = await generate(client)
            streams = await asyncio.gather(*(generate(client) for _ in range(8)))
            assert all(tokens == reference for tokens, _, _ in streams)
            assert (await client.get("/health")).json() == idle
            metrics = (await client.get("/metrics")).text
            assert 'llm_requests_total{outcome="length"} 9.0' in metrics
            assert "llm_generated_tokens_total 288.0" in metrics
            assert "llm_first_token_seconds_count 9.0" in metrics

    asyncio.run(check())
