"""Fault-injection, draining, failover, and recovery tests for replicas and router."""
import asyncio
import json
import os
from threading import Event
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from engine import api
from engine.replicas import replica_cluster
from engine.router import create_router_app
from tests.test_router import serve_app


def make_faulty_replica(name: str, state: dict) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health():
        if state["draining"]:
            return JSONResponse(
                status_code=503,
                content={"queued": state["queued"], "active": state["active"], "draining": True},
            )
        if not state["healthy"]:
            raise HTTPException(503, "unhealthy")
        return {"queued": state["queued"], "active": state["active"]}

    @app.post("/drain")
    async def drain():
        state["draining"] = True
        return {"draining": True}

    @app.post("/generate")
    async def generate():
        if state["draining"]:
            raise HTTPException(503, "Server draining", headers={"Connection": "close"})
        if state["fail_status"]:
            raise HTTPException(state["fail_status"], state.get("fail_detail", "injected fault"))
        state["calls"] += 1
        state["active"] += 1

        async def events():
            try:
                if state["gate"] is not None:
                    await state["gate"].wait()
                yield json.dumps({"token_id": 1, "finish_reason": None}) + "\n"
                if state["drop_mid_stream"]:
                    raise RuntimeError("mid-stream fault")
                yield json.dumps({"token_id": 2, "finish_reason": "length", "text": name}) + "\n"
            finally:
                state["active"] -= 1

        return StreamingResponse(events(), media_type="application/x-ndjson")

    return app


@pytest.mark.skipif(not os.getenv("RUN_HTTP_TESTS"), reason="requires a loopback socket")
def test_api_graceful_drain_finishes_inflight_and_rejects_new(monkeypatch):
    from benchmarks.http import local_server

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    tokenizer = SimpleNamespace(encode=list, eos_token_id=99, decode=lambda *a, **kw: "ok")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    entered = Event()
    release = Event()

    def advance(self, keep, prompts, temps, gens):
        entered.set()
        assert release.wait(5)
        return [1] * len(temps)

    monkeypatch.setattr(api.ContinuousBatch, "advance", advance)
    monkeypatch.setenv("KV_BACKEND", "dense")
    monkeypatch.setenv("PREFIX_CACHE_MIB", "0")

    async def check():
        async with local_server() as client:
            inflight = asyncio.create_task(
                client.post("/generate", json={"prompt": "hi", "max_new_tokens": 1})
            )
            assert await asyncio.to_thread(entered.wait, 3)

            drain = await client.post("/drain")
            assert drain.status_code == 200
            assert drain.json()["draining"] is True

            health = await client.get("/health")
            assert health.status_code == 503
            assert health.json()["draining"] is True

            rejected = await client.post("/generate", json={"prompt": "new", "max_new_tokens": 1})
            assert rejected.status_code == 503
            assert rejected.headers.get("connection") == "close"

            release.set()
            done = await inflight
            assert done.status_code == 200
            assert done.json()["finish_reason"] == "length"

            metrics = (await client.get("/metrics")).text
            assert 'llm_requests_total{outcome="rejected"} 1.0' in metrics
            assert 'llm_requests_total{outcome="length"} 1.0' in metrics

    asyncio.run(check())


@pytest.mark.skipif(not os.getenv("RUN_HTTP_TESTS"), reason="requires a loopback socket")
def test_router_drain_failover_recovery_and_midstream_fault():
    def fresh(gate=None):
        return {
            "healthy": True,
            "draining": False,
            "queued": 0,
            "active": 0,
            "calls": 0,
            "fail_status": None,
            "fail_detail": "",
            "drop_mid_stream": False,
            "gate": gate,
        }

    async def check():
        gate = asyncio.Event()
        s0, s1 = fresh(gate=gate), fresh()
        async with serve_app(make_faulty_replica("r0", s0)) as u0, serve_app(
            make_faulty_replica("r1", s1)
        ) as u1:
            router_app = create_router_app(
                [u0, u1],
                policy="round_robin",
                poll_interval_s=60.0,
                max_failovers=1,
                failure_cooldown_s=0.15,
                recovery_threshold=2,
            )
            async with serve_app(router_app) as router_url:
                async with httpx.AsyncClient(base_url=router_url, trust_env=False, timeout=5) as client:
                    # 1. Start slow stream on replica-0, then drain replica-0 gracefully.
                    slow = asyncio.create_task(
                        client.post("/generate", json={"prompt": "hi", "max_new_tokens": 2})
                    )
                    async with asyncio.timeout(2):
                        while router_app.state.router.replicas[0].inflight == 0:
                            await asyncio.sleep(0.01)
                    drain = await client.post("/replicas/replica-0/drain")
                    assert drain.status_code == 200
                    assert drain.json()["upstream_notified"] is True
                    assert s0["draining"] is True

                    # New requests route strictly to replica-1 while replica-0 finishes in-flight.
                    resp = await client.post("/generate", json={"prompt": "fast", "max_new_tokens": 2})
                    assert resp.status_code == 200
                    assert resp.headers["x-replica-id"] == "replica-1"
                    assert resp.headers["x-failover-count"] == "0"
                    gate.set()
                    slow_resp = await slow
                    assert slow_resp.status_code == 200
                    assert slow_resp.headers["x-replica-id"] == "replica-0"
                    assert len(slow_resp.text.strip().splitlines()) == 2

                    # 2. Pre-first-token failover on 503 draining rejection (stale router state).
                    r0 = router_app.state.router.replicas[0]
                    r0.draining = False
                    r0.healthy = True
                    router_app.state.router._cursor = 0
                    resp = await client.post("/generate", json={"prompt": "retry", "max_new_tokens": 2})
                    assert resp.status_code == 200
                    assert resp.headers["x-replica-id"] == "replica-1"
                    assert resp.headers["x-failover-count"] == "1"
                    assert r0.draining is True

                    # 3. Cooldown & recovery threshold guard against flapping.
                    s0["draining"] = False
                    r0.draining = False
                    r0.healthy = False
                    r0.consecutive_successes = 0
                    from time import perf_counter
                    r0.cooldown_until = perf_counter() + 0.15
                    await router_app.state.router.poll_once(router_app.state.client)
                    assert not r0.healthy  # still inside cooldown
                    await asyncio.sleep(0.18)
                    await router_app.state.router.poll_once(router_app.state.client)
                    assert not r0.healthy  # 1/2 consecutive successes
                    await router_app.state.router.poll_once(router_app.state.client)
                    assert r0.healthy  # 2/2 consecutive successes -> recovered

                    # 4. Mid-stream fault: never retries or duplicates already-sent tokens.
                    s0["gate"] = None
                    s0["drop_mid_stream"] = True
                    router_app.state.router._cursor = 0
                    async with client.stream(
                        "POST", "/generate", json={"prompt": "drop", "max_new_tokens": 2}
                    ) as stream:
                        assert stream.status_code == 200
                        assert stream.headers["x-replica-id"] == "replica-0"
                        lines = [json.loads(line) async for line in stream.aiter_lines() if line]
                    assert lines[0]["token_id"] == 1
                    assert "error" in lines[-1]
                    assert len(lines) == 2
                    assert not r0.healthy
                    assert r0.inflight == 0

                    metrics = (await client.get("/metrics")).text
                    assert "llm_router_failovers_total 1.0" in metrics
                    assert 'llm_router_replica_draining{replica="replica-0"} 0.0' in metrics

    asyncio.run(check())


@pytest.mark.skipif(
    not (os.getenv("RUN_HTTP_TESTS") and os.getenv("RUN_MODEL_TESTS")),
    reason="requires loopback sockets and DistilGPT2 weights",
)
def test_real_replica_kill_failover():
    async def check():
        async with replica_cluster(
            num_replicas=2,
            policy="round_robin",
            device="cpu",
            model="distilgpt2",
            kv_backend="paged",
            poll_interval_s=0.1,
        ) as (router_url, _, router_app, procs):
            router_app.state.router.max_failovers = 1
            async with httpx.AsyncClient(base_url=router_url, trust_env=False, timeout=30) as client:
                payload = {"prompt": "The future of artificial intelligence is", "max_new_tokens": 8}
                ref_lines = [
                    json.loads(line)
                    for line in (await client.post("/generate", json=payload)).text.splitlines()
                    if line
                ]
                ref_tokens = [e["token_id"] for e in ref_lines]

                # Terminate replica-0 abruptly before the next request hits it.
                procs[0].terminate()
                await asyncio.to_thread(procs[0].wait, 5)
                # Force cursor to pick replica-0 immediately before health poll sees it die.
                router_app.state.router._cursor = 0
                router_app.state.router.replicas[0].healthy = True
                resp = await client.post("/generate", json=payload)
                assert resp.status_code == 200
                assert resp.headers["x-replica-id"] == "replica-1"
                tokens = [json.loads(line)["token_id"] for line in resp.text.splitlines() if line]
                assert tokens == ref_tokens
                # Subsequent health poll confirms replica-0 stays unhealthy.
                await asyncio.sleep(0.15)
                assert not router_app.state.router.replicas[0].healthy
                assert router_app.state.router.replicas[1].healthy

    asyncio.run(check())
