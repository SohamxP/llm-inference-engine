"""Unit and multi-replica loopback tests for load-aware routing."""
import asyncio
import json
import os
import socket
from contextlib import asynccontextmanager

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from engine.router import ReplicaRouter, create_router_app


def test_selection_policies_and_health():
    urls = ["http://r0", "http://r1", "http://r2"]

    rr = ReplicaRouter(urls, policy="round_robin")
    assert [rr.select().replica_id for _ in range(6)] == [
        "replica-0", "replica-1", "replica-2", "replica-0", "replica-1", "replica-2"
    ]
    rr.replicas[1].healthy = False
    assert [rr.select().replica_id for _ in range(4)] == [
        "replica-0", "replica-2", "replica-0", "replica-2"
    ]

    li = ReplicaRouter(urls, policy="least_inflight")
    li.replicas[0].inflight = 3
    li.replicas[1].inflight = 1
    li.replicas[2].inflight = 2
    assert li.select().replica_id == "replica-1"

    ll = ReplicaRouter(urls, policy="least_load")
    # External load observed via /health on replica-0; router-tracked inflight on replica-2.
    ll.replicas[0].active = 4
    ll.replicas[0].queued = 2
    ll.replicas[1].active = 1
    ll.replicas[1].queued = 0
    ll.replicas[2].inflight = 3
    assert ll.select().replica_id == "replica-1"
    # load_score avoids double counting router inflight against polled active+queued.
    ll.replicas[1].inflight = 1
    assert ll.replicas[1].load_score() == 1

    p2c = ReplicaRouter(urls, policy="p2c", seed=7)
    p2c.replicas[0].inflight = 10
    p2c.replicas[1].inflight = 0
    p2c.replicas[2].inflight = 0
    picked = {p2c.select().replica_id for _ in range(10)}
    assert "replica-0" not in picked

    for replica in ll.replicas:
        replica.healthy = False
    assert ll.select() is None


def make_mock_replica(name: str, state: dict) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health():
        if not state["healthy"]:
            raise HTTPException(503, "unhealthy")
        return {"queued": state["queued"], "active": state["active"]}

    @app.get("/engine")
    async def engine():
        return {"model": f"mock-{name}", "device": "CPU", "parameters": 1, "context": 1024}

    @app.post("/generate")
    async def generate(stream_text: bool = False):
        if state["reject"]:
            raise HTTPException(503, "Generation queue full")
        state["calls"] += 1
        state["active"] += 1

        async def events():
            try:
                if state["gate"] is not None:
                    await state["gate"].wait()
                event = {"token_id": 1, "finish_reason": "length", "text": name}
                if stream_text:
                    event["stream_text"] = True
                yield json.dumps(event) + "\n"
            finally:
                state["active"] -= 1

        return StreamingResponse(events(), media_type="application/x-ndjson")

    return app


@asynccontextmanager
async def serve_app(app: FastAPI):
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
                await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            await task


@pytest.mark.skipif(not os.getenv("RUN_HTTP_TESTS"), reason="requires a loopback socket")
def test_router_round_robin_and_least_load_and_recovery():
    async def check():
        s0 = {"healthy": True, "queued": 0, "active": 0, "calls": 0, "reject": False, "gate": None}
        s1 = {"healthy": True, "queued": 0, "active": 0, "calls": 0, "reject": False, "gate": None}
        async with serve_app(make_mock_replica("r0", s0)) as u0, serve_app(make_mock_replica("r1", s1)) as u1:
            # 1. Round robin splits evenly.
            rr_app = create_router_app([u0, u1], policy="round_robin", poll_interval_s=0.1)
            async with serve_app(rr_app) as router_url:
                async with httpx.AsyncClient(base_url=router_url, trust_env=False, timeout=5) as client:
                    seen = []
                    for _ in range(6):
                        resp = await client.post("/generate", json={"prompt": "hi", "max_new_tokens": 1})
                        assert resp.status_code == 200
                        seen.append(resp.headers["x-replica-id"])
                    assert seen.count("replica-0") == 3
                    assert seen.count("replica-1") == 3
                    engine = (await client.get("/engine")).json()
                    assert engine["replicas"] == 2
                    assert engine["healthy_replicas"] == 2

            # 2. Least-load routes around busy replica, handles unhealthy/recovery and 503 propagation.
            gate = asyncio.Event()
            s0["gate"] = gate
            s0["calls"] = 0
            s1["calls"] = 0
            ll_app = create_router_app([u0, u1], policy="least_load", poll_interval_s=0.05)
            async with serve_app(ll_app) as router_url:
                async with httpx.AsyncClient(base_url=router_url, trust_env=False, timeout=5) as client:
                    slow = asyncio.create_task(
                        client.post("/generate", json={"prompt": "slow", "max_new_tokens": 1})
                    )
                    async with asyncio.timeout(2):
                        while ll_app.state.router.replicas[0].inflight == 0:
                            await asyncio.sleep(0.01)
                    # While replica-0 is occupied, all new requests must go to replica-1.
                    for _ in range(3):
                        resp = await client.post(
                            "/generate?stream_text=true",
                            json={"prompt": "fast", "max_new_tokens": 1},
                        )
                        assert resp.status_code == 200
                        assert resp.headers["x-replica-id"] == "replica-1"
                        assert json.loads(resp.text)["stream_text"] is True
                    gate.set()
                    slow_resp = await slow
                    assert slow_resp.status_code == 200
                    assert slow_resp.headers["x-replica-id"] == "replica-0"

                    # Mark replica-1 unhealthy -> traffic routes solely to replica-0.
                    s1["healthy"] = False
                    await asyncio.sleep(0.15)
                    resp = await client.post("/generate", json={"prompt": "hi", "max_new_tokens": 1})
                    assert resp.status_code == 200
                    assert resp.headers["x-replica-id"] == "replica-0"

                    # Mark both unhealthy -> immediate 503.
                    s0["healthy"] = False
                    await asyncio.sleep(0.15)
                    resp = await client.post("/generate", json={"prompt": "hi", "max_new_tokens": 1})
                    assert resp.status_code == 503

                    # Recover replica-0 with queue rejection -> 503 propagated & counted.
                    s0["healthy"] = True
                    s0["reject"] = True
                    await asyncio.sleep(0.15)
                    resp = await client.post("/generate", json={"prompt": "hi", "max_new_tokens": 1})
                    assert resp.status_code == 503
                    assert resp.headers["x-replica-id"] == "replica-0"

                    metrics = (await client.get("/metrics")).text
                    assert "llm_router_healthy_replicas 1.0" in metrics
                    assert "llm_router_no_replica_total 1.0" in metrics
                    assert 'llm_router_requests_total{outcome="rejected",replica="replica-0"} 1.0' in metrics
                    assert 'llm_router_requests_total{outcome="complete",replica="replica-1"} 3.0' in metrics
                    health = (await client.get("/health")).json()
                    assert health["inflight"] == 0

    asyncio.run(check())


@pytest.mark.skipif(not os.getenv("RUN_HTTP_TESTS"), reason="requires a loopback socket")
def test_router_client_disconnect_releases_inflight():
    async def check():
        gate = asyncio.Event()
        s0 = {"healthy": True, "queued": 0, "active": 0, "calls": 0, "reject": False, "gate": gate}
        async with serve_app(make_mock_replica("r0", s0)) as u0:
            router_app = create_router_app([u0], policy="least_load", poll_interval_s=0.1)
            async with serve_app(router_app) as router_url:
                async with httpx.AsyncClient(base_url=router_url, trust_env=False, timeout=5) as client:
                    async with client.stream(
                        "POST", "/generate", json={"prompt": "hi", "max_new_tokens": 1}
                    ) as resp:
                        assert resp.status_code == 200
                        assert router_app.state.router.replicas[0].inflight == 1
                    # Closing the client stream before receiving a finish event must release inflight.
                    async with asyncio.timeout(2):
                        while router_app.state.router.replicas[0].inflight != 0:
                            await asyncio.sleep(0.01)
                    gate.set()

    asyncio.run(check())
