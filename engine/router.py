"""Load-aware HTTP router for independent inference replicas."""
import asyncio
import json
import os
import random
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import perf_counter

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, generate_latest
from prometheus_client.core import GaugeMetricFamily

from engine.api import MAX_BODY_BYTES, Generation

VALID_POLICIES = ("round_robin", "least_inflight", "least_load", "p2c")


@dataclass
class ReplicaState:
    replica_id: str
    url: str
    healthy: bool = True
    active: int = 0
    queued: int = 0
    inflight: int = 0
    dispatched: int = 0
    completed: int = 0
    rejected: int = 0
    errors: int = 0
    last_error: str | None = None
    last_ok_at: float | None = None
    last_poll_at: float | None = None

    def load_score(self) -> int:
        # Take max so newly dispatched requests count immediately before the next /health poll,
        # while external load observed via /health is still respected without double counting.
        return max(self.inflight, self.active + self.queued)

    def as_dict(self) -> dict:
        return {
            "id": self.replica_id,
            "url": self.url,
            "healthy": self.healthy,
            "active": self.active,
            "queued": self.queued,
            "inflight": self.inflight,
            "load_score": self.load_score(),
            "dispatched": self.dispatched,
            "completed": self.completed,
            "rejected": self.rejected,
            "errors": self.errors,
            "last_error": self.last_error,
            "last_ok_at": self.last_ok_at,
            "last_poll_at": self.last_poll_at,
        }


class RouterMetrics:
    """Per-router Prometheus registry with bounded replica/outcome labels only."""

    def __init__(self, router):
        self.router = router
        self.registry = CollectorRegistry()
        self.registry.register(self)
        self.requests = Counter(
            "llm_router_requests",
            "Requests routed to inference replicas",
            ["replica", "outcome"],
            registry=self.registry,
        )
        for replica in router.replicas:
            for outcome in ("complete", "rejected", "error", "cancelled"):
                self.requests.labels(replica.replica_id, outcome)
        self.no_replica = Counter(
            "llm_router_no_replica_total",
            "Requests rejected because no replica was healthy",
            registry=self.registry,
        )

    def collect(self):
        healthy = sum(1 for r in self.router.replicas if r.healthy)
        yield GaugeMetricFamily(
            "llm_router_healthy_replicas",
            "Number of healthy inference replicas",
            value=healthy,
        )
        inflight = GaugeMetricFamily(
            "llm_router_replica_inflight",
            "Router-tracked in-flight requests per replica",
            labels=["replica"],
        )
        active = GaugeMetricFamily(
            "llm_router_replica_active",
            "Last polled active request count per replica",
            labels=["replica"],
        )
        queued = GaugeMetricFamily(
            "llm_router_replica_queued",
            "Last polled waiting queue count per replica",
            labels=["replica"],
        )
        for replica in self.router.replicas:
            inflight.add_metric([replica.replica_id], replica.inflight)
            active.add_metric([replica.replica_id], replica.active)
            queued.add_metric([replica.replica_id], replica.queued)
        yield inflight
        yield active
        yield queued


class ReplicaRouter:
    def __init__(
        self,
        replica_urls: list[str],
        policy: str = "least_load",
        poll_interval_s: float = 0.5,
        health_timeout_s: float = 1.0,
        request_timeout_s: float = 60.0,
        seed: int | None = None,
    ):
        urls = [u.strip().rstrip("/") for u in replica_urls if u.strip()]
        if not urls:
            raise ValueError("At least one replica URL is required")
        if policy not in VALID_POLICIES:
            raise ValueError(f"ROUTING_POLICY must be one of {VALID_POLICIES}")
        self.policy = policy
        self.poll_interval_s = poll_interval_s
        self.health_timeout_s = health_timeout_s
        self.request_timeout_s = request_timeout_s
        self.rng = random.Random(seed)
        self.replicas = [
            ReplicaState(replica_id=f"replica-{i}", url=url)
            for i, url in enumerate(urls)
        ]
        self._cursor = 0
        self.metrics = RouterMetrics(self)

    def healthy_replicas(self) -> list[ReplicaState]:
        return [r for r in self.replicas if r.healthy]

    def select(self) -> ReplicaState | None:
        candidates = self.healthy_replicas()
        if not candidates:
            return None
        if self.policy == "round_robin":
            index = self._cursor % len(candidates)
            self._cursor += 1
            return candidates[index]
        # Start tie-breaking from a rotating cursor so equal-load bursts spread evenly.
        start = self._cursor % len(candidates)
        rotated = candidates[start:] + candidates[:start]
        if self.policy == "least_inflight":
            chosen = min(rotated, key=lambda r: (r.inflight, r.active + r.queued))
        elif self.policy == "least_load":
            chosen = min(rotated, key=lambda r: (r.load_score(), r.queued, r.inflight))
        else:  # p2c
            if len(candidates) == 1:
                chosen = candidates[0]
            else:
                a, b = self.rng.sample(candidates, 2)
                chosen = a if a.load_score() <= b.load_score() else b
        self._cursor += 1
        return chosen

    async def poll_once(self, client: httpx.AsyncClient):
        async def check(replica: ReplicaState):
            replica.last_poll_at = perf_counter()
            try:
                response = await client.get(
                    f"{replica.url}/health",
                    timeout=self.health_timeout_s,
                )
                if response.status_code != 200:
                    replica.healthy = False
                    replica.last_error = f"http_{response.status_code}"
                    return
                data = response.json()
                replica.active = int(data.get("active", 0))
                replica.queued = int(data.get("queued", 0))
                replica.healthy = True
                replica.last_error = None
                replica.last_ok_at = perf_counter()
            except Exception as exc:
                replica.healthy = False
                replica.last_error = type(exc).__name__

        await asyncio.gather(*(check(r) for r in self.replicas))

    async def poll_loop(self, client: httpx.AsyncClient):
        while True:
            await self.poll_once(client)
            await asyncio.sleep(self.poll_interval_s)

    def mark_transport_error(self, replica: ReplicaState, exc: Exception):
        replica.healthy = False
        replica.errors += 1
        replica.last_error = type(exc).__name__
        self.metrics.requests.labels(replica.replica_id, "error").inc()


def create_router_app(
    replica_urls: list[str],
    policy: str = "least_load",
    poll_interval_s: float = 0.5,
    health_timeout_s: float = 1.0,
    request_timeout_s: float = 60.0,
    seed: int | None = None,
) -> FastAPI:
    router = ReplicaRouter(
        replica_urls=replica_urls,
        policy=policy,
        poll_interval_s=poll_interval_s,
        health_timeout_s=health_timeout_s,
        request_timeout_s=request_timeout_s,
        seed=seed,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        limits = httpx.Limits(max_connections=128, max_keepalive_connections=32)
        async with httpx.AsyncClient(
            trust_env=False,
            timeout=httpx.Timeout(request_timeout_s, connect=health_timeout_s),
            limits=limits,
        ) as client:
            app.state.client = client
            await router.poll_once(client)
            poller = asyncio.create_task(router.poll_loop(client))
            try:
                yield
            finally:
                poller.cancel()
                await asyncio.gather(poller, return_exceptions=True)

    app = FastAPI(lifespan=lifespan, max_body_size=MAX_BODY_BYTES)
    app.state.router = router

    @app.get("/health")
    async def health():
        healthy = router.healthy_replicas()
        return {
            "healthy_replicas": len(healthy),
            "total_replicas": len(router.replicas),
            "routing_policy": router.policy,
            "queued": sum(r.queued for r in router.replicas),
            "active": sum(r.active for r in router.replicas),
            "inflight": sum(r.inflight for r in router.replicas),
        }

    @app.get("/replicas")
    async def replicas():
        return {
            "routing_policy": router.policy,
            "replicas": [r.as_dict() for r in router.replicas],
        }

    @app.get("/engine")
    async def engine_info():
        healthy = router.healthy_replicas()
        if not healthy:
            raise HTTPException(503, "No healthy inference replicas")
        client: httpx.AsyncClient = app.state.client
        try:
            response = await client.get(f"{healthy[0].url}/engine", timeout=health_timeout_s)
            response.raise_for_status()
            info = response.json()
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"Failed to query replica engine info: {type(exc).__name__}")
        info["replicas"] = len(router.replicas)
        info["healthy_replicas"] = len(healthy)
        info["routing_policy"] = router.policy
        return info

    @app.get("/metrics", response_class=Response)
    async def metrics():
        data = generate_latest(router.metrics.registry)
        return Response(data, headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.post("/generate")
    async def generate(options: Generation, request: Request, stream_text: bool = False):
        replica = router.select()
        if replica is None:
            router.metrics.no_replica.inc()
            raise HTTPException(503, "No healthy inference replicas")
        client: httpx.AsyncClient = app.state.client
        replica.inflight += 1
        replica.dispatched += 1
        target = f"{replica.url}/generate"
        params = {"stream_text": "true"} if stream_text else None
        payload = options.model_dump()
        headers = {"X-Replica-Id": replica.replica_id}

        try:
            upstream_req = client.build_request("POST", target, json=payload, params=params)
            upstream = await client.send(upstream_req, stream=True)
        except httpx.HTTPError as exc:
            replica.inflight -= 1
            router.mark_transport_error(replica, exc)
            raise HTTPException(502, f"Replica {replica.replica_id} unavailable")

        if upstream.status_code != 200:
            body = await upstream.aread()
            await upstream.aclose()
            replica.inflight -= 1
            if upstream.status_code in (429, 503):
                replica.rejected += 1
                router.metrics.requests.labels(replica.replica_id, "rejected").inc()
            else:
                replica.errors += 1
                router.metrics.requests.labels(replica.replica_id, "error").inc()
            try:
                content = json.loads(body)
            except ValueError:
                content = {"detail": body.decode("utf-8", errors="replace")}
            retry_after = upstream.headers.get("retry-after")
            resp_headers = dict(headers)
            if retry_after:
                resp_headers["Retry-After"] = retry_after
            return JSONResponse(status_code=upstream.status_code, content=content, headers=resp_headers)

        async def relay():
            outcome = "cancelled"
            try:
                async for line in upstream.aiter_lines():
                    if await request.is_disconnected():
                        break
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        event = None
                    yield line + "\n"
                    if event is not None:
                        if "error" in event:
                            outcome = "error"
                            break
                        if event.get("finish_reason"):
                            outcome = "complete"
                            break
            except httpx.HTTPError as exc:
                outcome = "error"
                replica.healthy = False
                replica.last_error = type(exc).__name__
            finally:
                await upstream.aclose()
                replica.inflight -= 1
                if outcome == "complete":
                    replica.completed += 1
                elif outcome == "error":
                    replica.errors += 1
                router.metrics.requests.labels(replica.replica_id, outcome).inc()

        return StreamingResponse(relay(), media_type="application/x-ndjson", headers=headers)

    return app


def create_app_from_env() -> FastAPI:
    urls = os.getenv("REPLICA_URLS", "").split(",")
    policy = os.getenv("ROUTING_POLICY", "least_load")
    poll_interval_s = float(os.getenv("ROUTER_POLL_INTERVAL_S", "0.5"))
    health_timeout_s = float(os.getenv("ROUTER_HEALTH_TIMEOUT_S", "1.0"))
    return create_router_app(
        replica_urls=urls,
        policy=policy,
        poll_interval_s=poll_interval_s,
        health_timeout_s=health_timeout_s,
    )
