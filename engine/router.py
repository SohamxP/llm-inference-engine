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
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily

from engine.api import MAX_BODY_BYTES, Generation
from engine.tracing import SpanBuffer, start_context

VALID_POLICIES = ("round_robin", "least_inflight", "least_load", "p2c")


@dataclass
class ReplicaState:
    replica_id: str
    url: str
    healthy: bool = True
    draining: bool = False
    active: int = 0
    queued: int = 0
    inflight: int = 0
    dispatched: int = 0
    completed: int = 0
    rejected: int = 0
    errors: int = 0
    failovers: int = 0
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    cooldown_until: float = 0.0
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
            "draining": self.draining,
            "active": self.active,
            "queued": self.queued,
            "inflight": self.inflight,
            "load_score": self.load_score(),
            "dispatched": self.dispatched,
            "completed": self.completed,
            "rejected": self.rejected,
            "errors": self.errors,
            "failovers": self.failovers,
            "consecutive_failures": self.consecutive_failures,
            "consecutive_successes": self.consecutive_successes,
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
        self.failovers = Counter(
            "llm_router_failovers_total",
            "Requests retried on another replica before first token",
            registry=self.registry,
        )
        self.ttft = Histogram(
            "llm_router_ttft_seconds",
            "Router receive to first upstream token event",
            registry=self.registry,
        )
        self.duration = Histogram(
            "llm_router_request_seconds",
            "Router receive to terminal response event",
            registry=self.registry,
        )

    def collect(self):
        healthy = sum(1 for r in self.router.replicas if r.healthy and not r.draining)
        yield GaugeMetricFamily(
            "llm_router_healthy_replicas",
            "Number of healthy non-draining inference replicas",
            value=healthy,
        )
        draining = GaugeMetricFamily(
            "llm_router_replica_draining",
            "Whether a replica is draining new traffic (1) or accepting (0)",
            labels=["replica"],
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
            draining.add_metric([replica.replica_id], 1 if replica.draining else 0)
            inflight.add_metric([replica.replica_id], replica.inflight)
            active.add_metric([replica.replica_id], replica.active)
            queued.add_metric([replica.replica_id], replica.queued)
        yield draining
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
        max_failovers: int = 1,
        failure_cooldown_s: float = 0.0,
        recovery_threshold: int = 1,
        public_demo: bool = False,
        seed: int | None = None,
    ):
        urls = [u.strip().rstrip("/") for u in replica_urls if u.strip()]
        if not urls:
            raise ValueError("At least one replica URL is required")
        if policy not in VALID_POLICIES:
            raise ValueError(f"ROUTING_POLICY must be one of {VALID_POLICIES}")
        if max_failovers < 0:
            raise ValueError("max_failovers must be nonnegative")
        if failure_cooldown_s < 0:
            raise ValueError("failure_cooldown_s must be nonnegative")
        if recovery_threshold < 1:
            raise ValueError("recovery_threshold must be positive")
        self.policy = policy
        self.poll_interval_s = poll_interval_s
        self.health_timeout_s = health_timeout_s
        self.request_timeout_s = request_timeout_s
        self.max_failovers = max_failovers
        self.failure_cooldown_s = failure_cooldown_s
        self.recovery_threshold = recovery_threshold
        self.public = public_demo
        self.rng = random.Random(seed)
        self.replicas = [
            ReplicaState(replica_id=f"replica-{i}", url=url)
            for i, url in enumerate(urls)
        ]
        self._cursor = 0
        self.metrics = RouterMetrics(self)
        self.spans = SpanBuffer()

    def healthy_replicas(self, exclude: set[str] | None = None) -> list[ReplicaState]:
        return [
            r for r in self.replicas
            if r.healthy and not r.draining and (not exclude or r.replica_id not in exclude)
        ]

    def get_replica(self, replica_id: str) -> ReplicaState | None:
        return next((r for r in self.replicas if r.replica_id == replica_id), None)

    def select(self, exclude: set[str] | None = None) -> ReplicaState | None:
        candidates = self.healthy_replicas(exclude=exclude)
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

    def _record_failure(self, replica: ReplicaState, reason: str):
        replica.healthy = False
        replica.consecutive_failures += 1
        replica.consecutive_successes = 0
        replica.cooldown_until = perf_counter() + self.failure_cooldown_s
        replica.last_error = reason

    async def poll_once(self, client: httpx.AsyncClient):
        async def check(replica: ReplicaState):
            now = perf_counter()
            replica.last_poll_at = now
            try:
                response = await client.get(
                    f"{replica.url}/health",
                    timeout=self.health_timeout_s,
                )
                if response.status_code != 200:
                    try:
                        body = response.json()
                    except ValueError:
                        body = {}
                    if response.status_code == 503 and body.get("draining"):
                        replica.draining = True
                        replica.healthy = False
                        replica.active = int(body.get("active", replica.active))
                        replica.queued = int(body.get("queued", replica.queued))
                        replica.last_error = "draining"
                        return
                    self._record_failure(replica, f"http_{response.status_code}")
                    return
                data = response.json()
                replica.active = int(data.get("active", 0))
                replica.queued = int(data.get("queued", 0))
                replica.last_ok_at = now
                if replica.draining:
                    return
                if not replica.healthy:
                    if now < replica.cooldown_until:
                        return
                    replica.consecutive_successes += 1
                    if replica.consecutive_successes < self.recovery_threshold:
                        return
                replica.healthy = True
                replica.consecutive_failures = 0
                replica.last_error = None
            except Exception as exc:
                self._record_failure(replica, type(exc).__name__)

        await asyncio.gather(*(check(r) for r in self.replicas))

    async def poll_loop(self, client: httpx.AsyncClient):
        while True:
            await self.poll_once(client)
            await asyncio.sleep(self.poll_interval_s)

    def mark_transport_error(self, replica: ReplicaState, exc: Exception):
        self._record_failure(replica, type(exc).__name__)
        replica.errors += 1
        self.metrics.requests.labels(replica.replica_id, "error").inc()


def create_router_app(
    replica_urls: list[str],
    policy: str = "least_load",
    poll_interval_s: float = 0.5,
    health_timeout_s: float = 1.0,
    request_timeout_s: float = 60.0,
    max_failovers: int = 1,
    failure_cooldown_s: float = 0.0,
    recovery_threshold: int = 1,
    public_demo: bool = False,
    seed: int | None = None,
) -> FastAPI:
    router = ReplicaRouter(
        replica_urls=replica_urls,
        policy=policy,
        poll_interval_s=poll_interval_s,
        health_timeout_s=health_timeout_s,
        request_timeout_s=request_timeout_s,
        max_failovers=max_failovers,
        failure_cooldown_s=failure_cooldown_s,
        recovery_threshold=recovery_threshold,
        public_demo=public_demo,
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

    @app.get("/replicas", include_in_schema=not public_demo)
    async def replicas():
        if router.public:
            raise HTTPException(404, "Not found")
        return {
            "routing_policy": router.policy,
            "replicas": [r.as_dict() for r in router.replicas],
        }

    @app.post("/replicas/{replica_id}/drain", include_in_schema=not public_demo)
    async def drain_replica(replica_id: str):
        if router.public:
            raise HTTPException(404, "Not found")
        replica = router.get_replica(replica_id)
        if replica is None:
            raise HTTPException(404, f"Unknown replica {replica_id}")
        replica.draining = True
        replica.healthy = False
        replica.last_error = "draining"
        # Best-effort signal to the replica so direct traffic is also rejected cleanly.
        upstream_draining = None
        client: httpx.AsyncClient = app.state.client
        try:
            resp = await client.post(f"{replica.url}/drain", timeout=health_timeout_s)
            upstream_draining = resp.status_code == 200
        except httpx.HTTPError:
            upstream_draining = False
        return {
            "replica": replica.replica_id,
            "draining": True,
            "inflight": replica.inflight,
            "upstream_notified": upstream_draining,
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

    @app.get("/traces", include_in_schema=not public_demo)
    async def traces(trace_id: str | None = None, limit: int = 100):
        if router.public:
            raise HTTPException(404, "Not found")
        return {"spans": router.spans.recent(trace_id=trace_id, limit=limit)}

    @app.post("/generate")
    async def generate(options: Generation, request: Request, stream_text: bool = False):
        started = perf_counter()
        trace_ctx = start_context(request.headers.get("traceparent"))
        span = router.spans.new_span(
            trace_ctx,
            name="router.generate",
            service="router",
            attributes={"policy": router.policy, "stream_text": stream_text},
        )
        trace_headers = {
            "traceparent": trace_ctx.to_traceparent(),
            "X-Trace-Id": trace_ctx.trace_id,
        }
        client: httpx.AsyncClient = app.state.client
        params = {"stream_text": "true"} if stream_text else None
        payload = options.model_dump()
        tried: set[str] = set()
        failovers = 0
        last_failure = None

        while True:
            replica = router.select(exclude=tried)
            if replica is None:
                if last_failure is not None:
                    status_code, content, resp_headers = last_failure
                    span.finish(status="error", attributes={"status_code": status_code, "failovers": failovers, "outcome": "error"})
                    router.spans.record(span)
                    return JSONResponse(status_code=status_code, content=content, headers=resp_headers)
                router.metrics.no_replica.inc()
                span.finish(status="error", attributes={"status_code": 503, "failovers": failovers, "outcome": "no_replica"})
                router.spans.record(span)
                return JSONResponse(
                    status_code=503,
                    content={"detail": "No healthy inference replicas"},
                    headers=trace_headers,
                )

            tried.add(replica.replica_id)
            replica.inflight += 1
            replica.dispatched += 1
            headers = {
                "X-Replica-Id": replica.replica_id,
                "X-Failover-Count": str(failovers),
                **trace_headers,
            }
            upstream_headers = {"traceparent": trace_ctx.to_traceparent()}

            try:
                upstream_req = client.build_request(
                    "POST", f"{replica.url}/generate", json=payload, params=params, headers=upstream_headers
                )
                upstream = await client.send(upstream_req, stream=True)
            except httpx.HTTPError as exc:
                replica.inflight -= 1
                router.mark_transport_error(replica, exc)
                last_failure = (502, {"detail": f"Replica {replica.replica_id} unavailable"}, headers)
                if failovers < router.max_failovers and router.healthy_replicas(exclude=tried):
                    failovers += 1
                    replica.failovers += 1
                    router.metrics.failovers.inc()
                    continue
                span.finish(status="error", attributes={"replica": replica.replica_id, "status_code": 502, "failovers": failovers, "outcome": "error"})
                router.spans.record(span)
                return JSONResponse(status_code=502, content=last_failure[1], headers=headers)

            if upstream.status_code != 200:
                body = await upstream.aread()
                await upstream.aclose()
                replica.inflight -= 1
                try:
                    content = json.loads(body)
                except ValueError:
                    content = {"detail": body.decode("utf-8", errors="replace")}
                retry_after = upstream.headers.get("retry-after")
                resp_headers = dict(headers)
                if retry_after:
                    resp_headers["Retry-After"] = retry_after

                if upstream.status_code in (429, 503):
                    replica.rejected += 1
                    router.metrics.requests.labels(replica.replica_id, "rejected").inc()
                    if upstream.status_code == 503 and "draining" in str(content.get("detail", "")).lower():
                        replica.draining = True
                        replica.healthy = False
                        replica.last_error = "draining"
                else:
                    replica.errors += 1
                    router.metrics.requests.labels(replica.replica_id, "error").inc()
                    if upstream.status_code in (502, 504):
                        router._record_failure(replica, f"http_{upstream.status_code}")

                last_failure = (upstream.status_code, content, resp_headers)
                if (
                    upstream.status_code in (502, 503, 504)
                    and failovers < router.max_failovers
                    and router.healthy_replicas(exclude=tried)
                ):
                    failovers += 1
                    replica.failovers += 1
                    router.metrics.failovers.inc()
                    continue
                span.finish(status="error", attributes={"replica": replica.replica_id, "status_code": upstream.status_code, "failovers": failovers, "outcome": "rejected" if upstream.status_code in (429, 503) else "error"})
                router.spans.record(span)
                return JSONResponse(status_code=upstream.status_code, content=content, headers=resp_headers)

            break

        async def relay():
            outcome = "cancelled"
            sent_any = False
            ttft_ms = None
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
                    if not sent_any:
                        elapsed = perf_counter() - started
                        ttft_ms = round(elapsed * 1000.0, 3)
                        router.metrics.ttft.observe(elapsed)
                    sent_any = True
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
                router._record_failure(replica, type(exc).__name__)
                if sent_any:
                    yield json.dumps({"error": "Replica stream interrupted"}) + "\n"
                else:
                    yield json.dumps({"error": "Replica unavailable"}) + "\n"
            finally:
                await upstream.aclose()
                replica.inflight -= 1
                total = perf_counter() - started
                router.metrics.duration.observe(total)
                if outcome == "complete":
                    replica.completed += 1
                elif outcome == "error":
                    replica.errors += 1
                router.metrics.requests.labels(replica.replica_id, outcome).inc()
                attrs = {
                    "replica": replica.replica_id,
                    "status_code": 200,
                    "failovers": failovers,
                    "outcome": outcome,
                }
                if ttft_ms is not None:
                    attrs["ttft_ms"] = ttft_ms
                span.finish(status="error" if outcome == "error" else "ok", attributes=attrs)
                router.spans.record(span)

        return StreamingResponse(relay(), media_type="application/x-ndjson", headers=headers)

    return app


def create_app_from_env() -> FastAPI:
    urls = os.getenv("REPLICA_URLS", "").split(",")
    policy = os.getenv("ROUTING_POLICY", "least_load")
    poll_interval_s = float(os.getenv("ROUTER_POLL_INTERVAL_S", "0.5"))
    health_timeout_s = float(os.getenv("ROUTER_HEALTH_TIMEOUT_S", "1.0"))
    max_failovers = int(os.getenv("ROUTER_MAX_FAILOVERS", "1"))
    failure_cooldown_s = float(os.getenv("ROUTER_COOLDOWN_S", "0.0"))
    recovery_threshold = int(os.getenv("ROUTER_RECOVERY_THRESHOLD", "1"))
    public_demo = os.getenv("PUBLIC_DEMO") == "1"
    return create_router_app(
        replica_urls=urls,
        policy=policy,
        poll_interval_s=poll_interval_s,
        health_timeout_s=health_timeout_s,
        max_failovers=max_failovers,
        failure_cooldown_s=failure_cooldown_s,
        recovery_threshold=recovery_threshold,
        public_demo=public_demo,
    )
