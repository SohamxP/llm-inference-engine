"""Tests for W3C Trace Context propagation, span buffering, and observability."""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

from engine import api
from engine.router import create_router_app
from engine.tracing import SpanBuffer, parse_traceparent, start_context
from tests.test_router import serve_app


def test_traceparent_parsing_and_span_buffer(tmp_path: Path):
    valid = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    parsed = parse_traceparent(valid)
    assert parsed is not None
    assert parsed.trace_id == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert parsed.span_id == "00f067aa0ba902b7"

    child = start_context(valid)
    assert child.trace_id == parsed.trace_id
    assert child.parent_span_id == parsed.span_id
    assert child.span_id != parsed.span_id

    # Invalid headers fall back to fresh trace IDs.
    assert parse_traceparent("bad-header") is None
    assert parse_traceparent("00-" + "0" * 32 + "-00f067aa0ba902b7-01") is None
    fresh = start_context("malformed")
    assert len(fresh.trace_id) == 32
    assert fresh.parent_span_id is None

    # Bounded ring buffer + optional JSONL export + trace_id filter.
    log_path = tmp_path / "spans.jsonl"
    buf = SpanBuffer(max_spans=2, jsonl_path=str(log_path))
    for i in range(3):
        ctx = start_context(valid if i == 1 else None)
        span = buf.new_span(ctx, name=f"op-{i}", service="test", attributes={"i": i})
        span.finish()
        buf.record(span)
    recent = buf.recent()
    assert [s["name"] for s in recent] == ["op-1", "op-2"]
    filtered = buf.recent(trace_id=parsed.trace_id)
    assert len(filtered) == 1 and filtered[0]["name"] == "op-1"
    assert len(log_path.read_text().splitlines()) == 3


def test_monitoring_yaml_files_parse():
    root = Path(__file__).resolve().parent.parent
    prom = yaml.safe_load((root / "monitoring" / "prometheus.yml").read_text())
    assert "slo-alerts.yml" in prom["rule_files"]
    alerts = yaml.safe_load((root / "monitoring" / "slo-alerts.yml").read_text())
    rules = alerts["groups"][0]["rules"]
    names = {r.get("alert") or r.get("record") for r in rules}
    assert {"NoHealthyReplicas", "HighRejectionRate", "HighTTFTLatency", "FrequentRouterFailovers"} <= names


@pytest.mark.skipif(not os.getenv("RUN_HTTP_TESTS"), reason="requires a loopback socket")
def test_end_to_end_trace_correlation_router_to_replica(monkeypatch):
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    tokenizer = SimpleNamespace(encode=lambda s: [1, 2, 3], eos_token_id=99, decode=lambda *a, **kw: "ok")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    monkeypatch.setattr(api.ContinuousBatch, "advance", lambda self, k, p, t, g: [1] * len(t))
    monkeypatch.setenv("KV_BACKEND", "dense")
    monkeypatch.setenv("PREFIX_CACHE_MIB", "0")

    incoming_trace = "4bf92f3577b34da6a3ce929d0e0e4736"
    incoming_parent = "00f067aa0ba902b7"
    incoming_tp = f"00-{incoming_trace}-{incoming_parent}-01"
    secret_prompt = "SECRET_PROMPT_MUST_NOT_APPEAR_IN_TRACES"

    async def check():
        async with serve_app(api.app) as replica_url:
            router_app = create_router_app([replica_url], policy="least_load", poll_interval_s=60.0)
            async with serve_app(router_app) as router_url:
                async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
                    resp = await client.post(
                        f"{router_url}/generate",
                        json={"prompt": secret_prompt, "max_new_tokens": 2},
                        headers={"traceparent": incoming_tp},
                    )
                    assert resp.status_code == 200
                    assert resp.headers["x-trace-id"] == incoming_trace
                    router_tp = parse_traceparent(resp.headers["traceparent"])
                    assert router_tp is not None and router_tp.trace_id == incoming_trace

                    router_spans = (
                        await client.get(f"{router_url}/traces", params={"trace_id": incoming_trace})
                    ).json()["spans"]
                    replica_spans = (
                        await client.get(f"{replica_url}/traces", params={"trace_id": incoming_trace})
                    ).json()["spans"]

                    assert len(router_spans) == 1
                    assert len(replica_spans) == 1
                    r_span = router_spans[0]
                    s_span = replica_spans[0]
                    assert r_span["name"] == "router.generate"
                    assert r_span["parent_span_id"] == incoming_parent
                    assert r_span["span_id"] == router_tp.span_id
                    assert r_span["attributes"]["replica"] == "replica-0"
                    assert r_span["attributes"]["outcome"] == "complete"
                    assert r_span["attributes"]["ttft_ms"] >= 0

                    assert s_span["name"] == "replica.generate"
                    assert s_span["parent_span_id"] == r_span["span_id"]
                    assert s_span["attributes"]["prompt_tokens"] == 3
                    assert s_span["attributes"]["output_tokens"] == 2
                    assert s_span["attributes"]["outcome"] == "length"
                    assert s_span["attributes"]["queue_ms"] >= 0
                    assert s_span["attributes"]["ttft_ms"] >= 0

                    assert secret_prompt not in json.dumps(router_spans)
                    assert secret_prompt not in json.dumps(replica_spans)

                    metrics = (await client.get(f"{router_url}/metrics")).text
                    assert "llm_router_ttft_seconds_count 1.0" in metrics
                    assert "llm_router_request_seconds_count 1.0" in metrics

    asyncio.run(check())


@pytest.mark.skipif(not os.getenv("RUN_HTTP_TESTS"), reason="requires a loopback socket")
def test_admin_and_trace_endpoints_disabled_in_public_demo(monkeypatch):
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    tokenizer = SimpleNamespace(encode=lambda s: [1], eos_token_id=99, decode=lambda *a, **kw: "ok")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    monkeypatch.setenv("KV_BACKEND", "dense")
    monkeypatch.setenv("PREFIX_CACHE_MIB", "0")

    async def check():
        async with serve_app(api.app) as replica_url:
            router_app = create_router_app([replica_url], public_demo=True, poll_interval_s=60.0)
            async with serve_app(router_app) as router_url:
                async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
                    assert (await client.post(f"{replica_url}/drain")).status_code == 404
                    assert (await client.get(f"{replica_url}/traces")).status_code == 404
                    assert (await client.post(f"{router_url}/replicas/replica-0/drain")).status_code == 404
                    assert (await client.get(f"{router_url}/traces")).status_code == 404
                    assert (await client.get(f"{router_url}/replicas")).status_code == 404
                    for base in (router_url, replica_url):
                        paths = (await client.get(f"{base}/openapi.json")).json()["paths"]
                        assert "/generate" in paths
                        assert not {"/traces", "/drain", "/replicas", "/replicas/{replica_id}/drain"} & paths.keys()
                    # Public health endpoint remains available.
                    assert (await client.get(f"{replica_url}/health")).status_code == 200
                    assert (await client.get(f"{router_url}/health")).status_code == 200

    asyncio.run(check())
