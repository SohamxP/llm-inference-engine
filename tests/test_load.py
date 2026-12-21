"""Unit and loopback tests for open-loop arrival-rate and SLO goodput benchmarks."""
import asyncio
import json
import os
from types import SimpleNamespace

import pytest

from benchmarks import load
from engine import api


def test_build_schedule_deterministic_and_poisson():
    det = load.build_schedule(rate_rps=4.0, duration_s=1.0, arrival="deterministic")
    assert det == [0.0, 0.25, 0.5, 0.75]

    p1 = load.build_schedule(rate_rps=10.0, duration_s=2.0, arrival="poisson", seed=7)
    p2 = load.build_schedule(rate_rps=10.0, duration_s=2.0, arrival="poisson", seed=7)
    assert p1 == p2
    assert p1 == sorted(p1)
    assert all(0.0 < t < 2.0 for t in p1)

    capped = load.build_schedule(rate_rps=100.0, duration_s=10.0, arrival="poisson", seed=1, max_requests=5)
    assert len(capped) == 5


def test_check_slo_all_outcomes():
    slo = load.SLO(ttft_ms=100.0, tpot_ms=20.0, e2e_ms=400.0)
    assert load.check_slo({"outcome": "complete", "ttft_ms": 90.0, "tpot_ms": 15.0, "e2e_ms": 300.0}, slo)
    # Single-token output has tpot_ms=None.
    assert load.check_slo({"outcome": "complete", "ttft_ms": 90.0, "tpot_ms": None, "e2e_ms": 90.0}, slo)
    assert not load.check_slo({"outcome": "complete", "ttft_ms": 101.0, "tpot_ms": 15.0, "e2e_ms": 300.0}, slo)
    assert not load.check_slo({"outcome": "complete", "ttft_ms": 50.0, "tpot_ms": 21.0, "e2e_ms": 300.0}, slo)
    assert not load.check_slo({"outcome": "complete", "ttft_ms": 50.0, "tpot_ms": 15.0, "e2e_ms": 401.0}, slo)
    assert not load.check_slo({"outcome": "rejected", "ttft_ms": 10.0, "tpot_ms": 5.0, "e2e_ms": 10.0}, slo)
    assert not load.check_slo({"outcome": "stream_error", "ttft_ms": 10.0, "tpot_ms": 5.0, "e2e_ms": 10.0}, slo)
    assert not load.check_slo({"outcome": "timeout", "ttft_ms": None, "tpot_ms": None, "e2e_ms": 30000.0}, slo)


def test_summarize_stage_and_saturation():
    slo = load.SLO(ttft_ms=100.0, tpot_ms=20.0, goodput_fraction=0.75, max_rejection_rate=0.25)
    # 4 offered over 2 seconds: 2 good, 1 slow TTFT, 1 rejected -> attainment 0.5, goodput 1.0 rps.
    records = [
        {"outcome": "complete", "sent_ms": 0.0, "end_ms": 100.0, "queue_lag_ms": 0.2,
         "ttft_ms": 50.0, "tpot_ms": 10.0, "e2e_ms": 100.0, "output_tokens": 10},
        {"outcome": "complete", "sent_ms": 500.0, "end_ms": 620.0, "queue_lag_ms": 0.3,
         "ttft_ms": 60.0, "tpot_ms": 12.0, "e2e_ms": 120.0, "output_tokens": 10},
        {"outcome": "complete", "sent_ms": 1000.0, "end_ms": 1300.0, "queue_lag_ms": 0.4,
         "ttft_ms": 150.0, "tpot_ms": 15.0, "e2e_ms": 300.0, "output_tokens": 10},
        {"outcome": "rejected", "sent_ms": 1500.0, "end_ms": 1505.0, "queue_lag_ms": 0.1,
         "ttft_ms": None, "tpot_ms": None, "e2e_ms": 5.0, "output_tokens": 0},
    ]
    s = load.summarize_stage(records, window_s=2.0, slo=slo)
    assert s["offered"] == 4
    assert s["completed"] == 3
    assert s["rejected"] == 1
    assert s["good"] == 2
    assert s["offered_rps"] == 2.0
    assert s["completed_rps"] == 1.5
    assert s["goodput_rps"] == 1.0
    assert s["output_tok_s"] == 15.0
    assert s["goodput_tok_s"] == 10.0
    assert s["slo_attainment"] == 0.5
    assert s["completed_slo_attainment"] == round(2 / 3, 4)
    assert s["rejection_rate"] == 0.25
    assert not s["meets_slo"]

    # Build multi-rate summaries and verify saturation bound.
    passing_stage = {
        "target_rps": 1.0, "goodput_rps": 1.0, "completed_rps": 1.0, "output_tok_s": 10.0,
        "slo_attainment": 1.0, "rejection_rate": 0.0, "meets_slo": True,
        "slo_goodput_fraction": 0.75, "slo_max_rejection_rate": 0.25,
        "ttft_ms": {"p95": 60.0}, "tpot_ms": {"p95": 12.0},
    }
    failing_stage = {
        **s, "target_rps": 2.0, "slo_goodput_fraction": 0.75, "slo_max_rejection_rate": 0.25,
    }
    sat = load.find_saturation([passing_stage, failing_stage])
    assert sat["max_passing_rps"] == 1.0
    assert sat["first_failing_rps"] == 2.0
    assert sat["peak_completed_rps"] == 1.5
    assert sat["peak_completed_at_rps"] == 2.0


def test_metrics_delta_and_format_summary():
    before = load.parse_prometheus_counters(
        '# HELP llm_generated_tokens_total help\n'
        'llm_generated_tokens_total 10.0\n'
        'llm_requests_total{outcome="length"} 2.0\n'
        'llm_requests_total{outcome="rejected"} 0.0\n'
    )
    after = load.parse_prometheus_counters(
        'llm_generated_tokens_total 42.0\n'
        'llm_requests_total{outcome="length"} 4.0\n'
        'llm_requests_total{outcome="rejected"} 1.0\n'
    )
    delta = load.metrics_delta(before, after)
    assert delta["llm_generated_tokens_total"] == 32.0
    assert delta['llm_requests_total{outcome="length"}'] == 2.0
    assert delta['llm_requests_total{outcome="rejected"}'] == 1.0

    report = {
        "model": "distilgpt2",
        "device": "cpu",
        "kv_backend": "paged",
        "workload": {"arrival": "deterministic", "trials": 1},
        "slo": load.SLO().as_dict(),
        "saturation": load.find_saturation([{
            "target_rps": 2.0, "goodput_rps": 2.0, "completed_rps": 2.0, "output_tok_s": 40.0,
            "slo_attainment": 1.0, "rejection_rate": 0.0, "meets_slo": True,
            "slo_goodput_fraction": 0.9, "slo_max_rejection_rate": 0.05,
            "ttft_ms": {"p95": 50.0}, "tpot_ms": {"p95": 10.0},
        }]),
    }
    text = load.format_summary(report)
    assert "| 2 | 1 | 2.00 |" in text
    assert "max_passing_rps=2.0" in text


@pytest.mark.skipif(not os.getenv("RUN_HTTP_TESTS"), reason="requires a loopback socket")
def test_open_loop_stage_against_local_server(monkeypatch):
    from benchmarks.http import local_server

    model = SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=1024),
        device=SimpleNamespace(type="cpu"),
        dtype="float32",
        parameters=lambda: [],
    )
    tokenizer = SimpleNamespace(encode=lambda s: [1] * max(1, len(s.split())), eos_token_id=99, decode=lambda *a, **kw: "ok")
    monkeypatch.setattr(api, "load_model", lambda: (model, tokenizer))
    monkeypatch.setattr(api.ContinuousBatch, "advance", lambda self, keep, prompts, temps, gens: [1] * len(temps))
    monkeypatch.setenv("KV_BACKEND", "dense")
    monkeypatch.setenv("PREFIX_CACHE_MIB", "0")
    monkeypatch.setenv("PUBLIC_DEMO", "0")

    async def check():
        async with local_server() as client:
            slo = load.SLO(ttft_ms=500.0, tpot_ms=100.0)
            stage = await load.run_stage(
                client, rate_rps=5.0, duration_s=0.8, arrival="deterministic",
                seed=1, prompt_shapes=((4, 3),), timeout_s=5.0, slo=slo, trial=1,
            )
            assert stage["summary"]["offered"] == 4
            assert stage["summary"]["completed"] == 4
            assert stage["summary"]["rejected"] == 0
            assert stage["server_metrics_delta"] is not None
            assert stage["server_metrics_delta"]['llm_requests_total{outcome="length"}'] == 4.0
            assert stage["server_metrics_delta"]["llm_generated_tokens_total"] == 12.0
            assert len(stage["requests"]) == 4
            assert all(r["output_tokens"] == 3 for r in stage["requests"])
            # Ensure report round-trips cleanly as JSON.
            json.dumps(stage)

    asyncio.run(check())
