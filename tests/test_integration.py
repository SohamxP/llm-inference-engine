import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from engine.api import app
from engine.decode import steps


@pytest.mark.skipif(not os.getenv("RUN_MODEL_TESTS"), reason="requires DistilGPT2 weights")
def test_concurrent_generation():
    import torch

    with TestClient(app) as client:
        scheduler = app.state.scheduler

        def request(i):
            prompt = "The future of artificial intelligence is" * i
            response = client.post("/generate", json={"prompt": prompt, "max_new_tokens": i+3})
            response.raise_for_status()
            return prompt, [json.loads(line) for line in response.iter_lines()]

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(request, range(1, 5)))
        for i, (prompt, events) in enumerate(results, 1):
            ids = torch.tensor([scheduler.tokenizer.encode(prompt)], device=scheduler.model.device)
            expected = []
            for token, _ in steps(scheduler.model, ids, i+3, cached=False):
                expected.append(token.item())
                if token.item() == scheduler.tokenizer.eos_token_id:
                    break
            assert [event["token_id"] for event in events] == expected
            assert events[-1]["text"] == scheduler.tokenizer.decode(expected, skip_special_tokens=True)


@pytest.mark.skipif(not os.getenv("RUN_MODEL_TESTS"), reason="requires DistilGPT2 weights")
def test_shared_prefix_across_requests():
    import torch

    with TestClient(app) as client:
        scheduler = app.state.scheduler
        for suffix in (" today", " tomorrow"):
            prompt = "The future of artificial intelligence is" * 24 + suffix
            response = client.post("/generate", json={"prompt": prompt, "max_new_tokens": 5})
            response.raise_for_status()
            events = [json.loads(line) for line in response.iter_lines()]
            ids = torch.tensor([scheduler.tokenizer.encode(prompt)], device=scheduler.model.device)
            expected = []
            for token, _ in steps(scheduler.model, ids, 5, cached=False):
                expected.append(token.item())
                if token.item() == scheduler.tokenizer.eos_token_id:
                    break
            assert [event["token_id"] for event in events] == expected
        stats = client.get("/cache").json()
        assert stats["requests"] == 2 and stats["hits"] == 1
        assert stats["reused_tokens"] == 128
        assert 0 < stats["bytes"] <= stats["budget_bytes"]
        metrics = client.get("/metrics").text
        assert "llm_prefix_requests_total 2.0" in metrics
        assert "llm_prefix_hits_total 1.0" in metrics
        assert "llm_prefix_reused_tokens_total 128.0" in metrics
