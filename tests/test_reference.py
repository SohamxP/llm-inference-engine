"""Unit tests for the external reference benchmark harness."""
from benchmarks.reference import format_table, summarize_samples


def test_summarize_and_format_reference_table():
    samples = [
        {
            "workload": "single_16x32",
            "mode": "hf_generate",
            "trial": 1,
            "total_ms": 200.0,
            "per_request_ms": [200.0],
            "first_token_ms": None,
            "output_tokens": 32,
        },
        {
            "workload": "single_16x32",
            "mode": "hf_generate",
            "trial": 2,
            "total_ms": 220.0,
            "per_request_ms": [220.0],
            "first_token_ms": None,
            "output_tokens": 32,
        },
        {
            "workload": "single_16x32",
            "mode": "engine_dense",
            "trial": 1,
            "total_ms": 150.0,
            "per_request_ms": [150.0],
            "first_token_ms": [8.0],
            "output_tokens": 32,
        },
        {
            "workload": "single_16x32",
            "mode": "engine_dense",
            "trial": 2,
            "total_ms": 160.0,
            "per_request_ms": [160.0],
            "first_token_ms": [9.0],
            "output_tokens": 32,
        },
    ]
    summary = summarize_samples(samples)
    assert len(summary["rows"]) == 2
    hf_row = next(r for r in summary["rows"] if r["mode"] == "hf_generate")
    eng_row = next(r for r in summary["rows"] if r["mode"] == "engine_dense")
    assert hf_row["total_p50_ms"] == 210.0
    assert hf_row["first_p50_ms"] is None
    assert eng_row["total_p50_ms"] == 155.0
    assert eng_row["first_p50_ms"] == 8.5

    report = {
        "model": "distilgpt2",
        "revision": "2290a62682d06624634c1f46a6ad5be0f47f38aa",
        "device": "cpu",
        "dtype": "torch.float32",
        "transformers": "x.y.z",
        "torch": "2.x",
        "trials": 2,
        "summary": summary,
    }
    table = format_table(report)
    assert "| single_16x32 | engine_dense | 2 |" in table
    assert "| single_16x32 | hf_generate | 2 |" in table
