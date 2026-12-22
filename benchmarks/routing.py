"""Compare round_robin vs least_load across independent real DistilGPT2 replica processes."""
import argparse
import asyncio
import json
import platform
import statistics
import time
from pathlib import Path

import httpx
import torch
import transformers
import uvicorn

from benchmarks.load import SLO, DEFAULT_REVISION, run_stage, verify_greedy_references, wait_for_idle
from engine.replicas import replica_cluster
from engine.router import create_router_app


async def send_background_load(replica_url: str, count: int, prompt_tokens: int, max_new_tokens: int):
    """Apply direct background load to one replica so /health exposes asymmetric contention."""
    payload = {"prompt": " a" * prompt_tokens, "max_new_tokens": max_new_tokens, "temperature": 0}
    async with httpx.AsyncClient(base_url=replica_url, trust_env=False, timeout=60.0) as client:
        async def one():
            async with client.stream("POST", "/generate", json=payload) as resp:
                resp.raise_for_status()
                async for _ in resp.aiter_lines():
                    pass

        await asyncio.gather(*(one() for _ in range(count)))


async def run_policy_trial(
    router_url: str,
    replica_urls: list[str],
    policy: str,
    trial: int,
    references: dict,
    args,
    slo: SLO,
):
    async with httpx.AsyncClient(base_url=router_url, trust_env=False, timeout=args.timeout) as client:
        await wait_for_idle(client)
        # Wait briefly if replicas are draining previous background tasks.
        await asyncio.sleep(0.2)
        bg_tasks = []
        if args.asymmetric_bg > 0:
            bg_tasks.append(asyncio.create_task(
                send_background_load(
                    replica_urls[0],
                    count=args.asymmetric_bg,
                    prompt_tokens=args.bg_prompt_tokens,
                    max_new_tokens=args.bg_output_tokens,
                )
            ))
            # Let the router health poller observe the direct load on replica-0.
            await asyncio.sleep(0.35)

        before = (await client.get("/replicas")).json()["replicas"]
        stage = await run_stage(
            client,
            rate_rps=args.rate,
            duration_s=args.duration,
            arrival="deterministic",
            seed=args.seed + trial,
            prompt_shapes=args.shapes,
            timeout_s=args.timeout,
            slo=slo,
            trial=trial,
            references=references,
        )
        after = (await client.get("/replicas")).json()["replicas"]
        if bg_tasks:
            await asyncio.gather(*bg_tasks)
        await wait_for_idle(client)

    per_replica = [
        {
            "id": a["id"],
            "dispatched": a["dispatched"] - b["dispatched"],
            "completed": a["completed"] - b["completed"],
            "rejected": a["rejected"] - b["rejected"],
            "errors": a["errors"] - b["errors"],
        }
        for b, a in zip(before, after, strict=True)
    ]
    return {
        "policy": policy,
        "trial": trial,
        "per_replica_delta": per_replica,
        "summary": stage["summary"],
        "requests": stage["requests"],
    }


async def run_benchmark(args):
    slo = SLO(
        ttft_ms=args.slo_ttft_ms,
        tpot_ms=args.slo_tpot_ms,
        goodput_fraction=0.90,
        max_rejection_rate=0.05,
    )
    policies = ("round_robin", "least_load")
    stages = []
    # Keep replica subprocesses alive across both policies for matched model state/memory.
    async with replica_cluster(
        num_replicas=args.replicas,
        policy="round_robin",
        device=args.device,
        model="distilgpt2",
        kv_backend="paged",
        prefix_cache_mib=0,
        poll_interval_s=0.1,
    ) as (_, replica_urls, _, procs):
        # Warm up every replica independently and collect greedy references.
        references = None
        for url in replica_urls:
            async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=60.0) as client:
                refs = await verify_greedy_references(client, args.shapes)
                if references is None:
                    references = refs
                elif refs != references:
                    raise RuntimeError(f"Replica {url} produced mismatched greedy tokens")
                await wait_for_idle(client)

        for trial in range(1, args.trials + 1):
            order = policies if trial % 2 else tuple(reversed(policies))
            for policy in order:
                router_app = create_router_app(
                    replica_urls=replica_urls,
                    policy=policy,
                    poll_interval_s=0.1,
                )
                import socket
                config = uvicorn.Config(router_app, log_level="warning", limit_concurrency=128)
                server = uvicorn.Server(config)
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                    task = asyncio.create_task(server.serve(sockets=[sock]))
                    try:
                        while not server.started:
                            if task.done():
                                await task
                                raise RuntimeError("Router failed to start")
                            await asyncio.sleep(0.01)
                        result = await run_policy_trial(
                            f"http://127.0.0.1:{port}",
                            replica_urls,
                            policy,
                            trial,
                            references,
                            args,
                            slo,
                        )
                        stages.append(result)
                        s = result["summary"]
                        counts = {r["id"]: r["dispatched"] for r in result["per_replica_delta"]}
                        print(
                            f"trial={trial} policy={policy} counts={counts} "
                            f"completed={s['completed']}/{s['offered']} goodput={s['goodput_rps']:.2f} "
                            f"attain={s['slo_attainment']*100:.1f}% "
                            f"ttft_p50={s['ttft_ms']['p50']} ttft_p95={s['ttft_ms']['p95']} ms "
                            f"tpot_p95={s['tpot_ms']['p95']} ms",
                            flush=True,
                        )
                    finally:
                        server.should_exit = True
                        await task

        replica_pids = [p.pid for p in procs]

    by_policy = {}
    for policy in policies:
        runs = [st for st in stages if st["policy"] == policy]
        by_policy[policy] = {
            "trials": len(runs),
            "median_ttft_p50_ms": round(statistics.median(r["summary"]["ttft_ms"]["p50"] for r in runs), 2),
            "median_ttft_p95_ms": round(statistics.median(r["summary"]["ttft_ms"]["p95"] for r in runs), 2),
            "median_tpot_p95_ms": round(statistics.median(r["summary"]["tpot_ms"]["p95"] for r in runs), 2),
            "median_e2e_p95_ms": round(statistics.median(r["summary"]["e2e_ms"]["p95"] for r in runs), 2),
            "median_goodput_rps": round(statistics.median(r["summary"]["goodput_rps"] for r in runs), 3),
            "median_slo_attainment": round(statistics.median(r["summary"]["slo_attainment"] for r in runs), 4),
            "total_dispatched_by_replica": {
                f"replica-{i}": sum(r["per_replica_delta"][i]["dispatched"] for r in runs)
                for i in range(args.replicas)
            },
        }

    return {
        "benchmark": "multi_replica_routing",
        "model": "distilgpt2",
        "revision": DEFAULT_REVISION,
        "device": args.device,
        "replicas": args.replicas,
        "replica_isolation": "independent_uvicorn_subprocesses",
        "replica_pids": replica_pids,
        "kv_backend": "paged",
        "prefix_cache_mib": 0,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "workload": {
            "rate_rps": args.rate,
            "duration_s": args.duration,
            "trials": args.trials,
            "shapes": [list(s) for s in args.shapes],
            "asymmetric_bg_requests_on_replica_0": args.asymmetric_bg,
            "bg_prompt_tokens": args.bg_prompt_tokens,
            "bg_output_tokens": args.bg_output_tokens,
            "greedy_output_verified": True,
        },
        "slo": slo.as_dict(),
        "summary": by_policy,
        "stages": stages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--rate", type=float, default=3.0)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--asymmetric-bg", type=int, default=3)
    parser.add_argument("--bg-prompt-tokens", type=int, default=96)
    parser.add_argument("--bg-output-tokens", type=int, default=48)
    parser.add_argument("--slo-ttft-ms", type=float, default=500.0)
    parser.add_argument("--slo-tpot-ms", type=float, default=100.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.shapes = ((16, 8), (24, 10))
    if args.output.exists():
        parser.error("Choose a new output path")

    report = asyncio.run(run_benchmark(args))
    with args.output.open("x") as stream:
        json.dump(report, stream, separators=(",", ":"))
        stream.write("\n")
    print("\nSummary:", json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
