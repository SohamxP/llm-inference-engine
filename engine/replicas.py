"""Launch independent inference replica subprocesses behind the load-aware router."""
import argparse
import asyncio
import os
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager

import httpx
import uvicorn

from engine.router import VALID_POLICIES, create_router_app


def reserve_ports(count: int) -> list[int]:
    sockets = []
    try:
        for _ in range(count):
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            sockets.append(sock)
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


async def wait_ready(url: str, timeout_s: float = 60.0):
    deadline = time.perf_counter() + timeout_s
    async with httpx.AsyncClient(trust_env=False, timeout=2.0) as client:
        while time.perf_counter() < deadline:
            try:
                resp = await client.get(f"{url}/health")
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.1)
    raise TimeoutError(f"Replica {url} failed to become ready within {timeout_s}s")


@asynccontextmanager
async def replica_cluster(
    num_replicas: int,
    policy: str = "least_load",
    device: str = "cpu",
    model: str = "distilgpt2",
    kv_backend: str = "paged",
    prefix_cache_mib: int = 0,
    poll_interval_s: float = 0.25,
    extra_env: dict[str, str] | None = None,
):
    """Start N independent Uvicorn replica subprocesses and one loopback router."""
    ports = reserve_ports(num_replicas)
    urls = [f"http://127.0.0.1:{port}" for port in ports]
    procs = []
    try:
        for port in ports:
            env = os.environ.copy()
            env.update(
                ENGINE_MODEL=model,
                ENGINE_DEVICE=device,
                KV_BACKEND=kv_backend,
                PREFIX_CACHE_MIB=str(prefix_cache_mib),
                PUBLIC_DEMO="0",
            )
            if extra_env:
                env.update(extra_env)
            cmd = [
                sys.executable,
                "-m",
                "uvicorn",
                "engine.api:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ]
            procs.append(subprocess.Popen(cmd, env=env))
        await asyncio.gather(*(wait_ready(url) for url in urls))

        router_app = create_router_app(
            replica_urls=urls,
            policy=policy,
            poll_interval_s=poll_interval_s,
        )
        config = uvicorn.Config(router_app, log_level="warning", limit_concurrency=128)
        server = uvicorn.Server(config)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            router_port = sock.getsockname()[1]
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Router failed to start")
                    await asyncio.sleep(0.01)
                router_url = f"http://127.0.0.1:{router_port}"
                yield router_url, urls, router_app, procs
            finally:
                server.should_exit = True
                await task
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--policy", choices=VALID_POLICIES, default="least_load")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--model", choices=["distilgpt2", "smollm2-135m"], default="distilgpt2")
    parser.add_argument("--kv-backend", choices=["dense", "paged"], default="paged")
    parser.add_argument("--prefix-cache-mib", type=int, default=0)
    args = parser.parse_args()

    async def serve():
        async with replica_cluster(
            num_replicas=args.replicas,
            policy=args.policy,
            device=args.device,
            model=args.model,
            kv_backend=args.kv_backend,
            prefix_cache_mib=args.prefix_cache_mib,
        ) as (router_url, replica_urls, _, _):
            print(f"Router listening at {router_url} ({args.policy}) -> {replica_urls}", flush=True)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                pass

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
