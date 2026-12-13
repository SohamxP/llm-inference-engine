"""One small sequential run against the public demo. No retries or concurrency."""
import hashlib
import json
import math
import statistics
import time
from datetime import datetime, timezone

import httpx

URL = "https://inference.sohampanchal.dev/generate"
PROMPT = "The future of artificial intelligence is"
CASES = [(1, 8), (1, 32), (16, 16)]
METRICS = ("first_ms", "total_ms", "tokens_s", "decode_tokens_s")


def measure(client, repeats, limit):
    payload = dict(prompt=PROMPT * repeats, max_new_tokens=limit, temperature=0.8, seed=42)
    tokens = []
    times = []
    started = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    with client.stream("POST", URL, json=payload) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            times.append(time.perf_counter() - start)
            event = json.loads(line)
            if "error" in event:
                raise RuntimeError("Generation failed")
            tokens.append(event["token_id"])
    elapsed = time.perf_counter() - start
    if not tokens or event.get("finish_reason") not in ("length", "eos"):
        raise RuntimeError("Incomplete response")
    span = times[-1] - times[0]
    # Exclude coalesced streams from the decode estimate.
    decode = (len(tokens) - 1) / span if span >= .01 else None
    return dict(utc=started, repeats=repeats, limit=limit, tokens=len(tokens),
                reason=event["finish_reason"], first_ms=times[0]*1000, total_ms=elapsed*1000,
                tokens_s=len(tokens)/elapsed, decode_tokens_s=decode,
                arrivals_ms=[round(t*1000, 3) for t in times],
                text_sha256=hashlib.sha256(event["text"].encode()).hexdigest())


def summarize(rows):
    for repeats, limit in CASES:
        group = [r for r in rows if (r["repeats"], r["limit"]) == (repeats, limit)]
        print(repeats, limit, "distinct outputs", len({r["text_sha256"] for r in group}))
        for name in METRICS:
            values = sorted(r[name] for r in group if r[name] is not None)
            if values:
                print(name, len(values), round(statistics.median(values), 2),
                      round(values[math.ceil(.95 * len(values))-1], 2))


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--run"]:
        with httpx.Client(timeout=40) as client:
            for i in range(9):
                if i:
                    time.sleep(2)
                print(json.dumps(measure(client, *CASES[i % 3])), flush=True)
    elif len(sys.argv) == 2:
        with open(sys.argv[1]) as data:
            summarize([json.loads(line) for line in data])
    else:
        raise SystemExit("Specify --run for nine live requests or a JSONL file to summarize.")
