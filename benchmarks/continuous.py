"""Compare scheduling policies for a burst of eight requests."""
import statistics
import time

from engine.continuous import ContinuousBatch
from engine.decode import load_model, steps


def measure(model, prompts, limits, eos, refill):
    outputs = [[] for _ in prompts]
    completed = []
    group = ContinuousBatch(model)
    keep = []
    active = []
    cursor = 0
    start = time.perf_counter()
    while active or cursor < len(prompts):
        end = min(cursor + 4 - len(active), len(prompts)) if refill or not active else cursor
        active.extend(range(cursor, end))
        tokens = group.advance(keep, prompts[cursor:end], [0.] * len(active))
        cursor = end
        keep = []
        for row, (request, token) in enumerate(zip(active, tokens, strict=True)):
            outputs[request].append(token)
            if token == eos or len(outputs[request]) == limits[request]:
                completed.append((time.perf_counter() - start) * 1000)
            else:
                keep.append(row)
        active = [active[i] for i in keep]
    return outputs, completed


def main():
    import torch

    model, tokenizer = load_model()
    print(model.device)
    prompts = [tokenizer.encode("The future of artificial intelligence is" * n)
               for n in (1, 2, 4, 8, 3, 1, 5, 2)]
    limits = [64, 4, 8, 12, 4, 8, 12, 4]
    eos = tokenizer.eos_token_id
    expected = []
    for prompt, limit in zip(prompts, limits):
        ids = torch.tensor([prompt], device=model.device)
        row = []
        for token, _ in steps(model, ids, limit):
            row.append(token.item())
            if row[-1] == eos:
                break
        expected.append(row)
    results = {False: [], True: []}
    for i in range(7):
        for refill in (bool(i % 2), not bool(i % 2)):
            outputs, times = measure(model, prompts, limits, eos, refill)
            if outputs != expected:
                raise RuntimeError("Output differs from independent decoding")
            if i:
                results[refill].append(times)
    for refill, runs in results.items():
        print("refill", refill, "median completion ms",
              statistics.median(t for run in runs for t in run),
              "median burst ms", statistics.median(run[-1] for run in runs))


if __name__ == "__main__":
    main()
