import statistics
import time

from engine.decode import batch, load_model


def main():
    model, tokenizer = load_model()
    prompts = [tokenizer.encode("The future of artificial intelligence is" * n)
               for n in (1, 2, 4, 8)]

    def measure(size):
        start = time.perf_counter()
        outputs = [[] for _ in prompts]
        latencies = []
        for offset in range(0, len(prompts), size):
            group = prompts[offset:offset+size]
            for i, token, reason in batch(model, group, [32]*size, tokenizer.eos_token_id):
                outputs[offset+i].append(token)
                if reason:
                    latencies.append(1000 * (time.perf_counter() - start))
        return outputs, sum(map(len, outputs)) / (time.perf_counter() - start), latencies

    reference = measure(1)[0]
    measure(4)
    print(model.device, "four simultaneous arrivals")
    results = {1: [], 4: []}
    for i in range(6):
        for size in ((1, 4) if i % 2 else (4, 1)):
            outputs, rate, latency = measure(size)
            if outputs != reference:
                raise RuntimeError("Batched tokens differ")
            results[size].append((rate, latency))
    for size, rows in results.items():
        print(size, "median tokens/s", statistics.median(r for r, _ in rows),
              "median completion ms", statistics.median(t for _, times in rows for t in times))


if __name__ == "__main__":
    main()
