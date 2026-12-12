"""Measure prefill through first token delivery to the scheduler."""
import statistics
import time

from engine.continuous import ContinuousBatch
from engine.decode import load_model
from engine.prefix import PrefixCache


def main():
    model, tokenizer = load_model()
    print(model.device, model.dtype)
    base = tokenizer.encode("The future of artificial intelligence is")

    def first(prompt, cache):
        group = ContinuousBatch(model, cache)
        start = time.perf_counter()
        token = group.advance([], [prompt], [0.])
        return token, (time.perf_counter() - start) * 1000

    for length in (64, 256, 768):
        prefix = (base * 128)[:length]
        warm = PrefixCache()
        first(prefix + [123], warm)
        timings = {"disabled": [], "miss": [], "hit": []}
        for i in range(12):
            prompt = prefix + [1000 + i]
            cases = [("disabled", None), ("miss", PrefixCache()), ("hit", warm)]
            tokens = []
            offset = i % 3
            for name, cache in cases[offset:] + cases[:offset]:
                token, elapsed = first(prompt, cache)
                tokens.append(token)
                if i >= 3:
                    timings[name].append(elapsed)
            if not tokens[0] == tokens[1] == tokens[2]:
                raise RuntimeError("First token mismatch")
        if warm.reused != length * 12:
            raise RuntimeError("Unexpected prefix reuse")
        print(length, "prefix tokens", warm.bytes, "bytes",
              {k: round(statistics.median(v), 2) for k, v in timings.items()}, flush=True)


if __name__ == "__main__":
    main()
