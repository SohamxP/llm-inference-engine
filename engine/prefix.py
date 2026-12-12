from collections import OrderedDict
from dataclasses import dataclass

import torch
from transformers import DynamicCache


@dataclass
class Entry:
    layers: list
    size: int


class PrefixCache:
    """Model-local LRU of detached prompt KV snapshots, owned by one worker."""

    def __init__(self, budget=64 * 1024**2, block=64):
        if budget < 0 or block < 1:
            raise ValueError("Invalid prefix cache capacity or block size")
        self.budget = budget
        self.block = block
        self.entries = OrderedDict()
        self.bytes = 0
        self.reused = 0
        self.hits = 0
        self.requests = 0
        self.evictions = 0

    def key(self, prompt):
        if not self.budget:
            return ()
        # Always run at least the last prompt token to obtain next-token logits.
        length = (len(prompt) - 1) // self.block * self.block
        return tuple(prompt[:length])

    def match(self, prompt):
        key = self.key(prompt)
        if not key:
            return (), 0
        if key in self.entries:
            return key, len(key)
        best, matched = (), 0
        for candidate in reversed(self.entries):
            limit = min(len(candidate), len(key))
            if limit <= matched or candidate[:matched] != key[:matched]:
                continue
            for end in range(matched + self.block, limit + 1, self.block):
                if candidate[end-self.block:end] != key[end-self.block:end]:
                    break
                best, matched = candidate, end
            if matched == len(key):
                break
        return best, matched

    def prepare(self, prompts):
        matches = [self.match(p) for p in prompts]
        self.requests += len(prompts)
        # All rows must evaluate the same number of suffix positions. Short
        # rows use ordinary left padding, even if they have no matching entry.
        suffix = max(len(p) - length for p, (_, length) in zip(prompts, matches))
        skips = [max(0, len(p) - suffix) for p in prompts]
        width = max(skips)
        if not width:
            return suffix, None
        rows = []
        for (key, _), skip in zip(matches, skips):
            if skip:
                self.entries.move_to_end(key)
                rows.append(self.entries[key].layers)
            else:
                rows.append(None)
        template = next(row for row in rows if row is not None)

        def stack(layer, kind):
            parts = []
            for row, skip in zip(rows, skips):
                if not skip:
                    ref = template[layer][kind]
                    part = ref.new_zeros((1, ref.size(1), width, ref.size(3)))
                else:
                    part = row[layer][kind][:, :, :skip]
                    if skip < width:
                        part = torch.nn.functional.pad(part, (0, 0, width - skip, 0))
                parts.append(part)
            return torch.cat(parts) if len(parts) > 1 else parts[0]

        self.hits += sum(skip > 0 for skip in skips)
        self.reused += sum(skips)
        return suffix, DynamicCache((stack(i, 0), stack(i, 1)) for i in range(len(template)))

    def remember(self, prompts, cache):
        for row, prompt in enumerate(prompts):
            key = self.key(prompt)
            if not key or key in self.entries:
                continue
            start = cache.layers[0].keys.size(2) - len(prompt)
            views = [
                tuple(t[row:row+1, :, start:start+len(key)] for t in (layer.keys, layer.values))
                for layer in cache.layers
            ]
            size = sum(t.nbytes for pair in views for t in pair)
            if size > self.budget:
                continue
            while self.bytes + size > self.budget:
                _, old = self.entries.popitem(last=False)
                self.bytes -= old.size
                self.evictions += 1
            # A slice would retain the entire padded batch allocation.
            layers = [tuple(t.clone() for t in pair) for pair in views]
            self.entries[key] = Entry(layers, size)
            self.bytes += size
