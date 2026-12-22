from dataclasses import dataclass, field

import torch

from engine.prefix import PrefixCache


@dataclass
class _Sequence:
    blocks: list[int] = field(default_factory=list)
    length: int = 0


class PagedKVPool:
    """Single-worker storage. KV chunks have shape [layers, 2, heads, tokens, width]."""

    def __init__(self, blocks, block_size, layers, heads, width, *, dtype, device):
        if min(blocks, block_size, layers, heads, width) < 1:
            raise ValueError("KV pool dimensions must be positive")
        self._pages = torch.empty((blocks, layers, 2, heads, block_size, width),
                                  dtype=dtype, device=device)
        self.block_size = block_size
        self.block_bytes = self._pages[0].nbytes
        self.cow_bytes = 0
        self._free = list(reversed(range(blocks)))
        self._refs = [0] * blocks
        self._sequences = {}

    def create(self, key, *, share_from=None, length=None):
        """Fork the current prefix, including its possibly partial tail."""
        if key is None or key in self._sequences:
            raise ValueError("Expected a new non-null sequence key")
        sequence = _Sequence()
        if share_from is not None:
            parent = self._sequences[share_from]
            length = parent.length if length is None else length
            if not 0 <= length <= parent.length:
                raise ValueError("Invalid shared prefix length")
            count = (length + self.block_size - 1) // self.block_size
            sequence = _Sequence(parent.blocks[:count], length)
            for block in sequence.blocks:
                self._refs[block] += 1
        self._sequences[key] = sequence

    def length(self, key):
        return self._sequences[key].length

    def release(self, key):
        """Drop this sequence's references on completion or cancellation."""
        for block in self._sequences.pop(key).blocks:
            self._refs[block] -= 1
            if self._refs[block] == 0:
                self._free.append(block)

    @torch.inference_mode()
    def append(self, key, kv):
        sequence = self._sequences[key]
        sample = self._pages[0]
        if (kv.ndim != 5 or kv.shape[:3] != sample.shape[:3] or kv.size(-1) != sample.size(-1)
                or kv.dtype != sample.dtype or kv.device != sample.device or kv.size(-2) < 1):
            raise ValueError("Invalid KV chunk")
        size = self.block_size
        offset = sequence.length % size
        end = sequence.length + kv.size(-2)
        extra = (end + size - 1) // size - len(sequence.blocks)
        cow = bool(offset and self._refs[sequence.blocks[-1]] > 1)
        needed = extra + int(cow)
        if needed > len(self._free):
            raise BufferError("KV block pool exhausted")

        # Stage in free pages or beyond the visible end of an exclusive tail.
        # Publish the table and length only after every copy succeeds.
        reserved = self._free[-needed:] if needed else []
        targets = []
        if offset:
            old = sequence.blocks[-1]
            tail = reserved[0] if cow else old
            if cow:
                self.cow_bytes += offset * (self.block_bytes // size)
                self._pages[tail, ..., :offset, :].copy_(self._pages[old, ..., :offset, :])
            targets.append(tail)
        targets.extend(reserved[int(cow):])
        consumed = 0
        for block in targets:
            count = min(size - offset, kv.size(-2) - consumed)
            self._pages[block, ..., offset:offset + count, :].copy_(kv[..., consumed:consumed + count, :])
            consumed += count
            offset = 0

        if needed:
            del self._free[-needed:]
            for block in reserved:
                self._refs[block] = 1
        if cow:
            self._refs[old] -= 1
            sequence.blocks[-1] = tail
        sequence.blocks.extend(reserved[int(cow):])
        sequence.length = end

    def read(self, key):
        """Materialize an independent dense chunk in logical token order."""
        sequence = self._sequences[key]
        if not sequence.blocks:
            return self._pages[0, ..., :0, :].clone()
        return torch.cat([self._pages[b] for b in sequence.blocks], dim=-2)[..., :sequence.length, :]

    def stats(self):
        occupied = len(self._refs) - len(self._free)
        used = {}
        for sequence in self._sequences.values():
            remaining = sequence.length
            for block in sequence.blocks:
                used[block] = max(used.get(block, 0), min(remaining, self.block_size))
                remaining -= self.block_size
        return dict(reserved_bytes=self._pages.nbytes, used_blocks=occupied,
                    free_blocks=len(self._free), references=sum(self._refs),
                    unused_tail_slots=occupied * self.block_size - sum(used.values()))


class PagedBatchStorage:
    """Bridge the model's dense forward cache and persistent per-request pages."""

    def __init__(self, model, max_rows, block_size=16, *, token_capacity=0):
        config = model.config
        blocks_per_row = (config.max_position_embeddings + block_size - 1) // block_size
        blocks = max_rows * blocks_per_row
        if token_capacity:
            blocks = min(blocks, token_capacity // block_size)
        heads = config.num_attention_heads
        kv_heads = getattr(config, "num_key_value_heads", heads)
        width = getattr(config, "head_dim", None) or config.hidden_size // heads
        self.pool = PagedKVPool(blocks, block_size, config.num_hidden_layers,
                                kv_heads, width,
                                dtype=model.dtype, device=model.device)
        self.prefixes = None
        self.rows = []
        self.next_key = 0

    def retain(self, keep):
        for i, key in enumerate(self.rows):
            if i not in keep:
                self.pool.release(key)
        self.rows = [self.rows[i] for i in keep]

    def add_row(self, source=None, length=None):
        key = self.next_key
        self.next_key += 1
        self.pool.create(key, share_from=source, length=length)
        self.rows.append(key)
        return key

    def materialize(self, lengths, keys=None):
        from transformers import DynamicCache

        width = max(lengths)
        rows = [torch.nn.functional.pad(self.pool.read(key), (0, 0, width - length, 0))
                for key, length in zip(self.rows if keys is None else keys, lengths, strict=True)]
        batch = torch.stack(rows, dim=2)  # layers, K/V, rows, heads, positions, width
        return DynamicCache((layer[0], layer[1]) for layer in batch)

    def save(self, cache, lengths, *, arrivals):
        for i, length in enumerate(lengths):
            if arrivals and self.prefixes is None:
                key = self.add_row()
            elif arrivals:
                key = self.rows[len(self.rows) - len(lengths) + i]
            else:
                key = self.rows[i]
            count = length - self.pool.length(key) if arrivals else 1
            self.append_cache(key, cache, i, count)

    def append_cache(self, key, cache, row, count):
        chunk = torch.stack([torch.stack([t[row, :, -count:] for t in (layer.keys, layer.values)])
                             for layer in cache.layers])
        while True:
            try:
                self.pool.append(key, chunk)
                break
            except BufferError:
                if self.prefixes is None or not self.prefixes.entries:
                    raise
                self.prefixes.evict()


class PagedPrefixCache(PrefixCache):
    """LRU of immutable prefix references into the worker's active KV pool."""

    def __init__(self, storage, budget, block=64):
        super().__init__(budget, block)
        self.storage = storage
        storage.prefixes = self

    def prepare(self, prompts):
        matches = [self.match(prompt) for prompt in prompts]
        suffix = max(len(p) - n for p, (_, n) in zip(prompts, matches))
        skips = [max(0, len(p) - suffix) for p in prompts]
        keys = []
        for (source, _), skip in zip(matches, skips):
            if skip:
                self.entries.move_to_end(source)
            keys.append(self.storage.add_row(source if skip else None, skip))
        self.requests += len(prompts)
        self.hits += sum(n > 0 for n in skips)
        self.reused += sum(skips)
        return suffix, self.storage.materialize(skips, keys) if any(skips) else None

    def evict(self):
        key, charge = self.entries.popitem(last=False)
        self.storage.pool.release(key)
        self.bytes -= charge
        self.evictions += 1

    def remember(self, prompts, cache, *, rows=None):
        pool = self.storage.pool
        rows = self.storage.rows[-len(prompts):] if rows is None else rows
        for prompt, row in zip(prompts, rows, strict=True):
            key = self.key(prompt)
            if not key or key in self.entries:
                continue
            charge = ((len(key) + pool.block_size - 1) // pool.block_size) * pool.block_bytes
            if charge > self.budget:
                continue
            while self.bytes + charge > self.budget:
                self.evict()
            pool.create(key, share_from=row, length=len(key))
            self.entries[key] = charge
            self.bytes += charge
