from dataclasses import dataclass, field

import torch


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
        self._free = list(reversed(range(blocks)))
        self._refs = [0] * blocks
        self._sequences = {}

    def create(self, key, *, share_from=None):
        """Fork the current prefix, including its possibly partial tail."""
        if key is None or key in self._sequences:
            raise ValueError("Expected a new non-null sequence key")
        sequence = _Sequence()
        if share_from is not None:
            parent = self._sequences[share_from]
            sequence = _Sequence(parent.blocks.copy(), parent.length)
            for block in sequence.blocks:
                self._refs[block] += 1
        self._sequences[key] = sequence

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
