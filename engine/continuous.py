import torch

from engine.decode import select_token
from engine.paged import PagedBatchStorage


class ContinuousBatch:
    """Keep the last prediction outside the cache until the next decode step."""

    def __init__(self, model, prefixes=None, *, paged_rows=0, storage=None):
        self.prefixes = prefixes
        self.model = model
        self.storage = PagedBatchStorage(model, paged_rows) if paged_rows else storage
        self.cache = None
        self.lengths = []

    @torch.inference_mode()
    def advance(self, keep, prompts, temperatures, generators=None):
        """Decode surviving rows and prefill arrivals, in that order."""
        device = self.model.device
        lengths = [self.lengths[i] + 1 for i in keep]
        lengths.extend(map(len, prompts))
        if not lengths or max(lengths) > self.model.config.max_position_embeddings:
            raise ValueError("Invalid active context")
        logits = []
        caches = []
        if self.storage:
            self.storage.retain(keep)
        if keep:
            ids = self.tokens
            if keep != list(range(len(self.lengths))):
                indices = torch.tensor(keep, device=device)
                ids = ids.index_select(0, indices)
                # Remove common left padding when the longest row leaves.
                width = max(lengths[:len(keep)]) - 1
                if not self.storage:
                    select_rows(self.cache, keep, indices, width)
            past = self.storage.materialize([self.lengths[i] for i in keep]) if self.storage else self.cache
            output = self._forward(ids, lengths[:len(keep)], past)
            logits.append(output.logits[:, -1])
            if self.storage:
                self.storage.save(output.cache, lengths[:len(keep)], arrivals=False)
            else:
                caches.append(output.cache)
        if prompts:
            width, cache = max(map(len, prompts)), None
            if self.prefixes is not None:
                width, cache = self.prefixes.prepare(prompts)
            ids = torch.tensor([[0] * (width - len(p)) + p[-width:] for p in prompts], device=device)
            output = self._forward(ids, lengths[len(keep):], cache)
            logits.append(output.logits[:, -1])
            if self.storage:
                self.storage.save(output.cache, lengths[len(keep):], arrivals=True)
            else:
                caches.append(output.cache)
            if self.prefixes is not None:
                self.prefixes.remember(prompts, output.cache)

        if caches:
            self.cache = caches[0]
        if len(caches) == 2:
            merge(*caches, max(lengths))
        self.lengths = lengths
        temps = torch.tensor(temperatures, device=device)[:, None] if any(temperatures) else None
        scores = torch.cat(logits) if len(logits) > 1 else logits[0]
        if generators and any(g is not None for g in generators):
            # Each seeded request owns its RNG across row changes and batch refills.
            self.tokens = torch.cat([
                select_token(scores[i:i+1], temps[i:i+1] if temp else None, generator)
                for i, (temp, generator) in enumerate(zip(temperatures, generators, strict=True))
            ])
        else:
            self.tokens = select_token(scores, temps)
        return self.tokens.flatten().tolist()

    def _forward(self, ids, lengths, cache):
        width = max(lengths)
        offsets = torch.tensor(lengths, device=ids.device)[:, None] - width
        positions = offsets + torch.arange(width, device=ids.device)
        return self.model(input_ids=ids, attention_mask=(positions >= 0).long(),
                          position_ids=positions[:, -ids.size(1):].clamp_min(0),
                          cache=cache, use_cache=True, logits_to_keep=1)


def select_rows(cache, keep, indices, width):
    # Views survive only until the next DynamicLayer.update concatenates the new token.
    contiguous = keep == list(range(keep[0], keep[0] + len(keep)))

    def select(tensor):
        if contiguous:
            return tensor[keep[0]:keep[0]+len(keep), :, -width:]
        return tensor[:, :, -width:].index_select(0, indices)

    for layer in cache.layers:
        layer.keys = select(layer.keys)
        layer.values = select(layer.values)


def merge(old, new, width):
    """Reuse initialized dense layers. DynamicCache construction copies every tensor."""
    def pad(tensor):
        extra = width - tensor.size(2)
        return torch.nn.functional.pad(tensor, (0, 0, extra, 0)) if extra else tensor

    for a, b in zip(old.layers, new.layers, strict=True):
        a.keys = torch.cat((pad(a.keys), pad(b.keys)))
        a.values = torch.cat((pad(a.values), pad(b.values)))
