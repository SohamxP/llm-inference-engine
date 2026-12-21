from dataclasses import dataclass

import torch

from engine.decode import select_token


@dataclass
class Row:
    prompt: list[int]
    position: int
    cache: object
    page_key: int | None
    token: int | None = None


class ChunkedBatch:
    """One bounded scheduling turn. Each row gets its own unpadded forward."""

    def __init__(self, model, prefixes, storage, budget):
        self.model = model
        self.prefixes = prefixes
        self.storage = storage
        self.budget = budget
        self.rows = []
        self.work = []

    @torch.inference_mode()
    def advance(self, keep, prompts, temperatures, generators):
        if not 0 < len(keep) + len(prompts) <= self.budget:
            raise ValueError("Insufficient token budget for admitted rows")
        self.rows = [self.rows[i] for i in keep]
        if self.storage:
            self.storage.retain(keep)
        for prompt in prompts:
            suffix, cache = self.prefixes.prepare([prompt])
            key = self.storage.rows[-1] if self.storage else None
            # A paged prefix is already available as a dense cache for its first forward.
            self.rows.append(Row(prompt, len(prompt) - suffix, cache, key))

        decoding = [i for i, row in enumerate(self.rows) if row.token is not None]
        prefilling = [i for i, row in enumerate(self.rows) if row.token is None]
        pending = len(prefilling)
        remaining = self.budget - len(decoding)
        tokens = [None] * len(self.rows)
        self.work = []
        for i in decoding + prefilling:
            row = self.rows[i]
            prefill = row.token is None
            if prefill:
                count = min(len(row.prompt) - row.position, remaining // pending)
                ids = row.prompt[row.position:row.position + count]
                remaining -= count
                pending -= 1
            else:
                ids = [row.token]
            self.work.append((i, "prefill" if prefill else "decode", len(ids)))
            past = row.cache
            if self.storage and past is None and row.position:
                past = self.storage.materialize([row.position], [row.page_key])
            output = self.model(input_ids=torch.tensor([ids], device=self.model.device),
                                cache=past, use_cache=True, logits_to_keep=1)
            row.position += len(ids)
            if self.storage:
                self.storage.append_cache(row.page_key, output.cache, 0, len(ids))
                row.cache = None
            else:
                row.cache = output.cache
            if row.position < len(row.prompt):
                continue
            if prefill:
                if self.storage:
                    self.prefixes.remember([row.prompt], output.cache, rows=[row.page_key])
                else:
                    self.prefixes.remember([row.prompt], output.cache)
            temperature = temperatures[i]
            temps = torch.tensor([[temperature]], device=self.model.device) if temperature else None
            row.token = select_token(output.logits[:, -1], temps, generators[i]).item()
            tokens[i] = row.token
        return tokens
