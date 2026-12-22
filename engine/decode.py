import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(device=None, *, revision=None):
    device = device or os.getenv("ENGINE_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2", padding_side="left", revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained("distilgpt2", revision=revision).to(device).eval()
    return model, tokenizer


def select_token(logits, temperatures, generator=None):
    token = logits.argmax(-1, keepdim=True)
    if temperatures is None:
        return token
    probs = (logits / temperatures.clamp_min(1e-5)).softmax(-1)
    sampled = torch.multinomial(probs, 1, generator=generator)
    return torch.where(temperatures > 0, sampled, token)


def steps(model, ids, count, *, cached=True, mask=None, temperatures=None):
    """Yield next token IDs and the cache after processing the input prefix."""
    if count < 1 or not ids.size(1) or ids.size(1) + count > model.config.max_position_embeddings:
        raise ValueError("Invalid generation length")
    cache = None
    for _ in range(count):
        with torch.inference_mode():
            positions = None
            if mask is not None:
                positions = (mask.cumsum(-1) - 1).clamp_min(0)[:, -ids.size(1):]
            output = model(input_ids=ids, use_cache=cached, cache=cache,
                           attention_mask=mask, position_ids=positions)
            logits = output.logits[:, -1]
            token = select_token(logits, temperatures)
            if mask is not None:
                mask = torch.cat((mask, torch.ones_like(token)), dim=1)
            cache = output.cache
            ids = token if cached else torch.cat((ids, token), dim=1)
            del output
        yield token, cache


def batch(model, prompts, limits, eos, temperatures=None, cancelled=None):
    """Emit (row, token ID, finish reason) for a fixed group of requests."""
    width = max(map(len, prompts))
    if len(prompts) != len(limits) or min(limits) < 1 or not all(prompts):
        raise ValueError("Each nonempty prompt needs a positive limit")
    ids = torch.tensor([[eos] * (width - len(p)) + p for p in prompts], device=model.device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts],
                        device=model.device)
    temps = None
    if temperatures and any(temperatures):
        temps = torch.tensor(temperatures, device=model.device).reshape(len(prompts), 1)
    active = set(range(len(prompts)))
    stream = steps(model, ids, max(limits), mask=mask, temperatures=temps)
    for n in range(1, max(limits) + 1):
        if cancelled:
            active = {i for i in active if not cancelled(i)}
        if not active:
            return
        tokens, _ = next(stream)
        for i, token in enumerate(tokens.flatten().tolist()):
            if i in active:
                reason = "eos" if token == eos else "length" if n == limits[i] else None
                if reason:
                    active.remove(i)
                yield i, token, reason
