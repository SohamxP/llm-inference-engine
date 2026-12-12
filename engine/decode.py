import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(device=None):
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2", padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device).eval()
    return model, tokenizer


def steps(model, ids, count, *, cached=True):
    """Yield next token IDs and the cache after processing the input prefix."""
    if count < 1 or not ids.size(1) or ids.size(1) + count > model.config.n_positions:
        raise ValueError("Invalid generation length")
    cache = None
    for _ in range(count):
        with torch.inference_mode():
            output = model(input_ids=ids, use_cache=cached, cache=cache)
            token = output.logits[:, -1].argmax(-1, keepdim=True)
            cache = output.cache
            ids = token if cached else torch.cat((ids, token), dim=1)
            del output
        yield token, cache
