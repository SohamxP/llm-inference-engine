import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "distilgpt2"
NEW_TOKENS = 32


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def generate(model, tokens, device, new_tokens):
    synchronize(device)
    start = time.perf_counter()
    first_token_time = None

    for _ in range(new_tokens):
        logits = model(input_ids=tokens, use_cache=False).logits
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens = torch.cat((tokens, next_token), dim=1)
        if first_token_time is None:
            synchronize(device)
            first_token_time = time.perf_counter() - start

    synchronize(device)
    return tokens, first_token_time, time.perf_counter() - start


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device).eval()
    tokens = tokenizer("The future of artificial intelligence is", return_tensors="pt").input_ids.to(device)

    generate(model, tokens, device, 4)
    output, first, elapsed = generate(model, tokens, device, NEW_TOKENS)
    assert output.shape[1] == tokens.shape[1] + NEW_TOKENS
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    print("Model:", MODEL_ID)
    print("Device:", device)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print(f"Parameter storage: {weight_bytes / 1024**2:.2f} MiB")
    print("Prompt tokens:", tokens.shape[1])
    print("Generated tokens:", NEW_TOKENS)
    print(f"Time to first token: {first * 1000:.2f} ms")
    print(f"Total generation time: {elapsed:.3f} s")
    print(f"Throughput: {NEW_TOKENS / elapsed:.2f} tokens/s")
    print("Generated:", tokenizer.decode(output[0].cpu(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
