"""Check cached SmolLM2 logits against independent, unpadded HF full forwards."""
import argparse
import json
import platform
from pathlib import Path

import torch
import transformers

from engine.smollm import MODEL_ID, REVISION, load_smollm


@torch.inference_mode()
def verify(device):
    decoder, tokenizer = load_smollm(device)
    prompts = ["The sky is", "The future of artificial intelligence depends on"]
    batch = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    ids, mask = batch.input_ids, batch.attention_mask
    histories = [ids[i, mask[i].bool()][None] for i in range(len(prompts))]
    cache = None
    samples = []
    for step in range(8):
        output = decoder(ids, attention_mask=mask, cache=cache, logits_to_keep=1)
        cache = output.cache
        for layer in cache.layers:
            assert layer.keys.shape == layer.values.shape == (2, 3, mask.size(1), 64)
        scores = output.logits[:, -1]
        reference = torch.cat([decoder.weights(h, use_cache=False, logits_to_keep=1).logits[:, -1]
                               for h in histories])
        torch.testing.assert_close(scores, reference, atol=.003, rtol=.0003)
        ids = scores.argmax(-1, keepdim=True)
        if not torch.equal(ids, reference.argmax(-1, keepdim=True)):
            raise RuntimeError("Greedy token mismatch")
        samples.append(dict(step=step, cache_positions=mask.size(1), token_ids=ids.flatten().tolist(),
                            max_abs_logit_error=(scores - reference).abs().max().item()))
        histories = [torch.cat((h, token[None]), dim=1) for h, token in zip(histories, ids)]
        mask = torch.cat((mask, torch.ones_like(ids)), dim=1)
    return dict(model=MODEL_ID, revision=REVISION, device=device, dtype=str(decoder.weights.dtype),
                python=platform.python_version(), platform=platform.platform(), torch=str(torch.__version__),
                transformers=transformers.__version__, prompts=prompts, atol=.003, rtol=.0003, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, choices=["cpu", "mps", "cuda"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    report = verify(args.device)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
