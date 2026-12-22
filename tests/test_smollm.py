import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from engine.decode import steps
from engine.smollm import SmolLMDecoder


def test_chunked_gqa_matches_full_reference():
    torch.manual_seed(12)
    config = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=48,
                         num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                         max_position_embeddings=8)
    weights = LlamaForCausalLM(config).eval()
    decoder = SmolLMDecoder(weights)
    ids = torch.tensor([[0, 0, 3, 5, 4, 2, 6, 1], [4, 3, 1, 7, 2, 8, 5, 6]])
    mask = ids.ne(0).long()
    cache = None
    for start, end in [(0, 4), (4, 7), (7, 8)]:
        out = decoder(ids[:, start:end], attention_mask=mask[:, :end], cache=cache)
        cache = out.cache
        for row in range(2):
            valid = mask[row, start:end].bool()
            real = ids[row, :end][mask[row, :end].bool()]
            reference = weights(real[None], use_cache=False).logits[0]
            torch.testing.assert_close(out.logits[row, valid], reference[-valid.sum():])
        for layer in cache.layers:
            assert layer.keys.shape == layer.values.shape == (2, 2, end, 8)
    with pytest.raises(ValueError, match="context"):
        decoder(ids[:, :1], cache=cache)
    expected = weights.generate(ids[1:2, :4], do_sample=False, max_new_tokens=4,
                                eos_token_id=None, pad_token_id=0)
    actual = torch.cat([tok for tok, _ in steps(decoder, ids[1:2, :4], 4)], dim=1)
    assert torch.equal(actual, expected[:, 4:])
