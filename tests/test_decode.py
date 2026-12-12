import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from engine.decode import steps


@pytest.fixture
def model():
    torch.manual_seed(42)
    return GPT2LMHeadModel(GPT2Config(
        n_layer=2, n_head=2, n_embd=16, n_positions=16, vocab_size=32,
        bos_token_id=1, eos_token_id=0,
    )).eval()


def test_cache(model):
    ids = torch.tensor([[1, 2, 3]])
    reference = list(steps(model, ids, 6, cached=False))
    for i, (token, cache) in enumerate(steps(model, ids, 6)):
        assert torch.equal(token, reference[i][0])
        assert len(cache.layers) == 2
        for layer in cache.layers:
            assert layer.keys.shape == layer.values.shape == (1, 2, 3+i, 8)


def test_context(model):
    with pytest.raises(ValueError):
        next(steps(model, torch.ones(1, 16, dtype=torch.long), 1))
