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


def test_mixed_batch(model):
    from engine.decode import batch

    prompts = [[1, 4], [2, 6, 7, 3]]
    limits = [3, 5]
    rows = list(batch(model, prompts, limits, 0))
    for i, prompt in enumerate(prompts):
        expected = []
        for token, _ in steps(model, torch.tensor([prompt]), limits[i], cached=False):
            expected.append(token.item())
            if token.item() == 0:
                break
        assert [t for row, t, _ in rows if row == i] == expected
    eos = rows[0][1]
    assert list(batch(model, prompts, limits, eos, cancelled=lambda i: i == 1)) == [(0, eos, "eos")]
    sampled = list(batch(model, prompts, limits, 0, [0., .7]))
    assert [r for r in sampled if r[0] == 0] == [r for r in rows if r[0] == 0]


def test_cache_survives_row_changes(model):
    from engine.continuous import ContinuousBatch

    group = ContinuousBatch(model)
    histories = []
    for keep, arrivals in [
        ([], [[2] * 14, [1]]),
        ([0, 1], [[3, 4]]),
        ([1, 2], [[5] * 10]),
        ([2, 0], [[4]]),
        ([1, 2], []),
    ]:
        histories = [histories[i] for i in keep] + arrivals
        actual = group.advance(keep, arrivals, [0.] * len(histories))
        assert group.cache.layers[0].keys.shape[2] == max(map(len, histories))
        for history, token in zip(histories, actual, strict=True):
            expected, _ = next(steps(model, torch.tensor([history]), 1, cached=False))
            assert token == expected.item()
            history.append(token)
