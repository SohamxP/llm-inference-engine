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


def test_prefix_reuse(model):
    from engine.continuous import ContinuousBatch
    from engine.prefix import PrefixCache

    prefixes = PrefixCache(block=2)
    for prompts in (
        [[1, 2, 3, 4, 5], [7, 8, 9]],
        [[1, 2, 3, 4, 6], [7, 8, 3], [2]],
        [[1, 2, 3, 4, 7, 8], [2, 3, 4]],
        [[1, 2, 3, 4, 5]],
    ):
        cached = ContinuousBatch(model, prefixes)
        plain = ContinuousBatch(model)
        for i in range(3):
            args = (list(range(len(prompts))) if i else [], [] if i else prompts, [0.] * len(prompts))
            assert cached.advance(*args) == plain.advance(*args)
            for a, b in zip(cached.cache.layers, plain.cache.layers):
                for row, length in enumerate(cached.lengths):
                    torch.testing.assert_close(a.keys[row, :, -length:], b.keys[row, :, -length:])
                    torch.testing.assert_close(a.values[row, :, -length:], b.values[row, :, -length:])
    assert prefixes.reused == 6 + 3 + 4


def test_prefix_eviction(model):
    from engine.continuous import ContinuousBatch
    from engine.prefix import PrefixCache

    size = 2 * 2 * 2 * 16 * 4  # positions, layers, K/V, embedding width, float32
    prefixes = PrefixCache(budget=2*size, block=2)
    for token in [1, 2, 1, 3]:
        ContinuousBatch(model, prefixes).advance([], [[token]*3], [0.])
    assert list(prefixes.entries) == [(1, 1), (3, 3)]
    assert prefixes.evictions == 1
    assert prefixes.bytes == 2*size
    ContinuousBatch(model, prefixes).advance([], [[4]*7], [0.])
    assert list(prefixes.entries) == [(1, 1), (3, 3)]


def test_partial_prefix_with_active_decode(model):
    from engine.continuous import ContinuousBatch
    from engine.prefix import PrefixCache

    prefixes = PrefixCache(block=2)
    cached = ContinuousBatch(model, prefixes)
    plain = ContinuousBatch(model)
    for args in [
        ([], [[1, 2, 3, 4, 5, 6, 7]], [0.]),
        ([0], [[1, 2, 3, 4, 8, 9, 7]], [0., 0.]),
        ([1], [], [0.]),
    ]:
        assert cached.advance(*args) == plain.advance(*args)
    assert prefixes.reused == 4


def test_contiguous_cache_selection_and_refill(model):
    from engine.continuous import ContinuousBatch

    group = ContinuousBatch(model)
    prompts = [[2] * 10, [1, 2], [3, 4, 5], [6]]
    first = group.advance([], prompts, [0.] * 4)
    layers = list(group.cache.layers)
    second = group.advance([1, 2], [[7] * 8], [0.] * 3)
    histories = [prompts[i] + [first[i]] for i in (1, 2)] + [[7] * 8]
    for row, history in enumerate(histories):
        token, cache = next(steps(model, torch.tensor([history]), 1))
        assert second[row] == token.item()
        for original, actual, expected in zip(layers, group.cache.layers, cache.layers, strict=True):
            assert original is actual
            torch.testing.assert_close(actual.keys[row, :, -len(history):], expected.keys[0])
            torch.testing.assert_close(actual.values[row, :, -len(history):], expected.values[0])


def test_sampling_follows_request_across_batch_changes(model):
    from engine.continuous import ContinuousBatch

    def sample(seed, mixed):
        rng = torch.Generator().manual_seed(seed)
        group = ContinuousBatch(model)
        prompt = [2, 4, 6]
        if not mixed:
            return [group.advance([0] if i else [], [] if i else [prompt], [.8], [rng])[0]
                    for i in range(8)]
        tokens = [group.advance([], [[1], prompt], [.5, .8], [None, rng])[1]]
        tokens.append(group.advance([1], [[7, 8]], [.8, 0], [rng, None])[0])
        for _ in range(6):
            tokens.append(group.advance([0], [], [.8], [rng])[0])
        return tokens

    before = torch.random.get_rng_state()
    first = sample(0, False)
    assert torch.equal(before, torch.random.get_rng_state())
    assert first == sample(0, True)
    assert first != sample(1, False)


@pytest.mark.parametrize("cached", [False, True])
def test_greedy_matches_hugging_face(model, cached):
    ids = torch.tensor([[1, 7, 3, 9]])
    expected = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                              max_new_tokens=5, eos_token_id=None,
                              pad_token_id=0, use_cache=False)
    actual = torch.cat([token for token, _ in steps(model, ids, 5, cached=cached)], dim=1)
    assert torch.equal(actual, expected[:, ids.size(1):])


def test_paged_batch_turnover(model):
    from engine.continuous import ContinuousBatch

    dense = ContinuousBatch(model)
    paged = ContinuousBatch(model, paged_rows=4)
    for keep, arrivals in [
        ([], [[1] * 11, [2, 3], [4] * 5]),
        ([2, 0], [[1, 3, 6]]),
        ([1, 2], []),
        ([], [[2]]),
    ]:
        temps = [0.] * (len(keep) + len(arrivals))
        assert paged.advance(keep, arrivals, temps) == dense.advance(keep, arrivals, temps)
        assert paged.cache is None
        assert paged.storage.pool.stats()["used_blocks"] == len(temps)


def test_paged_prefix_pressure_and_live_references(model):
    from engine.continuous import ContinuousBatch
    from engine.paged import PagedBatchStorage, PagedPrefixCache

    storage = PagedBatchStorage(model, 2, block_size=4)
    prefixes = PagedPrefixCache(storage, budget=10**6, block=3)
    paged = ContinuousBatch(model, prefixes, storage=storage)
    dense = ContinuousBatch(model)
    prompt = [2, 3, 4] * 4 + [5, 6]
    for keep, arrivals in [
        ([], [prompt]),
        ([], [prompt[:-2] + [7, 8], prompt[:6] + [9]]),
        ([0], [[10] * 15]),
        ([1], []),
    ]:
        temps = [0.] * (len(keep) + len(arrivals))
        assert paged.advance(keep, arrivals, temps) == dense.advance(keep, arrivals, temps)
    assert prefixes.hits == 2
    assert prefixes.evictions > 0
    storage.retain([])
    while prefixes.entries:
        prefixes.evict()
    assert storage.pool.stats()["free_blocks"] == 8
