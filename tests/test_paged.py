import pytest
import torch

from engine.paged import PagedKVPool


def chunk(start, count):
    return torch.arange(start, start + 4 * count, dtype=torch.float32).reshape(1, 2, 2, count, 1)


def test_shared_tail_and_cancel():
    pool = PagedKVPool(5, 4, 1, 2, 1, dtype=torch.float32, device="cpu")
    pool.create("parent")
    prefix = chunk(0, 5)
    pool.append("parent", prefix)
    pool.create("child", share_from="parent")
    assert pool.stats() == dict(reserved_bytes=320, used_blocks=2, free_blocks=3,
                                references=4, unused_tail_slots=3)
    suffix = chunk(50, 6)
    pool.append("child", suffix)
    torch.testing.assert_close(pool.read("child"), torch.cat([prefix, suffix], dim=-2))
    torch.testing.assert_close(pool.read("parent"), prefix)
    pool.release("child")
    pool.append("parent", suffix)
    torch.testing.assert_close(pool.read("parent"), torch.cat([prefix, suffix], dim=-2))
    pool.release("parent")
    assert pool.stats()["free_blocks"] == 5


def test_pressure_is_atomic_and_retryable():
    pool = PagedKVPool(2, 3, 1, 2, 1, dtype=torch.float32, device="cpu")
    pool.create(0)
    prefix = chunk(1, 2)
    pool.append(0, prefix)
    pool.create(1, share_from=0)
    before = pool.stats()
    with pytest.raises(BufferError):
        pool.append(1, chunk(20, 2))
    with pytest.raises(ValueError):
        pool.append(1, prefix.double())
    assert pool.stats() == before
    for key in (0, 1):
        torch.testing.assert_close(pool.read(key), prefix)
    pool.release(0)
    pool.append(1, chunk(20, 2))
    assert pool.stats()["used_blocks"] == 2
    pool.release(1)
    pool.create(1)
    assert pool.read(1).shape[-2] == 0


def test_full_page_sharing_survives_parent_release():
    pool = PagedKVPool(3, 2, 1, 2, 1, dtype=torch.float32, device="cpu")
    pool.create("a")
    prefix = chunk(1, 4)
    pool.append("a", prefix)
    for key in ("b", "c"):
        pool.create(key, share_from="a")
    pool.release("a")
    pool.append("b", chunk(90, 2))
    assert pool.stats()["unused_tail_slots"] == 0
    snapshot = pool.read("c")
    snapshot.zero_()
    torch.testing.assert_close(pool.read("c"), prefix)
    with pytest.raises(BufferError):
        pool.append("c", chunk(40, 1))
    pool.release("b")
    pool.append("c", chunk(40, 1))
    torch.testing.assert_close(pool.read("c"), torch.cat([prefix, chunk(40, 1)], dim=-2))
    pool.release("c")
    assert pool.stats()["references"] == 0
