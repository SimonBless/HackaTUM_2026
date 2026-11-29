"""CPU-only tests for the animal2vec loader helpers (no checkpoint, no a2v2, no GPU needed)."""

import numpy as np
import pytest

from hackatum.encoders.audio.animal2vec import as_mono_float32, length_buckets, masked_time_mean


def test_masked_time_mean_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 5, 4)).astype(np.float32)
    valid = np.array([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=bool)
    got = masked_time_mean(x, valid)
    for b in range(3):
        np.testing.assert_allclose(got[b], x[b, valid[b]].mean(0), rtol=1e-6)
    np.testing.assert_allclose(masked_time_mean(x), x.mean(1), rtol=1e-6)


def test_masked_time_mean_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 7, 3)).astype(np.float32)
    valid = np.array([[1] * 7, [1, 1, 1, 0, 0, 0, 0]], dtype=bool)
    got = masked_time_mean(torch.from_numpy(x), torch.from_numpy(valid)).numpy()
    np.testing.assert_allclose(got, masked_time_mean(x, valid), rtol=1e-6)


def test_length_buckets_equal_lengths_and_budget():
    lengths = [100, 50, 100, 100, 50, 7]
    batches = length_buckets(lengths, max_batch_samples=200)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for b in batches:
        assert len({lengths[i] for i in b}) == 1  # never mixes lengths -> no padding needed
        assert len(b) == 1 or sum(lengths[i] for i in b) <= 200
    assert batches == [[5], [1, 4], [0, 2], [3]]
    assert length_buckets([10_000], max_batch_samples=10) == [[0]]  # oversize clip still gets its own batch


def test_as_mono_float32_validation():
    assert as_mono_float32([0.0, 1.0]).dtype == np.float32
    with pytest.raises(ValueError):
        as_mono_float32(np.zeros((2, 10)))
    with pytest.raises(ValueError):
        as_mono_float32(np.zeros(0))
