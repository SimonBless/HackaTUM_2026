"""Synthetic data for the alignment tests (a module with a unique name: both test folders have a conftest.py)."""

import numpy as np


def clustered(n, d, seed, centers=8, spread=0.4):
    """Points around a few random centres: the coarse structure GeoWarP relies on."""
    rng = np.random.default_rng(seed)
    c = 3 * rng.standard_normal((centers, d))
    return (c[rng.integers(0, centers, n)] + spread * rng.standard_normal((n, d))).astype(np.float32)


def random_rotation(d_in, d_out, seed):
    """[d_in, d_out] with orthonormal rows (d_in <= d_out)."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d_out, d_in)))
    return q.T.astype(np.float32)


FAST = {"num_clusters": 8, "num_restarts": 3, "batch_size": 400, "num_iterations": 5}
