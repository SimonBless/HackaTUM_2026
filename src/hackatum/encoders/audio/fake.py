"""Tiny deterministic numpy-only encoder for tests and GPU-free pipeline smoke runs. Not a real model."""

import numpy as np

N_BANDS = 16


class FakeEncoder:
    name = "fake"
    sample_rate = 8000
    num_layers = 2

    def __init__(self, dim: int = 8):
        rng = np.random.default_rng(0)
        self.proj = [rng.standard_normal((N_BANDS, dim)).astype(np.float32) for _ in range(self.num_layers + 1)]
        self.info = {"encoder": self.name, "checkpoint": None, "sha256": None, "provenance": "fake",
                     "pooling": "log band energies -> fixed random projections", "sample_rate": self.sample_rate}

    def embed(self, waveforms: list[np.ndarray]) -> dict[int, np.ndarray]:
        feats = []
        for w in waveforms:
            spec = np.abs(np.fft.rfft(np.asarray(w, np.float32), n=2 * N_BANDS * 8)) ** 2
            feats.append(np.log1p(spec[: N_BANDS * 8].reshape(N_BANDS, 8).sum(1)))
        f = np.stack(feats).astype(np.float32)
        return {k: np.tanh(f @ p) for k, p in enumerate(self.proj)}


def load(device: str = "cpu") -> FakeEncoder:
    return FakeEncoder()
