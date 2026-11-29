"""Small helpers shared by the audio encoder loaders."""

from collections import defaultdict

import numpy as np


def as_mono_f32(w) -> np.ndarray:
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 1:
        raise ValueError(f"expected a mono 1-D waveform, got shape {w.shape}")
    return w


def group_by_length(waveforms: list[np.ndarray], max_batch: int) -> list[list[int]]:
    """Indices grouped by exact length (and chunked to max_batch), so every forward pass sees equal-length,
    unpadded inputs. That makes results independent of batch composition for models whose padding handling is
    unreliable (BEATs' 2-D padding mask, wav2vec2 group-norm front end)."""
    groups = defaultdict(list)
    for i, w in enumerate(waveforms):
        groups[len(w)].append(i)
    out = []
    for idx in groups.values():
        out += [idx[j : j + max_batch] for j in range(0, len(idx), max_batch)]
    return out


def kaldi_num_frames(n_samples: int, sample_rate: int, frame_ms: float = 25.0, shift_ms: float = 10.0) -> int:
    """Number of frames torchaudio.compliance.kaldi.fbank returns (snip_edges=True)."""
    win = int(sample_rate * frame_ms / 1000)
    hop = int(sample_rate * shift_ms / 1000)
    return 0 if n_samples < win else 1 + (n_samples - win) // hop


def pad_to(w: np.ndarray, n: int) -> np.ndarray:
    return w if len(w) >= n else np.pad(w, (0, n - len(w)))
