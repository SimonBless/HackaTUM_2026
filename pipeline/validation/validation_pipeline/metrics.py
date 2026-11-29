"""Top-k accuracy by nearest class text, and the random-map control (PRD section 6). NumPy only.

With one text per class this is upstream's ``zero_shot_accuracy`` (Schnaus et al.).
"""

from __future__ import annotations

import numpy as np


def ranks(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rank (1 = best) of the true class in each row; tied classes share the average rank."""
    true = scores[np.arange(len(y)), y][:, None]
    return (scores > true).sum(axis=1) + 0.5 * ((scores == true).sum(axis=1) - 1) + 1.0


def accuracy(scores: np.ndarray, y: np.ndarray) -> dict:
    """``scores [n, C]``, ``y [n]`` in ``0..C-1`` -> top-1 and top-5 accuracy."""
    r = ranks(scores, y)
    return {"top1": float((r <= 1).mean()), "top5": float((r <= 5).mean())}


def per_class_recall(scores: np.ndarray, y: np.ndarray, names: list[str]) -> dict:
    hit = ranks(scores, y) <= 1
    return {name: {"n": int((y == c).sum()), "top1": float(hit[y == c].mean()) if (y == c).any() else None}
            for c, name in enumerate(names)}


def random_score_maps(d_a: int, text: np.ndarray, n: int, rng: np.random.Generator):
    """Yield ``n`` matrices ``S [d_a, C]`` distributed as ``W @ text.T`` for a Haar-random ``W [d_a, d_b]`` with
    orthonormal rows, i.e. the stored weight replaced by a random map of the same kind.

    A full ``W`` is not needed. With ``text.T = Q R`` (``Q [d_b, C]`` orthonormal columns), ``W @ Q`` is the top
    ``d_a`` rows of a Haar-random ``[d_b, C]`` matrix with orthonormal columns (rotation invariance), which costs a
    QR of ``d_b x C`` instead of ``d_b x d_a``.
    """
    d_b = text.shape[1]
    if d_a > d_b:
        raise ValueError(f"a map with orthonormal rows needs d_a <= d_b, got {d_a} > {d_b}")
    _, r = np.linalg.qr(text.T.astype(np.float64))  # [k, C], k = min(d_b, C)
    for _ in range(n):
        q, rr = np.linalg.qr(rng.standard_normal((d_b, r.shape[0])))
        q = q * np.sign(np.diag(rr))
        yield (q[:d_a] @ r).astype(np.float32)


def p_value(observed: float, null: np.ndarray) -> float:
    """Empirical one-sided p: ``(1 + #{null >= observed}) / (1 + n)``."""
    null = np.asarray(null)
    return float((1 + (null >= observed - 1e-12).sum()) / (1 + len(null)))
