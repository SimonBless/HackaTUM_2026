"""mini-vec2vec: aligning two embedding spaces WITHOUT pairs using only linear algebra.

Our own implementation of Dar, "mini-vec2vec: Scaling Universal Geometry Alignment with Linear Transformations"
(arXiv 2510.02348), written from the paper's description; no code is copied. No network, no loss, no gradient:

  1. anchors      k-means in each space (C clusters), match the two sets of centroids by the similarity pattern
                  among them (a quadratic assignment problem, 2-opt), describe every point by its similarities to
                  the matched centroids ("relative representation"); repeated `runs` times and concatenated
  2. first map    each point of A gets as pseudo-target the mean of its k nearest B points in that relative
                  space; an orthogonal map is fitted to these pseudo-pairs (Procrustes)
  3. refine 1     repeat: map a sample of A, average each point's k nearest B points in B's own space, refit
                  Procrustes, move half-way to the new map
  4. refine 2     k-means on A (500 clusters), map the centroids, k-means on B started from them, Procrustes on
                  the centroid pairs, move half-way

The paper assumes both spaces have the same dimension. Here they differ (audio model 768-1536, CLAP 512), handled
by one of:  `pad`  lift the smaller space by appending zero coordinates, so the orthogonal map is square in the
                   larger dimension (this is the same as a semi-orthogonal rectangular map)
            `pca`  reduce the larger space to the smaller dimension by PCA of its own points
Inputs are centred with each side's own mean and L2-normalised.
"""

import numpy as np
import torch
from scipy.optimize import quadratic_assignment

F = torch.nn.functional


def kmeans(X: torch.Tensor, k: int, gen: torch.Generator, iters: int = 25, init: torch.Tensor | None = None) -> torch.Tensor:
    """Lloyd's k-means (squared Euclidean) in chunks; returns the centroids [k, d]."""
    C = (X[torch.randperm(len(X), generator=gen)[:k].to(X.device)] if init is None else init).clone()
    for _ in range(iters):
        a = torch.cat([((C ** 2).sum(1)[None] - 2 * x @ C.T).argmin(1) for x in X.split(65536)])
        n = torch.bincount(a, minlength=k)
        new = torch.zeros_like(C).index_add_(0, a, X) / n.clamp(min=1)[:, None]
        new[n == 0] = C[n == 0]
        C = new
    return C


def procrustes(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """The orthogonal W minimising |A W - B|_F (rows are points)."""
    U, _, Vt = torch.linalg.svd((A.T @ B).double(), full_matrices=False)
    return (U @ Vt).float()


def knn_mean(Q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, k: int) -> torch.Tensor:
    """For each row of Q: the mean of `values` over its k nearest rows of `keys` (cosine)."""
    Q, keys = F.normalize(Q, dim=1), F.normalize(keys, dim=1)
    return torch.cat([values[(q @ keys.T).topk(k, dim=1).indices].mean(1) for q in Q.split(2048)])


def relative(A, B, clusters: int, runs: int, restarts: int, gen, seed: int):
    """Relative representations of A and B w.r.t. matched centroids, concatenated over `runs` clusterings."""
    ra, rb, scores = [], [], []
    for r in range(runs):
        ca, cb = F.normalize(kmeans(A, clusters, gen), dim=1), F.normalize(kmeans(B, clusters, gen), dim=1)
        sa, sb = (ca @ ca.T).cpu().numpy().astype(np.float64), (cb @ cb.T).cpu().numpy().astype(np.float64)
        best = None
        for t in range(restarts):   # 2-opt from several random starts; keep the best match of the two similarity patterns
            res = quadratic_assignment(sa, sb, method="2opt", options={"maximize": True, "rng": seed * 100003 + r * 131 + t})
            if best is None or res.fun > best.fun:
                best = res
        perm = torch.as_tensor(best.col_ind, device=A.device)
        ra.append(A @ ca.T)
        rb.append(B @ cb[perm].T)
        scores.append(float(best.fun))
    return torch.cat(ra, 1), torch.cat(rb, 1), scores


def fit(A: torch.Tensor, B: torch.Tensor, seed: int = 0, clusters: int = 20, runs: int = 30, restarts: int = 30,
        k: int = 50, refine1_iters: int = 75, sample: int = 10000, k_refine: int = 50, refine2_clusters: int = 500,
        alpha: float = 0.5, evaluate=None, log=print):
    """A [n_a, d] and B [n_b, d]: centred, L2-normalised, UNPAIRED, same width d (see `lift`). Returns W [d, d] with
    translation = A @ W, and a dict of the evaluation after each stage (if `evaluate(W)` is given)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    stages = {}

    def stage(name, W):
        if evaluate is not None:
            stages[name] = evaluate(W)
            log(f"  {name:10s} " + " ".join(f"{k_}={v:.3f}" for k_, v in stages[name].items()))

    Ra, Rb, scores = relative(A, B, clusters, runs, restarts, gen, seed)
    W = procrustes(A, knn_mean(Ra, Rb, B, k))
    stage("first map", W)
    for i in range(refine1_iters):
        idx = torch.randperm(len(A), generator=gen)[:sample].to(A.device)
        W_new = procrustes(A[idx], knn_mean(A[idx] @ W, B, B, k_refine))
        W = (1 - alpha) * W + alpha * W_new
        if (i + 1) % 25 == 0:
            stage(f"refine1 {i + 1}", W)
    stage("refine 1", W)
    kc = min(refine2_clusters, len(A) // 4, len(B) // 4)
    ca = kmeans(A, kc, gen)
    cb = kmeans(B, kc, gen, init=ca @ W)
    W = (1 - alpha) * W + alpha * procrustes(ca, cb)
    stage("refine 2", W)
    return W, {"stages": stages, "qap_scores": scores}


def lift(A: np.ndarray, B: np.ndarray, how: str = "pad"):
    """Bring two centred, normalised point sets to one width. Returns (A', B', cut) where the translation of a row
    a' is (a' @ W)[:cut] in B's original coordinates. pad: zeros appended to the narrower side; pca: the wider
    side reduced by PCA of its own points (then re-normalised)."""
    da, db = A.shape[1], B.shape[1]
    if da == db:
        return A, B, db, None
    if how == "pad":
        d = max(da, db)
        pad = lambda Z: np.pad(Z, ((0, 0), (0, d - Z.shape[1]))).astype(np.float32)
        return pad(A), pad(B), db, None
    if how == "pca":
        if da < db:
            raise ValueError("pca lifting expects the source to be the wider space")
        _, _, Vt = np.linalg.svd((A - A.mean(0)).astype(np.float64), full_matrices=False) if len(A) <= 20000 else \
            np.linalg.svd(((A - A.mean(0)).T @ (A - A.mean(0))).astype(np.float64))
        P = Vt[:db].T.astype(np.float32)                   # [da, db]: top principal directions of A
        Ap = A @ P
        return (Ap / np.linalg.norm(Ap, axis=1, keepdims=True)).astype(np.float32), B, db, P
    raise ValueError(how)
