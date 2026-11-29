"""Pick k words of a vocabulary that cover a set of audio embeddings Y (both in the CLAP space).

All functions take torch tensors that are already centred and L2-normalised (see `prepare`) and return the indices
of the chosen words in the candidate matrix, best first where an order exists.

    random_words     k random candidates (null)
    knn_vote         words that are most often among a clip's m nearest words (raw or CSLS-corrected similarity)
    kmeans_match     k-means of Y, then one distinct word per centroid (Hungarian assignment)
    facility         greedy facility location: maximise sum_i max_{w in S} sim(y_i, w)
    splice           sparse non-negative decomposition of every clip into words; words ranked by total weight
    ot_mass          semi-relaxed entropic optimal transport from clips to words; words ranked by received mass
    source_clusters  k-means in the SOURCE space (dog2vec), each cluster carried into the text space by the mean of
                     its clips' Y, then named by its nearest words (`name_clusters`)
"""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def prepare(Y: np.ndarray, mean: np.ndarray, device: str) -> torch.Tensor:
    """Centre with `mean`, L2-normalise, move to `device`. Centring removes what all clips (or all words) share,
    so similarities measure differences between barks instead of 'this is a dog bark'."""
    Z = torch.as_tensor(Y - mean, dtype=torch.float32, device=device)
    return torch.nn.functional.normalize(Z, dim=1)


def csls(S: torch.Tensor, k: int = 10) -> torch.Tensor:
    """Cross-domain similarity local scaling: 2 S - (mean sim of the clip's k nearest words) - (mean sim of the
    word's k nearest clips). Penalises hub words that are close to everything."""
    r_y = S.topk(k, dim=1).values.mean(1, keepdim=True)
    r_t = S.topk(k, dim=0).values.mean(0, keepdim=True)
    return 2 * S - r_y - r_t


def votes(S: torch.Tensor, m: int) -> torch.Tensor:
    """How many clips have each word among their m nearest words."""
    idx = S.topk(m, dim=1).indices.reshape(-1)
    return torch.bincount(idx, minlength=S.shape[1])


def shortlist(S: torch.Tensor, m: int = 50, size: int = 3000) -> torch.Tensor:
    """The `size` words that are most often among a clip's m nearest words (CSLS). Later algorithms run on these."""
    return votes(csls(S), m).topk(min(size, S.shape[1])).indices


def random_words(n_words: int, k: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n_words)[:k]


def knn_vote(S: torch.Tensor, k: int, m: int = 5, use_csls: bool = False) -> np.ndarray:
    return votes(csls(S) if use_csls else S, m).topk(k).indices.cpu().numpy()


def kmeans(Y: torch.Tensor, k: int, seed: int, iters: int = 40, restarts: int = 3) -> torch.Tensor:
    """Spherical k-means; returns the normalised centroids [k, d] of the best restart."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_c = -float("inf"), None
    for _ in range(restarts):
        C = Y[torch.randperm(len(Y), generator=g)[:k].to(Y.device)].clone()
        for _ in range(iters):
            a = (Y @ C.T).argmax(1)
            C = torch.zeros_like(C).index_add_(0, a, Y)
            empty = C.norm(dim=1) == 0
            if empty.any():
                C[empty] = Y[torch.randperm(len(Y), generator=g)[:int(empty.sum())].to(Y.device)]
            C = torch.nn.functional.normalize(C, dim=1)
        obj = float((Y @ C.T).max(1).values.sum())
        if obj > best:
            best, best_c = obj, C
    return best_c


def kmeans_match(Y: torch.Tensor, T: torch.Tensor, k: int, seed: int) -> np.ndarray:
    C = kmeans(Y, k, seed)
    sizes = torch.bincount((Y @ C.T).argmax(1), minlength=k).cpu().numpy()
    rows, cols = linear_sum_assignment(-(C @ T.T).cpu().numpy())
    return cols[np.argsort(-sizes[rows])]              # words of the biggest clusters first


def facility(S: torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Greedy facility location on similarities clamped at 0 (a clip no word is positively similar to counts 0).
    Returns the chosen words in order and the objective (mean covered similarity) after each pick."""
    S = S.clamp(min=0)
    cur = torch.zeros(S.shape[0], device=S.device)
    chosen, curve = [], []
    for _ in range(k):
        gain = (S - cur[:, None]).clamp(min=0).sum(0)
        if chosen:
            gain[torch.as_tensor(chosen, device=S.device)] = -1
        j = int(gain.argmax())
        chosen.append(j)
        cur = torch.maximum(cur, S[:, j])
        curve.append(float(cur.mean()))
    return np.array(chosen), np.array(curve)


def splice(Y: torch.Tensor, D: torch.Tensor, lam: float = 0.15, iters: int = 300) -> torch.Tensor:
    """Non-negative lasso per clip, min_w 0.5 |y - w D|^2 + lam sum(w), w >= 0 (FISTA). D: [m, d] word vectors.
    Returns W [n, m]. SpLiCE (Bhalla et al. 2024) does this for CLIP images."""
    G, B = D @ D.T, Y @ D.T
    L = float(torch.linalg.eigvalsh(G.double())[-1])
    W = torch.zeros_like(B)
    Z, t = W.clone(), 1.0
    for _ in range(iters):
        Wn = (Z - (Z @ G - B + lam) / L).clamp(min=0)
        tn = (1 + (1 + 4 * t * t) ** 0.5) / 2
        Z = Wn + (t - 1) / tn * (Wn - W)
        W, t = Wn, tn
    return W


def ot_mass(S: torch.Tensor, eps: float = 0.05, rho: float = 1.0, iters: int = 200) -> torch.Tensor:
    """Semi-relaxed entropic OT: every clip sends mass 1/n; how much each word receives is free but pulled
    towards uniform with strength rho (rho -> 0: soft nearest word; large rho: every word must be used)."""
    n, m = S.shape
    K = torch.exp((S.double() - S.max()) / eps)
    a, b = torch.full((n,), 1 / n, dtype=torch.float64, device=S.device), torch.full((m,), 1 / m, dtype=torch.float64,
                                                                                      device=S.device)
    v = torch.ones(m, dtype=torch.float64, device=S.device)
    for _ in range(iters):
        u = a / (K @ v).clamp(min=1e-300)
        v = (b / (K.T @ u).clamp(min=1e-300)) ** (rho / (rho + eps))
    return (v * (K.T @ u)).float()


def kmeans_euclid(X: torch.Tensor, k: int, seed: int, iters: int = 50, restarts: int = 3):
    """Plain k-means (squared Euclidean). Returns centroids [k, d] and the assignment [n] of the best restart."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    best = (float("inf"), None, None)
    x2 = (X ** 2).sum(1)
    for _ in range(restarts):
        C = X[torch.randperm(len(X), generator=g)[:k].to(X.device)].clone()
        for _ in range(iters):
            a = ((C ** 2).sum(1)[None] - 2 * X @ C.T).argmin(1)
            n = torch.bincount(a, minlength=k).clamp(min=1)[:, None]
            C_new = torch.zeros_like(C).index_add_(0, a, X) / n
            empty = torch.bincount(a, minlength=k) == 0
            if empty.any():
                C_new[empty] = X[torch.randperm(len(X), generator=g)[:int(empty.sum())].to(X.device)]
            C = C_new
        d = ((C ** 2).sum(1)[None] - 2 * X @ C.T)
        obj = float((d.min(1).values + x2).sum())
        if obj < best[0]:
            best = (obj, C, d.argmin(1))
    return best[1], best[2]


def assign_euclid(X: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    return ((C ** 2).sum(1)[None] - 2 * X @ C.T).argmin(1)


def name_clusters(Y: torch.Tensor, assign: torch.Tensor, T: torch.Tensor, m: int = 5):
    """Carry source-space clusters into the text space and name them. Y: the clips' projected, centred, normalised
    embeddings; assign: their cluster. The cluster's point is the normalised mean of its clips' Y (for a linear
    map this is the projected centroid). Returns (sim [k, V] of each cluster to every word, nearest m words [k, m])."""
    k = int(assign.max()) + 1
    C = torch.nn.functional.normalize(torch.zeros(k, Y.shape[1], device=Y.device).index_add_(0, assign, Y), dim=1)
    S = C @ T.T
    return S, S.topk(m, dim=1).indices
