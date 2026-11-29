"""A Euclidean variant of Neural Gromov-Monge Alignment (NGMA) for encoder-only embeddings, without pairs.

Paper: Syrota, Lopez I Serrano, Franck, Hauberg, "Identifiable alignment of unpaired representations"
(arXiv 2611.11460). Written from the paper's description; no code is copied.

What the paper does: (1) estimate a coupling between two unpaired samples by an optimal-transport problem that
mixes local distance distributions (LDD) and Gromov-Wasserstein (GW), annealed from pure LDD to pure GW;
(2) fit a map to the coupling, starting from the rigid (Procrustes) solution, with a term that makes the map an
isometry of the two spaces' metrics; (3) refine on mutual nearest neighbours.

What is DIFFERENT here, and why it matters:
  * The paper's distances come from the pullback metric of the models' DECODERS (an ensemble of eight). Our audio
    models and CLAP are encoders: there is no decoder, so no pullback metric. We use plain Euclidean distance
    between centred, L2-normalised embeddings. The paper reports that with Euclidean distances the method fails on
    most of its own draws, so this variant is the weak form of the method.
  * The paper needs both spaces to have the same dimension. Ours differ, so the wider space is reduced by PCA to
    the narrower width (or the narrower one is zero-padded; see mini_vec2vec.lift).
  * Implemented so far: stage (1), the rigid map of stage (2), and stage (3) with rigid maps. The residual network
    with the isometry term is only worth adding if the rigid stages find the alignment at all.
"""

import numpy as np
import ot
import torch

F = torch.nn.functional


def pairwise(X: torch.Tensor) -> torch.Tensor:
    """Euclidean distances within X, divided by their median (so the two spaces are on one scale)."""
    D = torch.cdist(X, X)
    return D / D[D > 0].median()


def ldd_cost(Da: torch.Tensor, Db: torch.Tensor, quantiles: int = 64) -> torch.Tensor:
    """Cost between point i of A and point j of B: squared 2-Wasserstein distance between their local distance
    distributions (the sorted distances from the point to all others, compared at `quantiles` levels)."""
    def q(D):
        s = D.sort(dim=1).values[:, 1:]                        # drop the zero distance to itself
        idx = torch.linspace(0, s.shape[1] - 1, quantiles, device=D.device).round().long()
        return s[:, idx]
    return torch.cdist(q(Da), q(Db)) ** 2 / quantiles


def coupling(A: torch.Tensor, B: torch.Tensor, betas=(1.0, 0.8, 0.5, 0.0), eps=(0.05, 0.02, 0.01, 0.005),
             max_iter: int = 200, log=print) -> torch.Tensor:
    """The annealed coupling of the paper's Eq. 4: (1 - beta) * GW + beta * LDD, beta from 1 to 0, each stage
    started from the previous coupling, entropy lowered along the way. Returns eta [n_a, n_b] (sums to 1)."""
    Da, Db = pairwise(A).double(), pairwise(B).double()
    M = ldd_cost(Da, Db)
    M = M / M.mean()
    p = torch.full((len(A),), 1 / len(A), dtype=torch.float64, device=A.device)
    q = torch.full((len(B),), 1 / len(B), dtype=torch.float64, device=A.device)
    G = None
    for beta, e in zip(betas, eps):
        if beta >= 1.0:
            G = ot.sinkhorn(p, q, M, e, numItermax=2000)
        else:
            G = ot.gromov.entropic_fused_gromov_wasserstein(M, Da, Db, p, q, loss_fun="square_loss", epsilon=e,
                                                            alpha=1 - beta, G0=G, max_iter=max_iter, solver="PGD")
        hard = float((G.max(1).values * len(A)).mean())      # 1.0 = every row puts all its mass on one column
        log(f"  coupling beta={beta:g} eps={e:g}: mean row concentration {hard:.3f}")
    return G.float()


def procrustes(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    U, _, Vt = torch.linalg.svd((A.T @ B).double(), full_matrices=False)
    return (U @ Vt).float()


def mutual_nn(P: torch.Tensor, B: torch.Tensor):
    """Indices (i, j) with j the nearest row of B to P_i and i the nearest row of P to B_j (cosine)."""
    P, Bn = F.normalize(P, dim=1), F.normalize(B, dim=1)
    nn_ab = torch.cat([(x @ Bn.T).argmax(1) for x in P.split(4096)])
    nn_ba = torch.cat([(x @ P.T).argmax(1) for x in Bn.split(4096)])
    i = torch.arange(len(P), device=P.device)
    ok = nn_ba[nn_ab] == i
    return i[ok], nn_ab[ok]


def fit(A: torch.Tensor, B: torch.Tensor, n_coupling: int = 3000, rounds: int = 10, seed: int = 0, evaluate=None, log=print):
    """A, B: centred, L2-normalised, UNPAIRED, same width. Coupling on `n_coupling` random points per side, rigid
    map from the coupling, then refits on mutual nearest neighbours of the full sets. The round with the most
    mutual nearest neighbours is kept (a criterion that needs no pairs). Returns W and a list of stage records."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    ia = torch.randperm(len(A), generator=g)[:n_coupling].to(A.device)
    ib = torch.randperm(len(B), generator=g)[:n_coupling].to(A.device)
    eta = coupling(A[ia], B[ib], log=log)
    W = procrustes(A[ia], B[ib][eta.argmax(1)])
    stages = []

    def record(name, W, n_mnn=None):
        row = {"stage": name, "mutual_nn": n_mnn, **(evaluate(W) if evaluate is not None else {})}
        stages.append(row)
        log("  " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    i, j = mutual_nn(A @ W, B)
    record("coupling", W, int(len(i)))
    best = (len(i), W)
    for r in range(rounds):
        if len(i) < 10:
            break
        W = procrustes(A[i], B[j])
        i, j = mutual_nn(A @ W, B)
        record(f"mnn round {r + 1}", W, int(len(i)))
        if len(i) > best[0]:
            best = (len(i), W)
    record("kept (most mutual nn)", best[1], int(best[0]))
    return best[1], stages
