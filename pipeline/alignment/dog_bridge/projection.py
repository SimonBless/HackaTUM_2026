"""Maps from a source audio space (dog2vec) to a target audio space (CLAP), fitted on paired rows.

Every fit returns a `Map` whose `apply(X)` gives predictions in target coordinates (target mean added back).
The source is standardised per dimension, the target is L2-normalised and centred, both with training statistics.

    ridge       least squares with an L2 penalty: keeps only what the source says about the target
    rrr<r>      reduced-rank regression: the ridge map restricted to its r strongest output directions
    procrustes  rotation + one scale of the PCA-reduced source: keeps the source's own geometry
    mlp         ridge plus a one-hidden-layer residual (cosine + squared loss): how much a non-linear map adds
"""

import numpy as np
import torch


class Map:
    def __init__(self, kind, mean_x, std_x, mean_y, fn, info):
        self.kind, self.mean_x, self.std_x, self.mean_y, self.fn, self.info = kind, mean_x, std_x, mean_y, fn, info

    def apply(self, X: np.ndarray) -> np.ndarray:
        return (self.fn((X - self.mean_x) / self.std_x) + self.mean_y).astype(np.float32)


def _prep(X, Y):
    mx, sx = X.mean(0), X.std(0) + 1e-6
    Yn = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    my = Yn.mean(0)
    return mx, sx, my, ((X - mx) / sx).astype(np.float64), (Yn - my).astype(np.float64)


def ridge(X, Y, lam: float = 100.0) -> Map:
    mx, sx, my, A, B = _prep(X, Y)
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B).astype(np.float32)
    return Map("ridge", mx, sx, my, lambda Z: Z @ W, {"lam": lam, "W": W})


def reduced_rank(X, Y, rank: int, lam: float = 100.0) -> Map:
    m = ridge(X, Y, lam)
    A = ((X - m.mean_x) / m.std_x).astype(np.float32)
    _, _, Vt = np.linalg.svd((A @ m.info["W"]).astype(np.float64), full_matrices=False)
    P = (Vt[:rank].T @ Vt[:rank]).astype(np.float32)
    W = m.info["W"] @ P
    return Map(f"rrr{rank}", m.mean_x, m.std_x, m.mean_y, lambda Z: Z @ W, {"lam": lam, "rank": rank, "W": W})


def procrustes(X, Y) -> Map:
    """PCA of the standardised source to the target dimension, then the best rotation and one global scale."""
    mx, sx, my, A, B = _prep(X, Y)
    d = min(A.shape[1], B.shape[1])
    _, _, Vt = np.linalg.svd(A.T @ A)
    P = Vt[:d].T                                            # [dx, d] principal directions of the source
    Ap = A @ P
    U, s, Wt = np.linalg.svd(Ap.T @ B, full_matrices=False)  # [d, d] x [d, dy]
    Q = P @ (U @ Wt) * (s.sum() / (Ap ** 2).sum())
    Q = Q.astype(np.float32)
    return Map("procrustes", mx, sx, my, lambda Z: Z @ Q, {"pca_dim": d, "W": Q})


def mlp(X, Y, Xv, Yv, lam: float = 100.0, hidden: int = 2048, epochs: int = 40, seed: int = 0,
        device: str = "cpu") -> Map:
    """The ridge map plus a one-hidden-layer residual (its last layer starts at zero, so training starts from the
    ridge solution). The epoch with the best validation loss is kept."""
    base = ridge(X, Y, lam)
    mx, sx, my, A, B = _prep(X, Y)
    Yvn = Yv / np.linalg.norm(Yv, axis=1, keepdims=True)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    A, B, Av, Bv, W = t(A), t(B), t((Xv - mx) / sx), t(Yvn - my), t(base.info["W"])
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], hidden), torch.nn.GELU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(hidden, B.shape[1])).to(device)
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    steps = epochs * ((len(A) + 1023) // 1024)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps)
    scale = (B ** 2).sum(1).mean()

    def loss_fn(a, b):
        p = a @ W + net(a)
        return (1 - torch.nn.functional.cosine_similarity(p, b).mean()) + ((p - b) ** 2).sum(1).mean() / scale

    net.eval()
    with torch.no_grad():
        best = float(loss_fn(Av, Bv))
    best_state, ridge_loss = {k: x.clone() for k, x in net.state_dict().items()}, best
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(A), device=device).split(1024):
            opt.zero_grad()
            loss_fn(A[idx], B[idx]).backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            v = float(loss_fn(Av, Bv))
        if v < best:
            best, best_state = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()

    def fn(Z):
        with torch.no_grad():
            return np.concatenate([(t(Z[i:i + 8192]) @ W + net(t(Z[i:i + 8192]))).cpu().numpy()
                                   for i in range(0, len(Z), 8192)])

    return Map("mlp", mx, sx, my, fn, {"lam": lam, "hidden": hidden, "epochs": epochs, "val_loss": best,
                                       "val_loss_ridge": ridge_loss, "W": base.info["W"],
                                       "state": {k: v.cpu().numpy() for k, v in best_state.items()}})


def mlp2(X, Y, Xv, Yv, hidden=(2048,), loss: str = "cos+mse", nce: float = 0.0, temperature: float = 0.05,
         dropout: float = 0.1, weight_decay: float = 1e-2, lr: float = 1e-3, epochs: int = 60, batch: int = 1024,
         ridge_lam: float | None = None, seed: int = 0, device: str = "cpu", name: str = "mlp2") -> Map:
    """A plain MLP from source to target: Linear -> GELU -> Dropout per entry of `hidden`, then a linear output
    (`hidden=(2048,)` is the two-layer MLP). Options tried by scripts/bridge_mlp.py:

    loss       "cos+mse" (direction and length), "mse", or "cos"
    nce        weight of a symmetric InfoNCE term between predictions and the batch's targets (trains 'find the
               own clip among the others' directly; the regression loss keeps the output in target coordinates)
    ridge_lam  if set, the MLP is a residual on top of the ridge map (last layer starts at zero)

    The epoch with the best validation retrieval (own clip among up to 3000 validation clips) is kept."""
    mx, sx, my, A, B = _prep(X, Y)
    Yvn = Yv / np.linalg.norm(Yv, axis=1, keepdims=True)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    A, B, Av, Bv = t(A), t(B), t((Xv - mx) / sx), t(Yvn - my)
    W = t(ridge(X, Y, ridge_lam).info["W"]) if ridge_lam is not None else None
    torch.manual_seed(seed)
    layers, d = [], A.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(dropout)]
        d = h
    net = torch.nn.Sequential(*layers, torch.nn.Linear(d, B.shape[1])).to(device)
    torch.nn.init.zeros_(net[-1].weight)   # start at the mean (or at the ridge map): the targets are small vectors
    torch.nn.init.zeros_(net[-1].bias)
    predict = (lambda a: a @ W + net(a)) if W is not None else net
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((len(A) + batch - 1) // batch))
    scale = (B ** 2).sum(1).mean()
    F = torch.nn.functional

    def loss_fn(a, b):
        p = predict(a)
        out = 0.0
        if "cos" in loss:
            out = out + (1 - F.cosine_similarity(p, b).mean())
        if "mse" in loss:
            out = out + ((p - b) ** 2).sum(1).mean() / scale
        if nce:
            logits = F.normalize(p, dim=1) @ F.normalize(b, dim=1).T / temperature
            target = torch.arange(len(a), device=a.device)
            out = out + nce * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        return out

    vi = torch.randperm(len(Av), generator=torch.Generator().manual_seed(seed))[:3000].to(device)

    def val_top1():
        net.eval()
        with torch.no_grad():
            S = F.normalize(predict(Av[vi]), dim=1) @ F.normalize(Bv[vi], dim=1).T
            return float((S.argmax(1) == torch.arange(len(vi), device=device)).float().mean())

    best, best_state, best_epoch, curve = val_top1(), {k: x.clone() for k, x in net.state_dict().items()}, 0, []
    for epoch in range(1, epochs + 1):
        net.train()
        for idx in torch.randperm(len(A), device=device).split(batch):
            opt.zero_grad()
            loss_fn(A[idx], B[idx]).backward()
            opt.step()
            sched.step()
        v = val_top1()
        curve.append(v)
        if v > best:
            best, best_epoch, best_state = v, epoch, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()

    def fn(Z):
        with torch.no_grad():
            return np.concatenate([predict(t(Z[i:i + 8192])).cpu().numpy() for i in range(0, len(Z), 8192)])

    info = {"hidden": list(hidden), "loss": loss, "nce": nce, "temperature": temperature, "dropout": dropout,
            "weight_decay": weight_decay, "lr": lr, "epochs": epochs, "ridge_lam": ridge_lam, "best_epoch": best_epoch,
            "val_top1": best, "val_curve": curve, "n_params": int(sum(p.numel() for p in net.parameters())),
            "state": {k: v.cpu().numpy() for k, v in best_state.items()}}
    if W is not None:
        info["W"] = W.cpu().numpy()
    return Map(name, mx, sx, my, fn, info)


def score(pred: np.ndarray, target: np.ndarray, mean_y: np.ndarray, n_retrieval: int = 3000, seed: int = 0) -> dict:
    """How well `pred` reproduces `target` (both in target coordinates): R2 around the training mean, centred
    cosine, and whether a prediction finds its own clip among `n_retrieval` random targets (centred cosine)."""
    T = target / np.linalg.norm(target, axis=1, keepdims=True)
    r2 = 1 - ((pred - T) ** 2).sum() / ((T - T.mean(0)) ** 2).sum()
    Pc, Tc = pred - mean_y, T - mean_y
    Pc, Tc = Pc / np.linalg.norm(Pc, axis=1, keepdims=True), Tc / np.linalg.norm(Tc, axis=1, keepdims=True)
    idx = np.random.default_rng(seed).permutation(len(T))[:n_retrieval]
    S = Pc[idx] @ Tc[idx].T
    rank = (S > np.diag(S)[:, None]).sum(1)
    return {"r2": float(r2), "cos": float((Pc * Tc).sum(1).mean()), "top1": float((rank == 0).mean()),
            "top10": float((rank < 10).mean()), "n": int(len(T)), "n_retrieval": int(len(idx))}
