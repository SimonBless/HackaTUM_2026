"""Scores for a chosen word set and for the 'translation' it gives (the nearest chosen word of each clip)."""

import numpy as np
import torch


def coverage(S_sel: torch.Tensor) -> dict:
    """S_sel: [n clips, k chosen words] centred cosine. `coverage` = mean similarity to the nearest chosen word;
    `perplexity` = effective number of words in use (exp of the entropy of the nearest-word histogram)."""
    best, arg = S_sel.max(1)
    p = torch.bincount(arg, minlength=S_sel.shape[1]).double() / len(arg)
    ent = -(p[p > 0] * p[p > 0].log()).sum()
    return {"coverage": float(best.mean()), "perplexity": float(ent.exp()),
            "words_used": int((p >= 1e-3).sum()), "top_word_share": float(p.max())}


def nmi(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised mutual information (arithmetic mean of the entropies) between two labelings."""
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    c = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(c, (ai, bi), 1)
    p = c / c.sum()
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum()
    h = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    return float(mi / max((h(pa) + h(pb)) / 2, 1e-12))


def probe(Ftr, ytr, Fte, yte, l2: float = 1e-3, device: str = "cpu") -> dict:
    """Multinomial logistic regression on standardised features; accuracy and macro-F1 on the test rows."""
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    Ftr, Fte = t(Ftr), t(Fte)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr, Fte = (Ftr - mu) / sd, (Fte - mu) / sd
    classes, ytr_i = np.unique(ytr, return_inverse=True)
    y = torch.as_tensor(ytr_i, device=device)
    W = torch.zeros(Ftr.shape[1], len(classes), device=device, requires_grad=True)
    b = torch.zeros(len(classes), device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=100, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Ftr @ W + b, y) + l2 * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    pred = classes[(Fte @ W + b).argmax(1).cpu().numpy()]
    f1 = []
    for c in classes:
        tp = ((pred == c) & (yte == c)).sum()
        f1.append(0.0 if tp == 0 else 2 * tp / ((pred == c).sum() + (yte == c).sum()))
    return {"acc": float((pred == yte).mean()), "macro_f1": float(np.mean(f1)), "n_test": int(len(yte))}


def probe_cv(F, y, folds: int = 5, seed: int = 0, device: str = "cpu") -> float:
    """Accuracy of `probe` over `folds` random folds of all rows (more rows than the official validation split,
    so differences between word sets are measurable; clips of one video can fall into different folds)."""
    fold = np.random.default_rng(seed).permutation(len(y)) % folds
    hits = sum(probe(F[fold != i], y[fold != i], F[fold == i], y[fold == i], device=device)["acc"] * (fold == i).sum()
               for i in range(folds))
    return float(hits / len(y))


def zero_shot(Y: torch.Tensor, C: torch.Tensor, labels: np.ndarray, classes: list[str]) -> float:
    """Accuracy of argmax_c cos(y, class text c). Y [n, d] and C [n classes, d] normalised (centred or not)."""
    pred = np.asarray(classes)[(Y @ C.T).argmax(1).cpu().numpy()]
    return float((pred == labels).mean())


def lift_table(S_sel: torch.Tensor, labels: np.ndarray, words: list[str], top: int = 6) -> dict:
    """For each label: the chosen words whose similarity is highest in that label's clips relative to all clips
    (difference of means in units of its standard error). This is the 'translation' of a label."""
    S = S_sel.cpu().numpy()
    mu, sd = S.mean(0), S.std(0) + 1e-9
    out = {}
    for c in sorted(set(labels)):
        m = labels == c
        z = (S[m].mean(0) - mu) / (sd / np.sqrt(m.sum()))
        order = np.argsort(-z)[:top]
        out[c] = [(words[j], round(float(z[j]), 1)) for j in order]
    return out
