"""Geometry screen: a fast, label-based ranking of (audio encoder, layer, preprocessing) x (text encoder, text set).

ORACLE DIAGNOSTIC. Every number here is computed with the class labels of the ``fit`` split (class centroids,
purity, paired Procrustes). Nothing in this module is an unpaired result; it only tells us where the unpaired
search has a chance, so the GeoWarP budget goes to promising configurations. Rows carry ``oracle=True``.

One CSV row per dataset x audio encoder x variant x layer x audio preprocessing x text encoder x text set x text
preprocessing, appended to ``results/screen/<dataset>.csv`` (resumable: rows already present are skipped).

Class level (C classes, audio class i <-> text class i is the true matching):

- ``K_A``, ``K_T``: centred linear kernels of the L2-normalised class centroids (audio: mean clip per class;
  text: mean text per class).
- ``pearson`` / ``spearman``: correlation of the off-diagonal kernel entries under the true matching.
- ``z`` / ``p``: the true matching against random permutations of the text classes (``z_spearman``,
  ``p_spearman`` likewise on ranks). C <= 8: all C! permutations (exact); otherwise ``n_perm`` sampled ones
  (``exhaustive`` says which). ``p`` is one-sided, ``(1 + #{null >= true}) / (1 + n)`` when sampled.
- ``true_rank`` (1 = best) and ``true_percentile`` (100 = no permutation fits better) of the true matching
  among those permutations (Pearson).
- ``best_acc``: fraction of classes matched correctly by the best-fitting permutation (exhaustive for C <= 8,
  otherwise the best of a vectorised multi-start 2-opt from random starts); ``best_r`` is its Pearson r, so
  ``best_r > pearson`` means a wrong matching fits better than the true one. ``true_2opt_acc``: 2-opt started
  *at* the true matching (1.0 = the truth is a local optimum).
  CAVEAT for C > 8: random-start 2-opt is a weak QAP solver. On a planted 50-class problem with a true
  Pearson of 0.85 it stops at wrong local optima around r = 0.45 and never reaches the truth (scipy's FAQ
  does no better). So there ``best_acc`` / ``best_r`` are lower bounds on what a matching search can reach;
  what is certain is the direction ``best_r > pearson`` => the truth is not the best-fitting permutation.
- ``class_mknn``: mean overlap of the 3 nearest classes in ``K_A`` and ``K_T``.

Clip level:

- ``kmeans_purity`` (K = C, majority vote per cluster) and ``kmeans_acc`` (one-to-one Hungarian),
  ``knn1_acc`` (leave-one-out cosine 1-NN): audio only, the same for every text column of a (layer, prep).
- ``cv_procrustes_acc``: 5-fold stratified cross-validated paired orthogonal Procrustes, pairs = clip <-> the
  mean text of its class, scored on the held-out fold by nearest class text. As in ``align.fit`` both sides are
  centred (audio: training-fold mean) and L2-normalised first. The pair targets span only C directions, so the
  Procrustes solution is computed in that subspace (identical scores, no d_x x d_y SVD).

Preprocessing (fitted on each side separately, audio on the fit-split clips, text on the whole text set):
``none`` L2 only | ``center`` L2, subtract mean, L2 | ``pcaK`` centre, PCA to K, L2 | ``pcaK_whiten`` PCA to K
with unit variance per component, L2 | ``abttK`` all-but-the-top: centre, remove the top K PCs, L2.
"""

from __future__ import annotations

import csv
import itertools
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from hackatum.deprecated.align import l2

LEVELS = {"esc50": "species", "zebra_finch": "call_type", "meerkat": "call_type"}
DEFAULT_LEVEL = "call_type"
AUDIO_PREPS = ("none", "center", "pca32", "pca64", "pca128", "pca64_whiten", "abtt1", "abtt3")
TEXT_PREPS = ("center", "abtt1")
EXHAUSTIVE_MAX = 8
KEY = ("dataset", "audio_encoder", "audio_variant", "layer", "audio_prep", "text_encoder", "text_set", "text_prep")
COLUMNS = KEY + (
    "level", "oracle", "is_last_layer", "n_clips", "n_classes", "n_texts", "d_audio", "d_text", "chance",
    "pearson", "spearman", "z", "p", "z_spearman", "p_spearman", "n_perms", "exhaustive", "true_rank",
    "true_percentile", "best_r", "best_acc", "true_2opt_acc", "class_mknn",
    "kmeans_purity", "kmeans_acc", "knn1_acc", "cv_procrustes_acc",
)


# ---------------------------------------------------------------------------------------------------------------
# preprocessing
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class PCABasis:
    """L2 + mean + principal axes of one side, computed once and shared by all preprocessing variants."""

    mean: np.ndarray  # [d]
    components: np.ndarray  # [r, d]
    std: np.ndarray  # [r] standard deviation along each component

    @classmethod
    def fit(cls, x: np.ndarray) -> PCABasis:
        x = l2(np.asarray(x, dtype=np.float32))
        mean = x.mean(0)
        _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
        keep = s > s[0] * 1e-6 if len(s) else slice(None)
        return cls(mean, vt[keep], s[keep] / np.sqrt(max(1, x.shape[0] - 1)))


def apply_prep(x: np.ndarray, basis: PCABasis, name: str) -> np.ndarray:
    x = l2(np.asarray(x, dtype=np.float32))
    if name == "none":
        return x
    xc = x - basis.mean
    if name == "center":
        return l2(xc)
    m = re.fullmatch(r"pca(\d+)(_whiten)?", name)
    if m:
        k = min(int(m.group(1)), len(basis.components))
        z = xc @ basis.components[:k].T
        if m.group(2):
            z = z / basis.std[:k]
        return l2(z)
    m = re.fullmatch(r"abtt(\d+)", name)
    if m:
        k = min(int(m.group(1)), max(0, len(basis.components) - 1))
        top = basis.components[:k]
        return l2(xc - (xc @ top.T) @ top)
    raise ValueError(f"unknown preprocessing {name!r}")


# ---------------------------------------------------------------------------------------------------------------
# class level
# ---------------------------------------------------------------------------------------------------------------
def class_centroids(x: np.ndarray, y: np.ndarray, n_cls: int) -> np.ndarray:
    return l2(np.stack([x[y == c].mean(0) for c in range(n_cls)]))


def centred_kernel(cent: np.ndarray) -> np.ndarray:
    c = cent.astype(np.float64) - cent.mean(0)
    return c @ c.T


def _standardise_offdiag(k: np.ndarray, ranks: bool = False) -> np.ndarray:
    """Symmetric matrix -> zero diagonal, off-diagonal entries (optionally their ranks) with mean 0 / std 1."""
    n = k.shape[0]
    iu = np.triu_indices(n, 1)
    v = k[iu].astype(np.float64)
    if ranks:
        from scipy.stats import rankdata

        v = rankdata(v)
    sd = v.std()
    v = (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)
    out = np.zeros((n, n))
    out[iu] = v
    return out + out.T


def perm_scores(a: np.ndarray, b: np.ndarray, perms: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Pearson r of off-diagonal entries of ``a`` and ``b[p][:, p]`` for each permutation ``p`` in ``perms``.

    ``a``, ``b`` come from ``_standardise_offdiag`` (the off-diagonal multiset is permutation invariant, so
    the correlation is just a scaled inner product). ``b`` may be a stack ``[m, C, C]`` scored against ``a``
    ``[m, C, C]`` with one gather; the result is then ``[m, R]``."""
    n = a.shape[-1]
    single = b.ndim == 2
    af = np.ascontiguousarray(a.reshape(-1, n * n))  # [m, C*C]
    bf = np.ascontiguousarray(b.reshape(-1, n * n).T)  # [C*C, m]
    out = np.empty((af.shape[0], len(perms)))
    for s in range(0, len(perms), chunk):
        p = perms[s:s + chunk]
        idx = (p[:, :, None] * n + p[:, None, :]).reshape(len(p), -1)
        out[:, s:s + chunk] = np.einsum("mk,rkm->mr", af, bf[idx])
    out /= n * (n - 1)
    return out[0] if single else out


def two_opt(a: np.ndarray, b: np.ndarray, perms: np.ndarray, max_iter: int | None = None) -> np.ndarray:
    """Best-improvement 2-opt (pairwise swaps) for ``max_p sum_ij a_ij b[p_i, p_j]``, all restarts at once.

    ``a``, ``b``: symmetric with zero diagonal. ``perms [R, C]`` are the starting points; returns the local optima.
    Every iteration evaluates all C^2 swaps of all R restarts with one batched matmul."""
    p = np.array(perms, dtype=np.int64, copy=True)
    r, n = p.shape
    rows = np.arange(r)
    for _ in range(max_iter or 20 * n):
        bp = b[p[:, :, None], p[:, None, :]]  # [R, C, C]
        g = a @ bp
        d = np.einsum("rii->ri", g)
        delta = g + g.transpose(0, 2, 1) - d[:, :, None] - d[:, None, :] + 2 * a * bp  # half the objective gain
        flat = delta.reshape(r, -1)
        idx = flat.argmax(1)
        move = flat[rows, idx] > 1e-10
        if not move.any():
            break
        i, j = np.divmod(idx[move], n)
        mr = rows[move]
        p[mr, i], p[mr, j] = p[mr, j], p[mr, i]
    return p


def _mutual_knn(ka: np.ndarray, kb: np.ndarray, k: int = 3) -> float:
    n = ka.shape[0]
    k = min(k, n - 1)
    if k < 1:
        return float("nan")

    def nn(m):
        m = m.astype(np.float64).copy()
        np.fill_diagonal(m, -np.inf)
        return np.argsort(-m, axis=1)[:, :k]

    na, nb = nn(ka), nn(kb)
    return float(np.mean([len(set(na[i]) & set(nb[i])) / k for i in range(n)]))


_ALL_PERMS: dict[int, np.ndarray] = {}


def _all_perms(n: int) -> np.ndarray:
    if n not in _ALL_PERMS:
        _ALL_PERMS[n] = np.array(list(itertools.permutations(range(n))), dtype=np.int64)
    return _ALL_PERMS[n]


def matching_stats(ka: np.ndarray, kb: np.ndarray, n_perm: int = 2000, n_restarts: int = 64, seed: int = 0,
                   exhaustive_max: int = EXHAUSTIVE_MAX) -> dict:
    """Class-level statistics of the true matching (identity) between two [C, C] kernels. See module docstring."""
    n = ka.shape[0]
    ident = np.arange(n)[None]
    rng = np.random.default_rng(seed)
    a, b = _standardise_offdiag(ka), _standardise_offdiag(kb)
    ar, br = _standardise_offdiag(ka, ranks=True), _standardise_offdiag(kb, ranks=True)
    true = float(perm_scores(a, b, ident)[0])
    true_s = float(perm_scores(ar, br, ident)[0])
    exhaustive = n <= exhaustive_max
    if exhaustive:
        perms = _all_perms(n)
        other = ~(perms == ident).all(1)
    else:
        perms = np.argsort(rng.random((n_perm, n)), axis=1)
        other = np.ones(len(perms), dtype=bool)
    sc, sc_s = perm_scores(np.stack([a, ar]), np.stack([b, br]), perms)
    eps = 1e-9

    def z_p(obs, null):
        null = null[other]
        sd = null.std()
        z = float((obs - null.mean()) / sd) if sd > 0 else float("nan")
        ge = int((null >= obs - eps).sum())
        return z, float((1 + ge) / (1 + len(null)))  # exhaustive: the +1 is the true matching itself

    z, p = z_p(true, sc)
    zs, ps = z_p(true_s, sc_s)
    null = sc[other]
    if exhaustive:
        best = perms[int(sc.argmax())]
        best_r = float(sc.max())
    else:
        starts = np.argsort(rng.random((n_restarts, n)), axis=1)
        opt = two_opt(a, b, starts)
        osc = perm_scores(a, b, opt)
        best, best_r = opt[int(osc.argmax())], float(osc.max())
    from_true = two_opt(a, b, ident)[0]
    return {
        "pearson": true, "spearman": true_s, "z": z, "p": p, "z_spearman": zs, "p_spearman": ps,
        "n_perms": int(other.sum()), "exhaustive": bool(exhaustive),
        "true_rank": int(1 + (null > true + eps).sum()),
        "true_percentile": float(100.0 * (null <= true + eps).mean()) if len(null) else float("nan"),
        "best_r": best_r, "best_acc": float((best == ident[0]).mean()),
        "true_2opt_acc": float((from_true == ident[0]).mean()),
        "class_mknn": _mutual_knn(ka, kb),
    }


# ---------------------------------------------------------------------------------------------------------------
# clip level
# ---------------------------------------------------------------------------------------------------------------
def kmeans_scores(x: np.ndarray, y: np.ndarray, n_cls: int, seed: int = 0) -> tuple[float, float]:
    """(purity, one-to-one Hungarian accuracy) of k-means with K = number of classes."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans

    k = max(1, min(n_cls, x.shape[0]))
    cl = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(x)
    table = np.zeros((k, n_cls), dtype=np.int64)
    np.add.at(table, (cl, y), 1)
    r, c = linear_sum_assignment(-table)
    return float(table.max(1).sum() / len(y)), float(table[r, c].sum() / len(y))


def knn1_acc(x: np.ndarray, y: np.ndarray) -> float:
    """Leave-one-out cosine 1-NN accuracy (x rows L2-normalised)."""
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    return float((y[sim.argmax(1)] == y).mean())


def stratified_folds(y: np.ndarray, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=np.int64)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        fold[idx] = (np.arange(len(idx)) + rng.integers(n_folds)) % n_folds
    return fold


def procrustes_folds(x: np.ndarray, y: np.ndarray, n_cls: int, fold: np.ndarray) -> list[tuple]:
    """Text-independent part of the CV Procrustes: per fold ``(S [d, C], X_test [m, d], y_test)`` where
    ``S = X_train^T onehot`` (so the cross-covariance with the class texts ``T`` is ``S @ T``)."""
    out = []
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        mu = x[tr].mean(0)
        xtr, xte = l2(x[tr] - mu), l2(x[te] - mu)
        s = np.zeros((x.shape[1], n_cls), dtype=np.float64)
        ytr = y[tr]
        for c in range(n_cls):
            s[:, c] = xtr[ytr == c].sum(0)
        out.append((s, xte.astype(np.float64), y[te]))
    return out


def cv_procrustes_acc(folds: list[tuple], t: np.ndarray) -> float:
    """Held-out accuracy of the paired orthogonal Procrustes map onto the class texts ``t [C, d_y]``.

    ``M = S T`` has rank <= C. With ``T = U_t S_t V_t^T`` and ``S U_t S_t = U s V^T`` the Procrustes solution on
    the relevant subspace is ``W = U V^T V_t^T``, and ``X W T^T = X U V^T S_t U_t^T``: only the Gram of T is needed.
    """
    tc = l2(t.astype(np.float64) - t.mean(0))
    w, ut = np.linalg.eigh(tc @ tc.T)
    b = ut * np.sqrt(np.clip(w, 0, None))  # [C, C] = U_t S_t
    hit = n = 0
    for s, xte, yte in folds:
        u, _, vt = np.linalg.svd(s @ b, full_matrices=False)
        pred = ((xte @ u) @ vt @ b.T).argmax(1)
        hit += int((pred == yte).sum())
        n += len(yte)
    return hit / max(1, n)


# ---------------------------------------------------------------------------------------------------------------
# one (audio encoder, layer) unit against all text columns
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class TextColumn:
    encoder: str
    text_set: str
    prep: str
    classes: tuple[str, ...]
    centroids: np.ndarray  # [C, d_y], L2-normalised class means of the preprocessed texts
    n_texts: int


def text_columns(emb: np.ndarray, labels: np.ndarray, encoder: str, text_set: str, preps=TEXT_PREPS) -> list[TextColumn]:
    """``emb [m, d]`` all texts of the level, ``labels [m]`` their class names."""
    classes = tuple(sorted(set(labels)))
    y = np.array([classes.index(c) for c in labels])
    basis = PCABasis.fit(emb)
    return [TextColumn(encoder, text_set, p, classes, class_centroids(apply_prep(emb, basis, p), y, len(classes)),
                       len(emb)) for p in preps]


def screen_layer(x: np.ndarray, labels: np.ndarray, columns: list[TextColumn], preps=AUDIO_PREPS,
                 skip: set | None = None, n_perm: int = 2000, n_restarts: int = 64, seed: int = 0) -> list[dict]:
    """All rows for one audio matrix ``x [n, d]`` (fit split) with clip class names ``labels [n]`` ("" = unknown).

    ``skip`` holds ``(audio_prep, text_encoder, text_set, text_prep)`` tuples that are already done.
    Returned rows contain the audio_prep / text_* key columns and all metrics; the caller adds the rest."""
    skip = skip or set()
    labels = np.asarray(labels).astype(str)
    basis = None
    rows = []
    for prep in preps:
        todo = [c for c in columns if (prep, c.encoder, c.text_set, c.prep) not in skip]
        if not todo:
            continue
        if basis is None:
            basis = PCABasis.fit(x)
        xp_all = apply_prep(x, basis, prep)
        audio_side: dict[tuple, dict] = {}
        for col in todo:
            classes = tuple(c for c in col.classes if (labels == c).any())
            if len(classes) < 3:
                continue
            if classes not in audio_side:
                cidx = {c: i for i, c in enumerate(classes)}
                mask = np.array([lb in cidx for lb in labels])
                xp, y = xp_all[mask], np.array([cidx[lb] for lb in labels[mask]])
                n_cls = len(classes)
                purity, kacc = kmeans_scores(xp, y, n_cls, seed)
                audio_side[classes] = {
                    "kernel": centred_kernel(class_centroids(xp, y, n_cls)),
                    "folds": procrustes_folds(xp, y, n_cls, stratified_folds(y, 5, seed)),
                    "metrics": {"n_clips": int(mask.sum()), "n_classes": n_cls, "d_audio": int(xp.shape[1]),
                                "chance": 1.0 / n_cls, "kmeans_purity": purity, "kmeans_acc": kacc,
                                "knn1_acc": knn1_acc(xp, y)},
                }
            side = audio_side[classes]
            t = col.centroids[[col.classes.index(c) for c in classes]]
            rows.append({
                "audio_prep": prep, "text_encoder": col.encoder, "text_set": col.text_set, "text_prep": col.prep,
                "oracle": True, "n_texts": col.n_texts, "d_text": int(t.shape[1]),
                **side["metrics"],
                **matching_stats(side["kernel"], centred_kernel(t), n_perm, n_restarts, seed),
                "cv_procrustes_acc": cv_procrustes_acc(side["folds"], t),
            })
    return rows


# ---------------------------------------------------------------------------------------------------------------
# cache discovery, driver, CSV
# ---------------------------------------------------------------------------------------------------------------
def _subdirs(p: Path) -> list[str]:
    return sorted(d.name for d in p.iterdir() if d.is_dir()) if p.is_dir() else []


def discover_datasets() -> list[str]:
    from hackatum.paths import EMBEDDINGS, MANIFESTS

    return [d for d in _subdirs(EMBEDDINGS / "audio")
            if (EMBEDDINGS / "text" / d).is_dir() and (MANIFESTS / f"{d}.parquet").exists()]


def discover_audio(dataset: str) -> list[tuple[str, str, int, bool]]:
    """(encoder, variant, layer, is_last) for every cached layer file."""
    from hackatum.paths import EMBEDDINGS

    out = []
    root = EMBEDDINGS / "audio" / dataset
    for enc in _subdirs(root):
        for var in _subdirs(root / enc):
            d = root / enc / var
            if not (d / "ids.txt").exists():
                continue
            layers = sorted(int(m.group(1)) for f in d.glob("layer_*.npy") if (m := re.fullmatch(r"layer_(\d+)", f.stem)))
            try:
                last = json.loads((d / "info.json").read_text()).get("last_layer")
            except (OSError, ValueError):
                last = None
            last = max(layers, default=None) if last is None else last
            out += [(enc, var, k, k == last) for k in layers]
    return out


def discover_text(dataset: str) -> list[tuple[str, str]]:
    from hackatum.paths import EMBEDDINGS

    root = EMBEDDINGS / "text" / dataset
    return [(enc, ts) for enc in _subdirs(root) for ts in _subdirs(root / enc)
            if (root / enc / ts / "emb.npy").exists() and (root / enc / ts / "texts.parquet").exists()]


def load_text_columns(dataset: str, level: str, pairs: list[tuple[str, str]], preps=TEXT_PREPS) -> list[TextColumn]:
    from hackatum import cache

    cols = []
    for enc, ts in pairs:
        try:
            emb, texts, _ = cache.load_text(dataset, enc, ts)
        except (OSError, ValueError):  # a text set that is being written right now: picked up on the next run
            continue
        if emb.shape[0] != len(texts):
            continue
        mask =(texts["label_level"].astype(str) == level).to_numpy() & (texts["label"].astype(str) != "").to_numpy()
        if mask.sum() < 3 or not np.isfinite(emb[mask]).all():
            continue
        cols += text_columns(emb[mask], texts["label"].astype(str).to_numpy()[mask], enc, ts, preps)
    return cols


def read_done(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    df = pd.read_csv(path, usecols=list(KEY), dtype=str)
    return set(map(tuple, df.to_numpy()))


def append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with open(path, newline="") as f:
            header = next(csv.reader(f))
        if tuple(header) != COLUMNS:
            raise ValueError(f"{path} has a different header; move it away or pass another --out")
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})


_CTX: dict = {}


def _run_unit(unit: tuple) -> tuple[tuple, list[dict], str]:
    """Worker: one (encoder, variant, layer). Uses the per-dataset context set up before the pool forks."""
    enc, var, layer, is_last = unit
    ctx = _CTX
    try:
        from hackatum import cache

        d = cache.audio_dir(ctx["dataset"], enc, var)
        x = np.load(d / f"layer_{layer}.npy").astype(np.float32)
        ids = (d / "ids.txt").read_text().split()
        if x.shape[0] != len(ids):
            return unit, [], f"{x.shape[0]} rows but {len(ids)} ids (cache being written?)"
        lab = ctx["labels"].reindex(ids)
        keep = lab.notna().to_numpy()
        x, lab = x[keep], lab[keep].to_numpy()
        if not np.isfinite(x).all():
            return unit, [], "non-finite embeddings"
        key = (ctx["dataset"], enc, var, str(layer))
        skip = {k[4:] for k in ctx["done"] if k[:4] == key}
        rows = screen_layer(x, lab, ctx["columns"], ctx["preps"], skip, ctx["n_perm"], ctx["n_restarts"], ctx["seed"])
        base = {"dataset": ctx["dataset"], "level": ctx["level"], "audio_encoder": enc, "audio_variant": var,
                "layer": layer, "is_last_layer": bool(is_last)}
        return unit, [{**base, **r} for r in rows], ""
    except Exception as e:  # one broken cache dir must not kill the sweep
        return unit, [], f"{type(e).__name__}: {e}"


def run_dataset(dataset: str, out_dir: Path, audio_encoders=None, text_encoders=None, text_sets=None, layers=None,
                preps=AUDIO_PREPS, text_preps=TEXT_PREPS, workers: int = 1, n_perm: int = 2000,
                n_restarts: int = 64, seed: int = 0, level: str | None = None, log=print) -> int:
    """Screen everything cached for ``dataset`` (after filters); returns the number of new rows."""
    from hackatum import manifest

    level = level or LEVELS.get(dataset, DEFAULT_LEVEL)
    man = manifest.load(dataset)
    man = man[(man["split"] == "fit") & (man[level].astype(str) != "")]
    labels = man.set_index("clip_id")[level].astype(str)
    pairs = [(e, s) for e, s in discover_text(dataset)
             if (not text_encoders or e in text_encoders) and (not text_sets or s in text_sets)]
    columns = load_text_columns(dataset, level, pairs, text_preps)
    units = [u for u in discover_audio(dataset) if (not audio_encoders or u[0] in audio_encoders)
             and (not layers or u[2] in layers or ("last" in layers and u[3]))]
    path = Path(out_dir) / f"{dataset}.csv"
    done = read_done(path)
    want = {(p, c.encoder, c.text_set, c.prep) for p in preps for c in columns}
    todo = [u for u in units
            if not want <= {k[4:] for k in done if k[:4] == (dataset, u[0], u[1], str(u[2]))}]
    log(f"[{dataset}] level={level} fit clips={len(labels)} classes={labels.nunique()} text columns={len(columns)} "
        f"audio layers={len(units)} (to do: {len(todo)})")
    if not todo or not columns:
        return 0
    _CTX.update(dataset=dataset, level=level, labels=labels, columns=columns, preps=tuple(preps), done=done,
                n_perm=n_perm, n_restarts=n_restarts, seed=seed)
    n_new, t0 = 0, time.time()

    def handle(i, res):
        nonlocal n_new
        unit, rows, err = res
        append_rows(path, rows)
        n_new += len(rows)
        log(f"[{dataset}] {i + 1}/{len(todo)} {unit[0]}/{unit[1]}/layer_{unit[2]}: {len(rows)} rows"
            f"{' ERROR ' + err if err else ''} ({time.time() - t0:.0f}s)")

    if workers <= 1:
        for i, u in enumerate(todo):
            handle(i, _run_unit(u))
    else:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_run_unit, todo)):
                handle(i, res)
    return n_new


# ---------------------------------------------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------------------------------------------
SUMMARY_COLS = ["audio_encoder", "layer", "audio_prep", "text_encoder", "text_set", "text_prep", "z", "p",
                "true_percentile", "best_acc", "cv_procrustes_acc", "kmeans_purity", "knn1_acc"]


def summary(out_dir: Path, datasets=None, top: int = 10, distinct: bool = False) -> dict[str, pd.DataFrame]:
    """Top ``top`` rows per dataset by class-level z. ``distinct``: best row per (audio encoder, text encoder,
    text set) first, so the table is not ten preprocessing variants of one pair."""
    out = {}
    for path in sorted(Path(out_dir).glob("*.csv")):
        if datasets and path.stem not in datasets:
            continue
        df = pd.read_csv(path).sort_values("z", ascending=False, kind="stable")
        if distinct:
            df = df.drop_duplicates(["audio_encoder", "text_encoder", "text_set"])
        out[path.stem] = df.head(top)[SUMMARY_COLS].reset_index(drop=True)
    return out
