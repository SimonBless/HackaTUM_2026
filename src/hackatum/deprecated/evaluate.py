"""Label-based scoring of a fitted map. This is the ONLY place that reads labels (plus oracle-pair construction).

Per label level (``texts.label_level``, matched to the manifest column of the same name):

- ``acc`` / ``acc_top3``: label transfer by nearest text. Each class is scored by the max cosine over its texts
  (= the label of the nearest text, and the 3 classes with the nearest texts for top-3).
- ``acc_mean`` / ``acc_mean_top3``: nearest class by mean cosine over that class's texts.
- ``cluster_acc``: k-means (K = #classes) on the mapped audio, each cluster centroid matched one-to-one to a
  class by Hungarian on centroid-class mean similarity (label-free assignment, labels only for scoring).
  ``cluster_oracle_acc`` is the Hungarian on the cluster/label contingency table: a ceiling that does not
  depend on the map at all (k-means is rotation-invariant).
- ``acc_csls``: as ``acc`` but on CSLS scores (Conneau et al. 2018), a hubness correction:
  ``2 cos(x, t) - r_T(x) - r_X(t)`` with ``r_T(x)`` the mean cosine of clip x to its ``CSLS_K`` nearest texts and
  ``r_X(t)`` the mean cosine of text t to its nearest clips of the scored set (transductive, label-free). Unlike
  word translation, a text here has hundreds of true neighbours (its whole class), so with 10 clip neighbours
  every text would look like a hub and nothing would be corrected: the clip-side neighbourhood is the nearest
  ``CSLS_CLIP_FRAC`` of the scored clips instead.
- ``acc_balanced``: the max-over-texts class scores are turned into a balanced assignment (Sinkhorn optimal
  transport with a uniform class prior, ``align.sinkhorn_assign``): no class can take all clips. Label-free and
  transductive too; it assumes roughly equal class sizes, so it can hurt on very skewed data.
  Both are extra columns: ``acc`` and the gate are unchanged.
- ``chance`` = 1/C, ``chance_top3`` = min(3, C)/C, ``majority`` = most frequent class rate.
- Nulls: (a) ``n_null`` Haar-random semi-orthogonal maps with the *same* preprocessing, (b) ``n_null``
  shuffles of the text labels within the level. Empirical one-sided p = (1 + #{null >= obs}) / (1 + n_null).
- ``gate`` (PLAN decision 7, single run): acc > chance and p < 0.05 against both nulls.
  ``gate_over_seeds`` adds: true in >= 3 seeds (all seeds given must pass).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from hackatum.deprecated.align import l2, sinkhorn_assign

HEADLINE = ("acc", "acc_top3", "acc_mean", "acc_mean_top3", "cluster_acc")
CSLS_K = 10
CSLS_CLIP_FRAC = 0.5


def csls(sim: np.ndarray, k: int = CSLS_K, k_clips: int | None = None) -> np.ndarray:
    """Cross-domain similarity local scaling of ``sim [n clips, m texts]``: ``k`` text neighbours per clip,
    ``k_clips`` clip neighbours per text (default: ``CSLS_CLIP_FRAC`` of the clips, at least ``k``)."""
    if k_clips is None:
        k_clips = max(k, int(round(CSLS_CLIP_FRAC * sim.shape[0])))
    kt, kx = max(1, min(k, sim.shape[1])), max(1, min(k_clips, sim.shape[0]))
    r_x = np.partition(sim, sim.shape[1] - kt, axis=1)[:, -kt:].mean(1)
    r_t = np.partition(sim, sim.shape[0] - kx, axis=0)[-kx:].mean(0)
    return 2 * sim - r_x[:, None] - r_t[None, :]


def _class_scores(sim: np.ndarray, text_cls: np.ndarray, n_cls: int):
    """sim [n, m], text_cls [m] in 0..C-1 -> (max [n, C], mean [n, C])."""
    mx = np.full((sim.shape[0], n_cls), -np.inf, dtype=np.float32)
    mean = np.zeros((sim.shape[0], n_cls), dtype=np.float32)
    for c in range(n_cls):
        cols = text_cls == c
        if cols.any():
            mx[:, c] = sim[:, cols].max(1)
            mean[:, c] = sim[:, cols].mean(1)
        else:
            mean[:, c] = -np.inf
    return mx, mean


def _topk_acc(scores: np.ndarray, y: np.ndarray, k: int) -> float:
    k = min(k, scores.shape[1])
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    return float((top == y[:, None]).any(1).mean())


def _cluster_acc(z: np.ndarray, clusters: np.ndarray, t: np.ndarray, text_cls: np.ndarray, y: np.ndarray, n_cls):
    k = clusters.max() + 1
    cent = l2(np.stack([z[clusters == j].mean(0) for j in range(k)]))
    _, mean = _class_scores(cent @ t.T, text_cls, n_cls)
    mean = np.where(np.isfinite(mean), mean, -1e9)
    rows, cols = linear_sum_assignment(-mean)
    assign = np.full(k, -1)
    assign[rows] = cols
    return float((assign[clusters] == y).mean())


def score_level(z, t, text_cls, y, n_cls, clusters=None) -> dict:
    """All map-dependent metrics for one level. z [n, d] mapped clips, t [m, d] texts, y [n] class ids."""
    sim = z @ t.T
    mx, mean = _class_scores(sim, text_cls, n_cls)
    out = {
        "acc": _topk_acc(mx, y, 1),
        "acc_top3": _topk_acc(mx, y, 3),
        "acc_mean": _topk_acc(mean, y, 1),
        "acc_mean_top3": _topk_acc(mean, y, 3),
        "acc_csls": _topk_acc(_class_scores(csls(sim), text_cls, n_cls)[0], y, 1),
        "acc_balanced": float((sinkhorn_assign(mx).argmax(1) == y).mean()) if n_cls > 1 else 1.0,
    }
    if clusters is not None:
        out["cluster_acc"] = _cluster_acc(z, clusters, t, text_cls, y, n_cls)
    return out


def _p_value(obs: float, null: list[float]) -> float:
    null = np.asarray(null)
    return float((1 + (null >= obs - 1e-12).sum()) / (1 + len(null)))


def _kmeans(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    from sklearn.cluster import KMeans

    k = max(1, min(k, x.shape[0]))
    return KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(x)


def _contingency_acc(clusters: np.ndarray, y: np.ndarray) -> float:
    table = pd.crosstab(clusters, y).to_numpy()
    r, c = linear_sum_assignment(-table)
    return float(table[r, c].sum() / len(y))


def levels_to_score(texts: pd.DataFrame, clip_labels: dict[str, np.ndarray]) -> list[str]:
    have = set(texts["label_level"].astype(str))
    return [lv for lv, lab in clip_labels.items() if lv in have and (np.asarray(lab) != "").any()]


def evaluate(
    mapper,
    X_eval: np.ndarray,
    Y_text: np.ndarray,
    texts: pd.DataFrame,
    clip_labels: dict[str, np.ndarray],
    n_null: int = 50,
    seed: int = 0,
    cluster: bool = True,
) -> tuple[dict, dict]:
    """Score ``mapper`` on ``X_eval`` (rows aligned with each ``clip_labels[level]``).

    Returns ``(metrics, baselines)`` in the ``hackatum.results`` schema: ``metrics[level]`` holds the observed
    metrics, chance levels, p-values against both nulls and the single-run gate; ``baselines`` summarises the
    null distributions per level.
    """
    z_all = mapper.transform(X_eval)
    t_all = mapper.transform_text(Y_text)
    x_pre = mapper.preprocess_audio(X_eval)
    rot_mappers = [mapper.with_random_weight(10_000 * (seed + 1) + i) for i in range(n_null)]
    z_rot = [m.transform(X_eval) for m in rot_mappers]
    rng = np.random.default_rng(seed)
    metrics, baselines = {}, {"random_rotation": {}, "shuffled_text": {}}
    for level in levels_to_score(texts, clip_labels):
        tmask = (texts["label_level"].astype(str) == level).to_numpy()
        tlab = texts["label"].astype(str).to_numpy()[tmask]
        classes = sorted(set(tlab))
        cidx = {c: i for i, c in enumerate(classes)}
        text_cls = np.array([cidx[c] for c in tlab])
        lab = np.asarray(clip_labels[level]).astype(str)
        cmask = np.array([lb in cidx for lb in lab])
        if cmask.sum() == 0:
            continue
        y = np.array([cidx[lb] for lb in lab[cmask]])
        n_cls = len(classes)
        t = t_all[tmask]
        z = z_all[cmask]
        clusters = _kmeans(x_pre[cmask], n_cls, seed) if cluster and n_cls > 1 else None
        obs = score_level(z, t, text_cls, y, n_cls, clusters)

        null_rot = [score_level(zr[cmask], t, text_cls, y, n_cls, clusters) for zr in z_rot]
        null_shuf = [score_level(z, t, rng.permutation(text_cls), y, n_cls, clusters) for _ in range(n_null)]

        counts = np.bincount(y, minlength=n_cls)
        m = {
            **obs,
            "chance": 1.0 / n_cls,
            "chance_top3": min(3, n_cls) / n_cls,
            "majority": float(counts.max() / counts.sum()),
            "n_clips": int(cmask.sum()),
            "n_clips_unscored": int((~cmask).sum()),
            "n_classes": n_cls,
            "n_texts": int(tmask.sum()),
            "n_null": n_null,
        }
        if clusters is not None:
            m["cluster_oracle_acc"] = _contingency_acc(clusters, y)
        for key in obs:
            m[f"p_{key}" if key != "acc" else "p_value"] = _p_value(obs[key], [n[key] for n in null_rot])
            m[f"p_shuffled_{key}"] = _p_value(obs[key], [n[key] for n in null_shuf])
        pred = _class_scores(z @ t.T, text_cls, n_cls)[0].argmax(1)
        m["per_class_acc"] = {c: float((pred[y == i] == i).mean()) for i, c in enumerate(classes) if (y == i).any()}
        m["gate"] = bool(m["acc"] > m["chance"] and m["p_value"] < 0.05 and m["p_shuffled_acc"] < 0.05)
        metrics[level] = m
        for name, null in (("random_rotation", null_rot), ("shuffled_text", null_shuf)):
            baselines[name][level] = {
                key: {"mean": float(np.mean(v)), "std": float(np.std(v)), "q95": float(np.quantile(v, 0.95))}
                for key in obs
                for v in [[n[key] for n in null]]
            }
    return metrics, baselines


def accuracy_per_weight(mapper, weights: list, X_eval, Y_text, texts, clip_labels) -> dict[str, list[float]]:
    """``acc`` per level for each weight matrix in ``weights`` (same preprocessing as ``mapper``); no nulls."""
    from dataclasses import replace

    t_all = mapper.transform_text(Y_text)
    out: dict[str, list[float]] = {}
    for w in weights:
        z_all = replace(mapper, weight=np.asarray(w, dtype=np.float32)).transform(X_eval)
        for level in levels_to_score(texts, clip_labels):
            tmask = (texts["label_level"].astype(str) == level).to_numpy()
            tlab = texts["label"].astype(str).to_numpy()[tmask]
            cidx = {c: i for i, c in enumerate(sorted(set(tlab)))}
            lab = np.asarray(clip_labels[level]).astype(str)
            cmask = np.array([lb in cidx for lb in lab])
            if not cmask.any():
                continue
            y = np.array([cidx[lb] for lb in lab[cmask]])
            mx, _ = _class_scores(z_all[cmask] @ t_all[tmask].T, np.array([cidx[c] for c in tlab]), len(cidx))
            out.setdefault(level, []).append(_topk_acc(mx, y, 1))
    return out


def gate_over_seeds(results: list[dict], min_seeds: int = 3) -> dict[str, bool]:
    """Decision 7: per level, the single-run gate holds in every run and there are >= ``min_seeds`` seeds."""
    levels = set().union(*(r["metrics"] for r in results)) if results else set()
    out = {}
    for lv in levels:
        runs = [r for r in results if lv in r["metrics"]]
        seeds = {r["seed"] for r in runs}
        out[lv] = len(seeds) >= min_seeds and all(r["metrics"][lv]["gate"] for r in runs)
    return out


def top_k_texts(z: np.ndarray, t: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Indices [n, k] and cosine scores [n, k] of the k nearest texts for each mapped clip."""
    sim = z @ t.T
    k = min(k, t.shape[0])
    idx = np.argsort(-sim, axis=1)[:, :k]
    return idx, np.take_along_axis(sim, idx, 1)
