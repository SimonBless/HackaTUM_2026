"""Alignment methods behind one API: ``fit(method, X_audio, Y_text, seed, **params) -> Mapper``.

``fit`` receives **plain arrays only** (no manifest, no label columns), so alignment code cannot read labels.
The only exceptions are the oracle methods, whose supervision is passed in explicitly by the caller:

| method               | supervision                                                                  |
|----------------------|------------------------------------------------------------------------------|
| ``random_rotation``  | none (null / floor)                                                          |
| ``geowarp``          | none: k-means + QAP init, Wasserstein-Procrustes refinement (unpaired_rosetta)|
| ``cluster_qap``      | none: k-means on the audio with K = m x C clusters (C = number of text points,|
|                      | one per class), clusters matched to the text points by centred-kernel         |
|                      | agreement (exhaustive / MPOpt / GW), then Procrustes on the matched clusters  |
| ``procrustes_fewpair``| ORACLE: ``pairs=(Xp, Yp)``, k anchor clips per class (built by the caller)  |
| ``procrustes_full``  | ORACLE: ``pairs=(Xp, Yp)`` for every fit clip (linear ceiling)               |
| ``centroid_qap``     | ORACLE: X/Y are *class centroids* built from labels; the matching itself only |
|                      | sees geometry (QAP on centred kernels, as in GeoWarP's init), then Procrustes |

Optional, explicit extras (all arrays, never label columns):

- ``anchors=(Xa, Ya)`` for ``geowarp`` / ``cluster_qap``: ORACLE. A few known audio <-> text pairs (the caller
  builds them, e.g. class centroid <-> class text mean of k known classes). GeoWarP uses them as Rosetta's known
  pairs; ``cluster_qap`` adds them to the matching objective (linear term of the jointly centred kernels, Lemma 3
  of the paper) and to every Procrustes step.
- ``text_groups`` (int array, one id per text row): which texts describe the same class. Text-side information
  only; used by ``self_train`` to treat a class's texts as one target.
- ``self_train=R`` (any method): R rounds of (assign every clip to its nearest class text -> keep the most
  confident fraction ``self_train_frac`` -> re-solve Procrustes). The weight after every round is kept in
  ``Mapper.rounds`` so the caller can score each round.

Preprocessing (follows Rosetta, ``embeddings.load_rows`` + ``WassersteinProcrustes._fit``):

1. L2-normalise every row (Rosetta does this on load).
2. Optional PCA, fitted on each side separately (never jointly: that would need pairs):
   - ``pca_dim=d`` reduces both sides to ``min(d, n-1, dim)`` each; ``pca_dim_x`` / ``pca_dim_y`` set one side;
   - ``remove_top=k`` (or ``remove_top_x`` / ``remove_top_y``): all-but-the-top, drop the k leading principal
     directions of each side (the "common" directions that dominate cosine similarity);
   - ``whiten=True`` (or ``"x"`` / ``"y"``): divide the kept components by their standard deviation. With
     whitening on both sides *any* linear relation between the spaces becomes a rotation. Whitening a handful of
     points (e.g. C class means) makes them a regular simplex and destroys their geometry: whiten the text side
     only when there are clearly more texts than kept dimensions;
   - if the audio is wider than the text (``d_X > d_Y``) the audio is PCA-reduced to ``d_Y`` automatically,
     because the paper's map is a semi-orthogonal ``W in St(d_X, d_Y)`` that needs ``d_X <= d_Y``.
     Audio 768/1024-d into Qwen3 1024-4096-d text needs nothing.
3. Subtract each side's own training mean and L2-normalise again (``center_and_normalize``).

The map is ``W [d_X, d_Y]`` with ``W W^T = I``; ``Mapper.transform`` maps audio into the centred, normalised text
coordinates and ``Mapper.transform_text`` puts texts into the same coordinates, so cosine = inner product.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

METHODS = ("random_rotation", "geowarp", "procrustes_fewpair", "procrustes_full", "centroid_qap", "cluster_qap",
           "identity", "pivot", "pseudo_procrustes")
# label-free bridge methods (see ``fit_identity`` / ``fit_pivot`` / ``pseudo_procrustes``): no task-specific
# audio-text pairs, only a general-purpose audio-text model (e.g. CLAP) as a bridge
BRIDGE_METHODS = ("identity", "pivot", "pseudo_procrustes")
PAIRED_METHODS = ("procrustes_fewpair", "procrustes_full")
ANCHOR_METHODS = ("geowarp", "cluster_qap")  # accept ``anchors=(Xa, Ya)``; the run is then an oracle run
ORACLE_METHODS = ("procrustes_fewpair", "procrustes_full", "centroid_qap")

NORM_FLOOR = 1e-10


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), NORM_FLOOR)


def polar(m: np.ndarray) -> np.ndarray:
    """Semi-orthogonal polar factor ``U V^T`` of ``m = U S V^T`` (orthogonal Procrustes solution)."""
    u, _, vt = np.linalg.svd(m.astype(np.float64), full_matrices=False)
    return (u @ vt).astype(np.float32)


def random_semi_orthogonal(d_x: int, d_y: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-random ``W [d_x, d_y]`` with orthonormal rows (``d_x <= d_y``; orthonormal columns if ``d_x > d_y``)."""
    if d_x > d_y:
        return random_semi_orthogonal(d_y, d_x, rng).T.copy()
    g = rng.standard_normal((d_y, d_x))
    q, r = np.linalg.qr(g)
    q = q * np.sign(np.diag(r))[None, :]
    return q.T.astype(np.float32)


@dataclass
class Projection:
    """L2 normalise rows, then (optionally) all-but-the-top / PCA / whitening, fitted on this side only.

    Order: subtract ``mean`` -> remove the ``removed`` top principal directions -> project on ``components`` ->
    divide by ``scale`` (whitening). All fields ``None`` = only the row normalisation.
    """

    mean: np.ndarray | None = None  # [d] PCA mean
    components: np.ndarray | None = None  # [k, d]
    scale: np.ndarray | None = None  # [k] std along each kept component (whitening)
    removed: np.ndarray | None = None  # [r, d] top principal directions taken out (all-but-the-top)

    @classmethod
    def fit(cls, x: np.ndarray, dim: int | None, whiten: bool = False, remove_top: int = 0) -> Projection:
        x = l2(x)
        remove_top = int(remove_top or 0)
        no_pca = dim is None or dim >= x.shape[1]
        if no_pca and not whiten and not remove_top:
            return cls()
        mean = x.mean(0)
        _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
        rank = max(1, int((s > 1e-6 * s[0]).sum()))  # <= n - 1 after centring
        remove_top = min(remove_top, rank - 1)
        removed = vt[:remove_top].astype(np.float32) if remove_top else None
        if no_pca and not whiten:  # all-but-the-top only: stay in the original coordinates
            return cls(mean.astype(np.float32), None, None, removed)
        keep = rank - remove_top if no_pca else max(1, min(dim, x.shape[0] - 1, rank - remove_top))
        sl = slice(remove_top, remove_top + keep)
        scale = (s[sl] / np.sqrt(max(x.shape[0] - 1, 1))).astype(np.float32) if whiten else None
        return cls(mean.astype(np.float32), vt[sl].astype(np.float32), scale, None)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = l2(np.asarray(x, dtype=np.float32))
        if self.mean is not None:
            x = x - self.mean
        if self.removed is not None:
            x = x - (x @ self.removed.T) @ self.removed
        if self.components is not None:
            x = x @ self.components.T
        if self.scale is not None:
            x = x / self.scale
        return x

    @property
    def out_dim(self) -> int | None:
        return None if self.components is None else self.components.shape[0]


def center_and_normalize(x: np.ndarray, mean: np.ndarray) -> np.ndarray:
    return l2(x - mean)


@dataclass
class Mapper:
    method: str
    proj_x: Projection
    proj_y: Projection
    mean_x: np.ndarray  # [d_X] training mean after projection
    mean_y: np.ndarray  # [d_Y]
    weight: np.ndarray  # [d_X, d_Y]
    info: dict = field(default_factory=dict)
    rounds: list = field(default_factory=list)  # self_train: weight before round 1, after round 1, ...

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Audio -> centred, normalised text coordinates."""
        return center_and_normalize(self.proj_x(x), self.mean_x) @ self.weight

    def transform_text(self, y: np.ndarray) -> np.ndarray:
        """Text -> the same coordinates (no map, only Rosetta's preprocessing)."""
        return center_and_normalize(self.proj_y(y), self.mean_y)

    def preprocess_audio(self, x: np.ndarray) -> np.ndarray:
        """Audio in its own centred, normalised coordinates (before ``W``)."""
        return center_and_normalize(self.proj_x(x), self.mean_x)

    def with_random_weight(self, seed: int) -> Mapper:
        """Same preprocessing, Haar-random ``W``: the random-rotation null for this exact pipeline."""
        rng = np.random.default_rng(seed)
        w = random_semi_orthogonal(*self.weight.shape, rng)
        return replace(self, method="random_rotation", weight=w, info={"seed": seed}, rounds=[])


@dataclass
class PivotMapper(Mapper):
    """Audio A -> pivot audio space P (affine, fitted on row-aligned A/P embeddings of the same clips) and texts in
    P's own text space (optionally fused with a second text encoder mapped into it).

    ``transform``: ``l2(xc @ W + bias)`` with ``xc`` the centred, normalised (optionally PCA / whitened) A embedding,
    i.e. a prediction of the clip's raw (L2-normalised) P embedding; with ``center_out`` the mapped audio and the
    texts are each centred at their own mean (modality-gap correction) and renormalised. ``identity`` is the
    special case ``W = I``, ``bias = 0`` (A is already P).

    ``text_split = d``: text rows are ``[P text (d) | second text encoder]``; the second part goes through the
    affine ``text_map = (mean, W_t, bias_t)`` into P's text space, and ``text_mode`` picks ``p`` (P text only),
    ``mapped`` (mapped second encoder only) or ``ensemble`` (``l2((1 - text_mix) p + text_mix mapped)``).
    """

    bias: np.ndarray | None = None
    center_out: bool = False
    fit_xc: np.ndarray | None = None  # (sub-sample of) the centred fit audio: recomputes the output mean of nulls
    out_mean_x: np.ndarray | None = None
    out_mean_y: np.ndarray | None = None
    text_split: int | None = None
    text_map: tuple | None = None
    text_mode: str = "p"
    text_mix: float = 0.5

    def _raw(self, xc: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        z = xc @ (self.weight if weight is None else weight)
        return l2(z + self.bias if self.bias is not None else z)

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = self._raw(center_and_normalize(self.proj_x(x), self.mean_x))
        return l2(z - self.out_mean_x) if self.center_out else z

    def _text_raw(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float32)
        if self.text_split is None:
            return l2(y)
        p = l2(y[:, : self.text_split])
        mean, wt, bt = self.text_map
        mapped = l2((l2(y[:, self.text_split:]) - mean) @ wt + bt)
        if self.text_mode == "p":
            return p
        if self.text_mode == "mapped":
            return mapped
        return l2((1.0 - self.text_mix) * p + self.text_mix * mapped)

    def transform_text(self, y: np.ndarray) -> np.ndarray:
        t = self._text_raw(y)
        return l2(t - self.out_mean_y) if self.center_out else t

    def with_random_weight(self, seed: int) -> Mapper:
        """Haar-random (semi-)orthogonal map scaled to the Frobenius norm of the fitted one, same bias and
        preprocessing; the output mean (``center_out``) is recomputed for the random map."""
        rng = np.random.default_rng(seed)
        w = random_semi_orthogonal(*self.weight.shape, rng)
        w = w * (np.linalg.norm(self.weight) / max(np.linalg.norm(w), NORM_FLOOR))
        new = replace(self, method="random_rotation", weight=w.astype(np.float32), info={"seed": seed}, rounds=[])
        if self.center_out and self.fit_xc is not None:
            new.out_mean_x = new._raw(self.fit_xc).mean(0)
        return new


def _check_numeric(name: str, a) -> None:
    if not isinstance(a, np.ndarray) or a.ndim != 2 or not np.issubdtype(a.dtype, np.number):
        raise TypeError(f"{name} must be a 2-D numeric np.ndarray (labels never enter fit), got "
                        f"{type(a).__name__} {getattr(a, 'dtype', '')}")


def _side(option, side: str) -> bool:
    """``whiten``-style switch: True / "both" = both sides, "x" = audio only, "y" = text only."""
    if isinstance(option, str):
        if option not in ("both", "x", "y", "none"):
            raise ValueError(f"expected one of true/false/'both'/'x'/'y', got {option!r}")
        return option in ("both", side)
    return bool(option)


def _prepare(x: np.ndarray, y: np.ndarray, pca_dim: int | None, pca_dim_x: int | None = None,
             pca_dim_y: int | None = None, whiten=False, remove_top: int = 0, remove_top_x: int | None = None,
             remove_top_y: int | None = None):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    top_x = remove_top if remove_top_x is None else remove_top_x
    top_y = remove_top if remove_top_y is None else remove_top_y
    proj_y = Projection.fit(y, pca_dim_y or pca_dim, _side(whiten, "y"), top_y)
    yp = proj_y(y)
    dim_x = pca_dim_x or pca_dim
    if (dim_x or x.shape[1]) > yp.shape[1]:
        dim_x = yp.shape[1]  # need d_X <= d_Y for W in St(d_X, d_Y)
    proj_x = Projection.fit(x, dim_x, _side(whiten, "x"), top_x)
    xp = proj_x(x)
    if xp.shape[1] > yp.shape[1]:  # e.g. whitened text of rank n_texts - 1
        proj_x = Projection.fit(x, yp.shape[1], _side(whiten, "x"), top_x)
        xp = proj_x(x)
    return proj_x, proj_y, xp, yp


def fit(
    method: str,
    X_audio: np.ndarray,
    Y_text: np.ndarray,
    seed: int = 0,
    *,
    pairs: tuple[np.ndarray, np.ndarray] | None = None,
    anchors: tuple[np.ndarray, np.ndarray] | None = None,
    text_groups: np.ndarray | None = None,
    bridge: tuple[np.ndarray, np.ndarray] | None = None,
    text_bridge: tuple[np.ndarray, np.ndarray] | None = None,
    zs_scores: np.ndarray | None = None,
    zs_groups: np.ndarray | None = None,
    pca_dim: int | None = None,
    pca_dim_x: int | None = None,
    pca_dim_y: int | None = None,
    whiten: bool | str = False,
    remove_top: int = 0,
    remove_top_x: int | None = None,
    remove_top_y: int | None = None,
    self_train: int = 0,
    self_train_frac: float = 0.5,
    self_train_assign: str = "nearest",
    self_train_per_class: bool = True,
    **params,
) -> Mapper:
    """Fit an audio -> text map. ``X_audio [n, d_a]`` and ``Y_text [m, d_t]`` are unordered, unpaired sets.

    ``pairs`` (row-aligned ``(Xp [p, d_a], Yp [p, d_t])``) is accepted only by the oracle methods in
    ``PAIRED_METHODS``; ``anchors`` (same format, a handful of known pairs) only by ``ANCHOR_METHODS``.
    ``params`` are method hyperparameters (e.g. ``num_clusters`` for geowarp).

    Bridge methods (label-free; the bridge is a general-purpose audio-text model P such as CLAP):

    - ``identity``: ``X_audio`` and ``Y_text`` already share a space (P audio x P text): zero-shot baseline.
    - ``pivot``: ``bridge=(Xa, Xp)`` = the same clips through A and through P's audio tower (row-aligned, no
      labels). Learns A -> P (``pivot_map``), texts are P's text tower. ``text_bridge=(Q, Pt)`` = the same strings
      through a second text encoder and P's text tower; then ``Y_text`` rows are ``[P text | second encoder]``.
    - ``pseudo_procrustes``: ``zs_scores [n, G]`` = P's zero-shot class scores of every ``X_audio`` row (built by
      the caller from P audio x P text, no labels), ``zs_groups [G]`` = the ``text_groups`` id of each score
      column. The most confident clips get their zero-shot class; Procrustes A -> ``Y_text`` on (clip, class
      mean text) pairs, then optional ``self_train`` rounds.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    # label firewall: only numeric arrays get in (no DataFrames / string label arrays / dicts)
    for name, a in [("X_audio", X_audio), ("Y_text", Y_text),
                    *([("pairs[0]", pairs[0]), ("pairs[1]", pairs[1])] if pairs is not None else []),
                    *([("anchors[0]", anchors[0]), ("anchors[1]", anchors[1])] if anchors is not None else []),
                    *([("bridge[0]", bridge[0]), ("bridge[1]", bridge[1])] if bridge is not None else []),
                    *([("text_bridge[0]", text_bridge[0]), ("text_bridge[1]", text_bridge[1])]
                      if text_bridge is not None else []),
                    *([("zs_scores", zs_scores)] if zs_scores is not None else [])]:
        _check_numeric(name, a)
    if bridge is not None and method != "pivot":
        raise ValueError("only pivot takes bridge=(Xa, Xp)")
    if text_bridge is not None and method != "pivot":
        raise ValueError("only pivot takes text_bridge=(Q, Pt)")
    if (zs_scores is not None) != (method == "pseudo_procrustes"):
        raise ValueError("pseudo_procrustes needs zs_scores (and only it takes them)")
    for k, v in params.items():
        if isinstance(v, (np.ndarray, list, tuple, dict)) or hasattr(v, "columns"):
            raise TypeError(f"param {k!r} must be a scalar hyperparameter, got {type(v).__name__}")
    if pairs is not None and method not in PAIRED_METHODS:
        raise ValueError(f"{method} is unpaired and must not receive pairs")
    if pairs is None and method in PAIRED_METHODS:
        raise ValueError(f"{method} needs pairs=(Xp, Yp)")
    if anchors is not None and method not in ANCHOR_METHODS:
        raise ValueError(f"{method} does not take anchors (only {ANCHOR_METHODS})")
    if text_groups is not None:
        if (not isinstance(text_groups, np.ndarray) or text_groups.ndim != 1
                or not np.issubdtype(text_groups.dtype, np.integer) or len(text_groups) != len(Y_text)):
            raise TypeError("text_groups must be a 1-D integer np.ndarray with one id per text row")
    if method in ("identity", "pivot"):
        if self_train:
            raise ValueError(f"{method} does not support self_train")
        return _fit_bridge(method, X_audio, Y_text, seed, bridge, text_bridge, pca_dim or pca_dim_x, whiten,
                           remove_top_x if remove_top_x is not None else remove_top, **params)
    proj_x, proj_y, xp, yp = _prepare(X_audio, Y_text, pca_dim, pca_dim_x, pca_dim_y, whiten, remove_top,
                                      remove_top_x, remove_top_y)
    mean_x, mean_y = xp.mean(0), yp.mean(0)
    xc, yc = center_and_normalize(xp, mean_x), center_and_normalize(yp, mean_y)
    info: dict = {"seed": seed, "d_x": int(xc.shape[1]), "d_y": int(yc.shape[1]), "pca_dim": pca_dim}
    for key, val in (("pca_dim_x", pca_dim_x), ("pca_dim_y", pca_dim_y), ("whiten", whiten),
                     ("remove_top", remove_top), ("remove_top_x", remove_top_x), ("remove_top_y", remove_top_y)):
        if val:
            info[key] = val
    known = None  # known pairs in the centred coordinates: (px, py), kept in every self-training Procrustes
    if anchors is not None:
        known = (center_and_normalize(proj_x(anchors[0]), mean_x), center_and_normalize(proj_y(anchors[1]), mean_y))
        info["n_anchors"] = int(known[0].shape[0])

    if method == "random_rotation":
        w = random_semi_orthogonal(xc.shape[1], yc.shape[1], np.random.default_rng(seed))
    elif method == "geowarp":
        w, mean_x, mean_y, extra = _geowarp(xp, yp, seed, anchors, (proj_x, proj_y), **params)
        info.update(extra)
    elif method == "cluster_qap":
        w, extra = _cluster_qap(xc, yc, seed, known, **params)
        info.update(extra)
    elif method in PAIRED_METHODS:
        px = center_and_normalize(proj_x(pairs[0]), mean_x)
        py = center_and_normalize(proj_y(pairs[1]), mean_y)
        known = (px, py)
        info["n_pairs"] = int(px.shape[0])
        if params.pop("refine", False):  # GeoWarP with the known pairs (Rosetta's few-pair mode)
            w, mean_x, mean_y, extra = _geowarp(xp, yp, seed, pairs, (proj_x, proj_y), **params)
            info.update(extra, refine=True)
        else:
            w = polar(px.T @ py)
    elif method == "centroid_qap":
        perm, solver = _match_centroids(xc, yc, seed, **params)
        w = polar(xc.T @ yc[perm])
        info.update(permutation=perm.tolist(), solver=solver, oracle="class centroids built from labels")
    elif method == "pseudo_procrustes":
        if text_groups is None or zs_groups is None:
            raise ValueError("pseudo_procrustes needs text_groups and zs_groups")
        if zs_scores.shape != (xc.shape[0], len(zs_groups)):
            raise ValueError(f"zs_scores must be [n_audio, len(zs_groups)], got {zs_scores.shape}")
        w, extra = _pseudo_procrustes(xc, yc, zs_scores, np.asarray(zs_groups, dtype=np.int64), text_groups,
                                      **params)
        info.update(extra)
    else:  # pragma: no cover
        raise AssertionError(method)
    rounds: list = []
    if self_train:
        rounds, stats = _self_train(xc, yc, np.asarray(w, dtype=np.float32), text_groups, int(self_train),
                                    float(self_train_frac), self_train_assign, bool(self_train_per_class), known)
        w = rounds[-1]
        info.update(self_train=int(self_train), self_train_frac=float(self_train_frac),
                    self_train_assign=self_train_assign, self_train_rounds=stats)
    return Mapper(method, proj_x, proj_y, mean_x.astype(np.float32), mean_y.astype(np.float32),
                  np.asarray(w, dtype=np.float32), info, rounds)


# ------------------------------------------------------------------ bridge methods (identity / pivot / pseudo)

RIDGE_ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def _ridge_solve(x: np.ndarray, y: np.ndarray, alphas) -> list[np.ndarray]:
    """Ridge weights ``(x^T x + a I)^-1 x^T y`` for every ``a`` in ``alphas`` from one SVD of ``x``."""
    u, s, vt = np.linalg.svd(x.astype(np.float64), full_matrices=False)
    uty = u.T @ y.astype(np.float64)
    return [(vt.T * (s / (s**2 + a))) @ uty for a in alphas]


def ridge_cv(x: np.ndarray, y: np.ndarray, alpha="cv", folds: int = 5, seed: int = 0):
    """Ridge ``x -> y`` (both already centred). ``alpha="cv"``: k-fold choice from ``RIDGE_ALPHAS`` by the mean
    cosine between predicted and true rows (rows of ``y`` re-centred by nothing: cosine of the centred rows).
    Label-free: only the row-aligned bridge pairs are used. Returns ``(W, alpha, cv_cosines)``."""
    if alpha != "cv":
        return _ridge_solve(x, y, [float(alpha)])[0], float(alpha), None
    n = x.shape[0]
    idx = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(idx, max(2, min(folds, n)))
    score = np.zeros(len(RIDGE_ALPHAS))
    for p in parts:
        tr = np.setdiff1d(idx, p)
        for i, w in enumerate(_ridge_solve(x[tr], y[tr], RIDGE_ALPHAS)):
            score[i] += (l2(x[p] @ w) * l2(y[p])).sum()
    score /= n
    best = int(score.argmax())
    return (_ridge_solve(x, y, [RIDGE_ALPHAS[best]])[0], RIDGE_ALPHAS[best],
            {str(a): float(s) for a, s in zip(RIDGE_ALPHAS, score)})


def _inv_sqrt(c: np.ndarray, power: float = -0.5) -> np.ndarray:
    ev, evec = np.linalg.eigh(c)
    ev = np.maximum(ev, 1e-12)
    return (evec * ev**power) @ evec.T


def _cca_map(x: np.ndarray, y: np.ndarray, dim: int, reg: float) -> np.ndarray:
    """Rank-``dim`` CCA regression ``x -> y`` (both centred): ``Cxx^-1/2 U_k S_k V_k^T Cyy^1/2`` with
    ``U S V^T = svd(Cxx^-1/2 Cxy Cyy^-1/2)``; ``reg`` is added to both covariances relative to their mean
    eigenvalue. Full rank = ordinary least squares."""
    n = x.shape[0]
    x, y = x.astype(np.float64), y.astype(np.float64)
    cxx, cyy, cxy = x.T @ x / n, y.T @ y / n, x.T @ y / n
    cxx += reg * np.trace(cxx) / len(cxx) * np.eye(len(cxx))
    cyy += reg * np.trace(cyy) / len(cyy) * np.eye(len(cyy))
    kx, ky = _inv_sqrt(cxx), _inv_sqrt(cyy)
    u, s, vt = np.linalg.svd(kx @ cxy @ ky, full_matrices=False)
    k = max(1, min(int(dim), len(s)))
    return kx @ (u[:, :k] * s[:k]) @ vt[:k] @ _inv_sqrt(cyy, 0.5), s[:k]


def _affine_map(xc: np.ndarray, pc: np.ndarray, kind: str, seed: int, ridge_alpha="cv", cca_dim: int = 64,
                cca_reg: float = 1e-3) -> tuple[np.ndarray, dict]:
    """Linear map of the centred source rows ``xc`` onto the centred target rows ``pc`` (row-aligned)."""
    info: dict = {"pivot_map": kind}
    if kind == "procrustes":  # orthogonal Procrustes with one global scale (needs d_x <= d_p)
        m = xc.T.astype(np.float64) @ pc.astype(np.float64)
        s = np.linalg.svd(m, compute_uv=False)
        w = polar(m).astype(np.float64) * (s.sum() / max((xc.astype(np.float64) ** 2).sum(), NORM_FLOOR))
    elif kind == "ridge":
        w, alpha, cv = ridge_cv(xc, pc, ridge_alpha, seed=seed)
        info.update(ridge_alpha=alpha, **({"ridge_cv": cv} if cv else {}))
    elif kind == "cca":
        w, corr = _cca_map(xc, pc, cca_dim, cca_reg)
        info.update(cca_dim=int(len(corr)), cca_reg=float(cca_reg), cca_top_corr=[float(c) for c in corr[:5]])
    else:
        raise ValueError(f"pivot_map must be procrustes, ridge or cca, got {kind!r}")
    pred = l2(xc @ w)
    info["bridge_cos"] = float((pred * l2(pc)).sum(1).mean())  # in-sample fit of the bridge (centred cosine)
    return w.astype(np.float32), info


def _cached_ridge(x: np.ndarray, y: np.ndarray, alpha, cache_dir) -> tuple[np.ndarray, float]:
    """``ridge_cv(x, y, alpha)`` (fold seed 0), memoised on disk by a hash of the inputs when ``cache_dir`` is set."""
    if not cache_dir:
        w, a, _ = ridge_cv(x, y, alpha, seed=0)
        return w, a
    import hashlib
    from pathlib import Path

    h = hashlib.sha1()
    for arr in (x, y):
        h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        h.update(str(arr.shape).encode())
    h.update(str(alpha).encode())
    f = Path(cache_dir) / f"ridge_{h.hexdigest()[:16]}.npz"
    if f.exists():
        z = np.load(f)
        return z["w"], float(z["alpha"])
    w, a, _ = ridge_cv(x, y, alpha, seed=0)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{np.random.default_rng().integers(1 << 30)}.tmp.npz")
    np.savez(tmp, w=w.astype(np.float32), alpha=a)
    tmp.replace(f)  # atomic: parallel jobs may race on the same corpus
    return w.astype(np.float32), float(a)


def _fit_bridge(method, X_audio, Y_text, seed, bridge, text_bridge, pca_dim=None, whiten=False, remove_top=0,
                pivot_map="ridge", ridge_alpha="cv", cca_dim=64, cca_reg=1e-3, center=True,
                text_mode="ensemble", text_mix=0.5, text_ridge_alpha="cv", max_fit_rows=4000,
                text_map_cache=None):
    """``identity`` and ``pivot`` (see ``PivotMapper``). ``text_map_cache``: directory memoising the text<->text
    ridge (it depends only on the string corpus, not on the audio encoder)."""
    x = np.asarray(X_audio, dtype=np.float32)
    y = np.asarray(Y_text, dtype=np.float32)
    info: dict = {"seed": seed, "center": bool(center)}
    if method == "identity":
        if bridge is not None or text_bridge is not None:
            raise ValueError("identity takes no bridge")
        if x.shape[1] != y.shape[1]:
            raise ValueError(f"identity needs audio and text in one space, got d={x.shape[1]} vs {y.shape[1]}")
        d = x.shape[1]
        proj_x, mean_x, w, bias = Projection(), np.zeros(d, np.float32), np.eye(d, dtype=np.float32), None
        xc = l2(x)
        split = text_map = None
    else:
        if bridge is None:
            raise ValueError("pivot needs bridge=(Xa, Xp): the same clips through A and through P's audio tower")
        xa, xp_ = np.asarray(bridge[0], np.float32), np.asarray(bridge[1], np.float32)
        if len(xa) != len(xp_):
            raise ValueError("bridge rows must be aligned (same clips)")
        d_p = xp_.shape[1]
        dim = pca_dim
        if pivot_map == "procrustes" and (dim or xa.shape[1]) > d_p:
            dim = d_p
        proj_x = Projection.fit(np.concatenate([x, xa]) if x is not xa else x, dim, _side(whiten, "x"),
                                int(remove_top or 0))
        mean_x = proj_x(x).mean(0)
        xac = center_and_normalize(proj_x(xa), mean_x)
        tp = l2(xp_)
        bias = tp.mean(0).astype(np.float32)
        w, extra = _affine_map(xac, tp - bias, pivot_map, seed, ridge_alpha, cca_dim, cca_reg)
        info.update(extra, n_bridge=int(len(xa)), d_x=int(xac.shape[1]), d_p=int(d_p))
        for key, val in (("pca_dim", pca_dim), ("whiten", whiten), ("remove_top", remove_top)):
            if val:
                info[key] = val
        xc = center_and_normalize(proj_x(x), mean_x)
        split = text_map = None
        if text_bridge is not None:
            q, pt = np.asarray(text_bridge[0], np.float32), np.asarray(text_bridge[1], np.float32)
            split = pt.shape[1]
            if y.shape[1] <= split:
                raise ValueError("with text_bridge, Y_text rows must be [P text | second text encoder]")
            if text_mode not in ("p", "mapped", "ensemble"):
                raise ValueError("text_mode must be p, mapped or ensemble")
            qn, pn = l2(q), l2(pt)
            mq, mp = qn.mean(0), pn.mean(0)
            wt, alpha = _cached_ridge(qn - mq, pn - mp, text_ridge_alpha, text_map_cache)
            text_map = (mq.astype(np.float32), wt.astype(np.float32), mp.astype(np.float32))
            pred = l2((qn - mq) @ wt + mp)
            info.update(text_pivot=True, text_mode=text_mode, text_mix=float(text_mix), n_text_bridge=int(len(q)),
                        text_ridge_alpha=alpha, text_bridge_cos=float((pred * pn).sum(1).mean()))
        elif y.shape[1] != d_p:
            raise ValueError(f"pivot scores in P's text space: text dim {y.shape[1]} != P dim {d_p}")
    rng = np.random.default_rng(seed)
    fit_xc = xc if len(xc) <= max_fit_rows else xc[rng.choice(len(xc), max_fit_rows, replace=False)]
    mapper = PivotMapper(method, proj_x, Projection(), mean_x.astype(np.float32),
                         np.zeros(1, np.float32), w, info, [], bias=bias, center_out=bool(center),
                         fit_xc=fit_xc.astype(np.float32), text_split=split, text_map=text_map,
                         text_mode=text_mode if split else "p", text_mix=float(text_mix))
    if center:
        mapper.out_mean_x = mapper._raw(fit_xc).mean(0)
        mapper.out_mean_y = mapper._text_raw(y).mean(0)
    return mapper


def _pseudo_procrustes(xc, yc, zs_scores, zs_groups, text_groups, pseudo_frac=0.3, pseudo_per_class=True,
                       pseudo_assign="nearest", pseudo_min_per_class=1):
    """Zero-shot pseudo-labels -> Procrustes on (clip, pseudo-class mean text) pairs.

    ``zs_scores [n, G]``: the bridge model's class scores per clip (columns = text groups ``zs_groups``). The
    assignment is the argmax (``pseudo_assign="balanced"``: after Sinkhorn balancing, ``sinkhorn_assign``);
    confidence = margin between the best and second-best class. Kept: the ``pseudo_frac`` most confident clips,
    within every predicted class with ``pseudo_per_class`` (no class is starved), else globally."""
    s = np.asarray(zs_scores, dtype=np.float64)
    if pseudo_assign == "balanced":
        s = sinkhorn_assign(s)
    elif pseudo_assign != "nearest":
        raise ValueError("pseudo_assign must be nearest or balanced")
    pred = s.argmax(1)
    part = np.partition(s, -2, axis=1) if s.shape[1] > 1 else np.c_[s, s]
    conf = part[:, -1] - part[:, -2]
    keep = np.zeros(len(pred), dtype=bool)
    if pseudo_per_class:
        for c in np.unique(pred):
            idx = np.flatnonzero(pred == c)
            k = max(int(pseudo_min_per_class), int(round(float(pseudo_frac) * len(idx))))
            keep[idx[np.argsort(-conf[idx])[:k]]] = True
    else:
        keep[np.argsort(-conf)[: max(1, int(round(float(pseudo_frac) * len(pred))))]] = True
    groups = np.unique(text_groups)
    tg = _class_targets(yc, text_groups)
    rows = np.searchsorted(groups, zs_groups[pred[keep]])
    w = polar(xc[keep].T @ tg[rows])
    pseudo = np.where(keep, pred, -1)
    info = {"pseudo_frac": float(pseudo_frac), "pseudo_per_class": bool(pseudo_per_class),
            "pseudo_assign": pseudo_assign, "n_pseudo": int(keep.sum()),
            "pseudo_classes_used": int(len(np.unique(pred[keep]))),
            "pseudo_mean_margin": float(conf[keep].mean()),
            # zero-shot assignment of every clip (column index into zs_groups) and the kept mask: the caller scores
            # the bridge's pseudo-label accuracy with labels (scoring only)
            "zs_assign": pred.tolist(), "pseudo_keep": keep.tolist()}
    return w, info


# ------------------------------------------------------------------ label-free model selection

def unsupervised_objectives(za: np.ndarray, zt: np.ndarray, groups: np.ndarray | None = None, k: int = 10,
                            max_n: int = 1500, seed: int = 0) -> dict:
    """Label-free fit of mapped audio ``za [n, d]`` to texts ``zt [m, d]`` (both in the scoring coordinates).

    - ``mean_nn``: mean cosine of a clip to its nearest text;
    - ``mutual_knn``: share of text->clip k-NN edges that are reciprocated (the text is among the clip's k nearest
      texts);
    - ``ot_cost``: exact OT cost (1 - cosine) between the clips and the texts, uniform masses (lower = better);
    - ``gw_cost``: square-loss Gromov-Wasserstein cost of that OT plan between the two linear kernels (lower =
      better; uses the map only through the plan);
    - ``group_entropy``: normalised entropy of the nearest-text-group histogram (``groups`` = text-side class ids):
      1 = clips spread evenly over the classes, 0 = all clips go to one class.
    """
    import ot

    rng = np.random.default_rng(seed)
    za = l2(np.asarray(za, np.float64))
    zt = l2(np.asarray(zt, np.float64))
    if len(za) > max_n:
        za = za[rng.choice(len(za), max_n, replace=False)]
    n, m = len(za), len(zt)
    sim = za @ zt.T
    kt, ka = max(1, min(k, m)), max(1, min(k, n))
    a_nn = np.zeros((n, m), bool)
    a_nn[np.arange(n)[:, None], np.argpartition(-sim, kt - 1, axis=1)[:, :kt]] = True
    t_nn = np.zeros((n, m), bool)
    t_nn[np.argpartition(-sim, ka - 1, axis=0)[:ka], np.arange(m)[None, :]] = True
    p, q = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    plan = ot.emd(p, q, 1.0 - sim)
    kx, ky = za @ za.T, zt @ zt.T
    gw = float(p @ (kx**2) @ p + q @ (ky**2) @ q - 2.0 * np.sum((kx @ plan) * (plan @ ky)))
    out = {"mean_nn": float(sim.max(1).mean()), "mutual_knn": float((a_nn & t_nn).sum() / t_nn.sum()),
           "ot_cost": float((plan * (1.0 - sim)).sum()), "gw_cost": gw}
    if groups is not None:
        g = np.asarray(groups)
        ug = np.unique(g)
        best = np.stack([sim[:, g == u].max(1) for u in ug], 1).argmax(1)
        h = np.bincount(best, minlength=len(ug)) / n
        h = h[h > 0]
        out["group_entropy"] = float(-(h * np.log(h)).sum() / np.log(len(ug))) if len(ug) > 1 else 1.0
    return out


# ------------------------------------------------------------------ self-training (label-free refinement)

def sinkhorn_assign(scores: np.ndarray, tau: float = 0.1, n_iter: int = 100) -> np.ndarray:
    """Scores ``[n, C]`` -> scores shifted by a per-class offset so that the soft assignment is balanced.

    Entropic optimal transport between the n rows (mass 1/n each) and the C classes (uniform prior 1/C), on the
    scores standardised to unit spread and with temperature ``tau``. Returns the log-plan ``[n, C]`` up to a
    per-row constant: its row-wise argmax is the balanced assignment, row margins are confidences.
    """
    from scipy.special import logsumexp

    s = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(s)
    s = np.where(finite, s, s[finite].min() - 10.0 * (s[finite].std() + 1e-12))
    z = (s - s.mean()) / (s.std() + 1e-12) / tau
    n, c = z.shape
    g = np.zeros(c)
    for _ in range(n_iter):
        f = -logsumexp(z + g, axis=1)  # every row sums to 1
        g = np.log(n / c) - logsumexp(z + f[:, None], axis=0)  # every class gets n / C
    return z + g


def _class_targets(yc: np.ndarray, groups: np.ndarray | None) -> np.ndarray:
    """One target per class: normalised mean of its texts (each text its own class without ``groups``)."""
    if groups is None:
        return yc
    return l2(np.stack([yc[groups == g].mean(0) for g in np.unique(groups)]))


def _self_train(xc, yc, w, groups, rounds, frac, assign, per_class, known):
    """Iterate: nearest class target under the current map -> keep the confident fraction -> Procrustes."""
    if assign not in ("nearest", "balanced"):
        raise ValueError("self_train_assign must be 'nearest' or 'balanced'")
    tg = _class_targets(yc, groups)
    history, stats, prev = [w], [], None
    for _ in range(rounds):
        scores = (xc @ w) @ tg.T
        if assign == "balanced":
            scores = sinkhorn_assign(scores)
        pred = scores.argmax(1)
        part = np.partition(scores, -2, axis=1) if scores.shape[1] > 1 else np.c_[scores, scores]
        conf = part[:, -1] - part[:, -2]
        keep = np.zeros(len(pred), dtype=bool)
        if per_class:  # the most confident fraction inside every predicted class: no class is starved
            for c in np.unique(pred):
                idx = np.flatnonzero(pred == c)
                keep[idx[np.argsort(-conf[idx])[: max(1, int(round(frac * len(idx))))]]] = True
        else:
            keep[np.argsort(-conf)[: max(1, int(round(frac * len(pred))))]] = True
        m = xc[keep].T @ tg[pred[keep]]
        if known is not None:  # known pairs weigh as much as all pseudo-pairs together (as in Rosetta)
            m = m + (keep.sum() / known[0].shape[0]) * known[0].T @ known[1]
        w = polar(m)
        stats.append({"kept": int(keep.sum()), "classes_used": int(len(np.unique(pred[keep]))),
                      "changed": None if prev is None else float((pred != prev).mean()),
                      "mean_margin": float(conf[keep].mean())})
        prev = pred
        history.append(w)
    return history, stats


# ------------------------------------------------------------------ cluster_qap

def _centre_kernel(z: np.ndarray, weights: np.ndarray | None = None, extra: np.ndarray | None = None):
    """Linear kernel of ``z`` centred at the (weighted) mean of ``vstack(z, extra)``; with ``extra`` also the
    ``z``-``extra`` block (Lemma 3: clusters and known pairs are centred together)."""
    z = z.astype(np.float64)
    if extra is None:
        mean = z.mean(0) if weights is None else weights @ z
        zc = z - mean
        return zc @ zc.T, None
    extra = extra.astype(np.float64)
    mean = (z.sum(0) + extra.sum(0)) / (len(z) + len(extra))
    zc, ec = z - mean, extra - mean
    return zc @ zc.T, zc @ ec.T


def _exhaustive_qap(ka, kb, lin, chunk=40_000):
    """All permutations of C <= 9 nodes: the exact maximiser of ``sum Ka[i,k] Kb[p_i,p_k] + sum lin[i,p_i]``.

    Returns (permutation, objective, objective of the runner-up)."""
    from itertools import islice, permutations

    c = ka.shape[0]
    it = permutations(range(c))
    rows = np.arange(c)
    best, top2 = None, np.array([-np.inf, -np.inf])
    while True:
        perms = np.array(list(islice(it, chunk)), dtype=np.int16)
        if len(perms) == 0:
            break
        obj = (ka[None] * kb[perms[:, :, None], perms[:, None, :]]).sum((1, 2))
        if lin is not None:
            obj = obj + lin[rows[None, :], perms].sum(1)
        j = int(obj.argmax())
        if obj[j] > top2[1]:
            best = perms[j].astype(int)
        top2 = np.sort(np.concatenate([top2, np.sort(obj)[-2:]]))[-2:]
    return best, float(top2[1]), float(top2[0])


def _assign_objective(ka, kb, lin, c) -> float:
    return float((ka * kb[c][:, c]).sum() + (0.0 if lin is None else lin[np.arange(len(c)), c].sum()))


def _cka_objective(a, b, known):
    """``f(c) -> (CKA, per-cluster share)`` of ``vstack(a, Xhat)`` against ``vstack(b[c], Yhat)`` (linear CKA,
    both jointly centred; the known pairs ``(Xhat, Yhat)`` are optional). For permutations this ranks like the
    QAP objective; for many-to-one assignments the normalisation matters: without it, assignments that only
    use the classes with the largest kernel entries beat the true one."""
    za = a if known is None else np.vstack([a, known[0]])
    zb = b if known is None else np.vstack([b, known[1]])
    za = za.astype(np.float64) - za.astype(np.float64).mean(0)
    ga = za @ za.T
    ga = ga / (np.linalg.norm(ga) + 1e-12)
    kb_all = zb.astype(np.float64) @ zb.astype(np.float64).T
    tail = np.arange(b.shape[0], zb.shape[0])
    k = a.shape[0]

    def f(c, share=False):
        idx = np.concatenate([c, tail])
        m = kb_all[np.ix_(idx, idx)]
        m = m - m.mean(0, keepdims=True) - m.mean(1, keepdims=True) + m.mean()
        prod = ga * m / (np.linalg.norm(m) + 1e-12)
        return (float(prod.sum()), prod[:k].sum(1)) if share else float(prod.sum())

    return f


def _reassign_search(f, c, n_cls, max_steps=500):
    """Best-improvement local search over many-to-one assignments: move one cluster to another class."""
    c = np.array(c, dtype=int)
    cur = f(c)
    for _ in range(max_steps):
        best, move = cur, None
        for i in range(len(c)):
            old = c[i]
            for j in range(n_cls):
                if j != old:
                    c[i] = j
                    v = f(c)
                    if v > best + 1e-10:
                        best, move = v, (i, j)
            c[i] = old
        if move is None:
            break
        c[move[0]] = move[1]
        cur = best
    return c, cur


def _solve_permutation(a, b, known, solver, seed, exhaustive_max):
    """K = C: the permutation maximising ``sum_ik Ka[i,k] Kb[p_i,p_k]`` (+ linear anchor term, Lemma 3)."""
    c = b.shape[0]
    if solver == "auto":
        solver = "exhaustive" if c <= exhaustive_max else "mpopt"
    lin = None
    if known is None:
        ka, kb = _centre_kernel(a)[0], _centre_kernel(b)[0]
    else:
        (ka, ka2), (kb, kb2) = _centre_kernel(a, extra=known[0]), _centre_kernel(b, extra=known[1])
        lin = 2.0 * ka2 @ kb2.T
    extra: dict = {"solver": solver}
    if solver == "exhaustive":
        perm, obj, second = _exhaustive_qap(ka, kb, lin)
        extra["qap_margin"] = float((obj - second) / (abs(obj) + 1e-12))  # gap to the runner-up permutation
    elif solver == "mpopt":
        _import_rosetta()
        import torch
        from unpaired_rosetta.qap import MPOptQAPSolver

        def t(m):
            return torch.from_numpy(np.ascontiguousarray(m)).float()

        perm = MPOptQAPSolver().solve(-t(ka), t(kb), None if lin is None else -t(lin), int(seed)).numpy()
    else:
        raise ValueError(f"solver {solver!r} cannot solve the K = C matching (use exhaustive or mpopt)")
    return np.asarray(perm, dtype=int), extra


def _match_clusters(a, b, weights, known, solver, seed, gw_restarts=20, exhaustive_max=9):
    """Class index for each of the K audio clusters, K = m C.

    K = C (m = 1): a permutation. ``exhaustive`` (all permutations, exact, C <= 9; also reports the gap to the
    runner-up) or ``mpopt`` (as in GeoWarP's init); ``auto`` picks exhaustive up to ``exhaustive_max`` classes.

    K > C (m > 1): several clusters may share a class and a class may get any number of clusters (k-means does
    not split classes evenly). The objective is the linear CKA between the cluster centroids and their assigned
    text points (``_cka_objective``). Search = local search (move one cluster to another class) from several
    starts; the best CKA wins:

    - always: the *merge start*. The K centroids are merged to C groups (Ward linkage), the groups are matched
      as in the K = C case, every cluster inherits the class of its group.
    - ``gw`` (``auto``): plus ``gw_restarts`` Gromov-Wasserstein plans (clusters weighted by size, classes
      uniform) from random vertices of the transport polytope, rounded by row-wise argmax. GW alone is a weak
      local optimiser on centred kernels, the local search does most of the work.
    - ``ls``: plus ``gw_restarts`` random assignments (no GW).
    - ``mpopt``: plus MPOpt on the text graph with every class replicated m times (exactly m clusters per
      class), slow for K > 30.
    """
    k, c = a.shape[0], b.shape[0]
    f = _cka_objective(a, b, known)
    if k == c:
        assign, extra = _solve_permutation(a, b, known, solver, seed, exhaustive_max)
    else:
        from scipy.cluster.hierarchy import fcluster, linkage

        if solver == "auto":
            solver = "gw"
        if solver not in ("gw", "ls", "mpopt"):
            raise ValueError(f"unknown solver {solver!r} for m > 1 (gw, ls or mpopt)")
        extra = {"solver": solver}
        groups = fcluster(linkage(a.astype(np.float64), "ward"), c, "maxclust") - 1
        starts = []
        if len(set(groups.tolist())) == c:
            merged = np.stack([np.average(a[groups == g], axis=0, weights=weights[groups == g]) for g in range(c)])
            perm, _ = _solve_permutation(l2(merged), b, known, "auto", seed, exhaustive_max)
            starts.append(perm[groups])
        rng = np.random.default_rng(seed)
        if solver == "mpopt":
            rep_idx = np.tile(np.arange(c), k // c)
            perm, _ = _solve_permutation(a, b[rep_idx], known, "mpopt", seed, exhaustive_max)
            starts.append(rep_idx[perm])
        elif solver == "ls":
            starts += [rng.integers(0, c, size=k) for _ in range(int(gw_restarts))]
        else:
            import ot

            p, q = weights / weights.sum(), np.full(c, 1.0 / c)
            ka, kb = _centre_kernel(a, p)[0], _centre_kernel(b, q)[0]
            ka, kb = ka / np.sqrt(p @ ka**2 @ p), kb / np.sqrt(q @ kb**2 @ q)
            for _ in range(int(gw_restarts)):
                plan = ot.gromov.gromov_wasserstein(ka, kb, p, q, "square_loss", G0=ot.emd(p, q, rng.random((k, c))))
                starts.append(plan.argmax(1))
        assign, best = None, -np.inf
        for i, start in enumerate(starts):
            cand, val = _reassign_search(f, start, c)
            if val > best:
                assign, best = cand, val
                extra["best_start"] = "merge" if i == 0 and len(starts) > int(gw_restarts) else f"restart{i}"
        extra["classes_used"] = int(len(set(assign.tolist())))
    cka, share = f(assign, share=True)
    extra["cka"] = cka  # label-free quality of the matching, comparable across k-means runs
    extra["_fit"] = share  # per-cluster share: clusters that fit the matched text geometry badly get low values
    return assign, extra


def _cluster_qap(xc, yc, seed, known=None, m=1, n_kmeans_init=1, solver="auto", consensus="mean",
                 normalize=True, kmeans_n_init=4, gw_restarts=20, exhaustive_max=9, drop_frac=0.0,
                 anchor_weight=1.0):
    """Unlabelled audio clusters <-> class text points. ``yc [C, d_y]`` holds one (centred) point per class.

    For each of ``n_kmeans_init`` k-means runs with K = m C clusters: match the cluster centroids to the text
    points (``_match_clusters``); every clip of a cluster votes for the class of its cluster. The map is the
    Procrustes solution on the votes, ``polar(X^T V Y)`` with ``V [n, C]`` the vote counts (for one k-means
    run: Procrustes on the matched centroids, weighted by cluster size). ``consensus="best"`` keeps only the
    k-means run with the best matching CKA instead of summing the votes. ``drop_frac`` (partial variant):
    in every run the clusters that fit the matched text geometry worst (lowest share of the objective) cast no
    vote, e.g. 0.3 drops the worst 30 % of the clusters.
    """
    from sklearn.cluster import KMeans

    n, c = xc.shape[0], yc.shape[0]
    k = max(1, int(m)) * c
    if k > n:
        raise ValueError(f"cluster_qap needs at least K = m * C = {k} clips, got {n}")
    if consensus not in ("mean", "best"):
        raise ValueError("consensus must be 'mean' or 'best'")
    votes = np.zeros((n, c), dtype=np.float64)
    runs, best = [], None
    for s in range(max(1, int(n_kmeans_init))):
        km = KMeans(n_clusters=k, n_init=int(kmeans_n_init), random_state=int(seed) * 1000 + s).fit(xc)
        cent = km.cluster_centers_.astype(np.float32)
        sizes = np.bincount(km.labels_, minlength=k).astype(np.float64)
        assign, extra = _match_clusters(l2(cent) if normalize else cent, yc, sizes, known, solver, int(seed) + s,
                                        gw_restarts, exhaustive_max)
        fit_share = extra.pop("_fit")
        n_drop = min(k - 1, int(round(float(drop_frac) * k)))
        if n_drop > 0:
            assign = assign.copy()
            assign[np.argsort(fit_share)[:n_drop]] = -1
        clip_cls = assign[km.labels_]
        v = np.zeros((n, c))
        v[np.flatnonzero(clip_cls >= 0), clip_cls[clip_cls >= 0]] = 1.0
        score = extra["cka"]
        runs.append(extra)
        votes += v
        if best is None or score > best[0]:
            best = (score, v)
    n_votes = len(runs)
    if consensus == "best":
        votes, n_votes = best[1], 1
    cross = xc.T.astype(np.float64) @ votes @ yc.astype(np.float64)
    if known is not None:
        cross = cross + anchor_weight * (votes.sum() / known[0].shape[0]) * known[0].T @ known[1]
    voted = votes.sum(1) > 0
    pseudo = np.where(voted, votes.argmax(1), -1)
    info = {"num_clusters": k, "m": int(m), "n_kmeans_init": len(runs), "solver": runs[0]["solver"],
            "consensus": consensus, "matching": runs[:5],
            # label-free stability: share of the k-means runs that put a clip into its majority class
            "kmeans_agreement": float((votes.max(1)[voted] / n_votes).mean()) if voted.any() else 0.0,
            "pseudo_labels": pseudo.tolist()}
    return polar(cross), info


def _import_rosetta():
    """Import the vendored ``unpaired-rosetta/`` (read-only) without needing PYTHONPATH."""
    try:
        import unpaired_rosetta  # noqa: F401  (sets MKL/ATen env vars before torch is imported)
    except ImportError:
        import sys

        from hackatum.paths import REPO_ROOT

        sys.path.insert(0, str(REPO_ROOT / "unpaired-rosetta"))
        import unpaired_rosetta  # noqa: F401


def _geowarp(xp, yp, seed, pairs, projs, num_clusters=30, num_restarts=30, num_iterations=100,
             batch_size=10_000, num_workers=1, verbose=False):
    _import_rosetta()
    import torch
    from unpaired_rosetta import WassersteinProcrustes

    c = int(min(num_clusters, xp.shape[0], yp.shape[0]))
    aligner = WassersteinProcrustes(num_clusters=c, num_restarts=int(num_restarts), batch_size=int(batch_size),
                                    num_iterations=int(num_iterations), num_workers=int(num_workers), verbose=verbose)
    px = py = None
    if pairs is not None:
        px = torch.from_numpy(projs[0](pairs[0]).astype(np.float32))
        py = torch.from_numpy(projs[1](pairs[1]).astype(np.float32))
    aligner.fit(torch.from_numpy(xp), torch.from_numpy(yp), px, py, randomness=int(seed))
    extra = {"num_clusters": c, "num_restarts": int(num_restarts), "num_iterations": int(num_iterations),
             "batch_size": int(batch_size)}
    return (aligner.weight.numpy(), aligner.mean_x.numpy()[0], aligner.mean_y.numpy()[0], extra)


def _match_centroids(a: np.ndarray, b: np.ndarray, seed: int, solver: str = "mpopt", n_init: int = 50):
    """Permutation ``perm`` with ``a[i] <-> b[perm[i]]`` maximising ``Tr(K_A P K_B P^T)`` (centred linear kernels).

    ``mpopt`` (default; pylibmgm, as in GeoWarP's init): exact on our synthetic tests, but the model has ~C^4 edges:
    ~27 s at C=30, ~3.5 min at C=50 (ESC-50). ``gw`` (POT Gromov-Wasserstein, ``n_init`` random restarts) is fast
    but only a local optimiser: on centred kernels it often ends in a wrong permutation, so use it only as a
    quick look.
    """
    if a.shape[0] != b.shape[0]:
        raise ValueError("centroid_qap needs the same number of centroids on both sides")
    ka = a - a.mean(0)
    kb = b - b.mean(0)
    ka, kb = ka @ ka.T, kb @ kb.T
    if solver == "mpopt":
        _import_rosetta()
        import torch
        from unpaired_rosetta.qap import MPOptQAPSolver

        perm = MPOptQAPSolver().solve(-torch.from_numpy(ka).float(), torch.from_numpy(kb).float(), None, seed)
        return perm.numpy(), solver
    if solver == "gw":
        import ot
        from scipy.optimize import linear_sum_assignment

        n = a.shape[0]
        p = np.full(n, 1.0 / n)
        ka64 = ka.astype(np.float64) / np.linalg.norm(ka)
        kb64 = kb.astype(np.float64) / np.linalg.norm(kb)
        rng = np.random.default_rng(seed)
        best, best_obj = None, -np.inf
        # GW (square loss on the normalised kernels) is non-convex: restart from random permutations, keep the
        # rounded permutation with the largest QAP objective Tr(K_A P K_B P^T).
        for r in range(n_init):
            g0 = np.eye(n)[rng.permutation(n)] / n if r else None
            plan = ot.gromov.gromov_wasserstein(ka64, kb64, p, p, "square_loss", G0=g0)
            _, cols = linear_sum_assignment(-plan)
            obj = float((ka64 * kb64[cols][:, cols]).sum())
            if obj > best_obj:
                best, best_obj = cols, obj
        return best, solver
    raise ValueError(f"unknown solver {solver!r}")
