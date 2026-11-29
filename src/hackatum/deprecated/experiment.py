"""One experiment: cached audio + text embeddings -> alignment method + nulls -> results JSON (+ per-clip parquet).

Label hygiene: ``align.fit`` only ever receives arrays. Labels are read here for exactly two things:
scoring (``evaluate``) and building the explicit supervision of the oracle methods (pairs / class centroids),
which are flagged with ``"oracle": true`` in the results.

Splits: the map is always fitted on the audio of the ``fit`` split (+ all texts of the text set). ``split``
chooses which clips are scored: ``fit`` (transductive; fine while iterating) or ``heldout`` (final frozen run).
For ``procrustes_fewpair`` on ``fit`` the anchor clips are excluded from scoring.

``anchor_classes=k`` (geowarp, cluster_qap, procrustes_fewpair): k classes, drawn with the run seed, are known.
Their (audio class centroid, class text mean) pairs go to ``align.fit`` as ``anchors`` (for procrustes_fewpair:
as the only pairs = "anchors alone" baseline). The run is flagged ``oracle``, the anchor classes are recorded and
nothing is excluded from scoring; ``acc_non_anchor`` is the accuracy on the clips of the other classes.

``cluster_qap`` always fits on one text point per class (``text_reduce=class_mean``); its matching quality is
reported label-side as ``fit_info["pseudo_label_acc"]``. With ``self_train`` in the params the accuracy of the
map before and after each round is stored in ``fit_info["self_train_acc"]``.

Bridge methods (label-free, not oracle; a general-purpose audio-text model P, default ``larger_clap_general``, is
the bridge, never task-specific audio-text pairs):

- ``identity``: audio and text already share a space (P audio x P text) -> P's zero-shot baseline.
- ``identity`` and ``pivot`` centre the (mapped) audio and the texts at their own means by default (modality-gap
  fix, label-free; roughly triples CLAP's accuracy on zebra finch); ``--param center=false`` turns it off.
- ``pivot``: the fit clips through A and through P's audio tower (same clip ids, no labels) fit A -> P; scored
  against ``text_encoder`` = P's text tower. ``text_pivot=E``: E's embeddings of the same strings are mapped into
  P's text space by a text<->text ridge fitted on all strings both encoders share (``text_corpus``: this dataset's
  text sets, or ``all`` datasets) and fused with P's text (``text_mode``).
- ``pseudo_procrustes``: P's zero-shot class (P audio x P text of the same text set, nearest class prototype,
  ``pseudo_score=mean|max``) is each fit clip's pseudo-label; the confident ones become (clip, class mean text)
  pairs for a Procrustes A -> ``text_encoder``. Its pseudo-label accuracy is scored label-side in
  ``fit_info["pseudo_label_acc"]`` (kept clips) / ``fit_info["zs_fit_acc"]`` (all fit clips).

Every run stores label-free objectives of the mapped fit audio against the texts in ``fit_info["unsup"]``
(``align.unsupervised_objectives``), for label-free model selection.
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pandas as pd

from hackatum import cache, manifest, results
from hackatum.deprecated import align, evaluate
from hackatum.deprecated.align import l2
from hackatum.manifest import LABEL_LEVELS


def _class_text_means(Y: np.ndarray, texts: pd.DataFrame, level: str) -> dict[str, np.ndarray]:
    mask = (texts["label_level"].astype(str) == level).to_numpy()
    lab = texts["label"].astype(str).to_numpy()
    Yn = l2(Y)
    return {c: l2(Yn[mask & (lab == c)].mean(0)) for c in sorted(set(lab[mask]))}


TEXT_REDUCE = ("none", "class_mean")


def _reduce_texts(Y: np.ndarray, texts: pd.DataFrame, level: str) -> tuple[list[str], np.ndarray]:
    """Class names and one row per class of ``level``: the normalised mean of that class's (normalised) texts."""
    tm = _class_text_means(Y, texts, level)
    return list(tm), np.stack([tm[c] for c in tm])


def _rows_by_id(ids: list[str], wanted: list[str]) -> np.ndarray:
    """Row index in ``ids`` of every id in ``wanted`` (-1 when missing)."""
    pos = {c: i for i, c in enumerate(ids)}
    return np.array([pos.get(c, -1) for c in wanted], dtype=int)


def _load_pivot_audio(dataset: str, encoder: str, ids_wanted: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """P's final (shared-space) audio embedding and the row of every wanted clip id (-1 when missing)."""
    P, pids, _ = cache.load_audio(dataset, encoder, "resample", "last")
    return P, _rows_by_id(pids, ids_wanted)


def _text_corpus(dataset: str, enc_a: str, enc_b: str, scope: str = "dataset") -> tuple[np.ndarray, np.ndarray]:
    """Row-aligned embeddings of every string cached for both text encoders (``scope``: this dataset's text sets
    or ``all`` datasets), deduplicated by string. Text-side only: no labels, no audio."""
    root = cache.EMBEDDINGS / "text"
    datasets = [dataset] if scope == "dataset" else sorted(d.name for d in root.iterdir() if d.is_dir())
    ea, eb, seen = [], [], set()
    for ds in datasets:
        da = root / ds / enc_a
        if not da.is_dir():
            continue
        for ts in sorted(d.name for d in da.iterdir() if d.is_dir()):
            try:
                ya, ta, _ = cache.load_text(ds, enc_a, ts)
                yb, tb, _ = cache.load_text(ds, enc_b, ts)
            except FileNotFoundError:
                continue
            pos_b = {t: i for i, t in enumerate(tb["text"].astype(str))}
            for i, t in enumerate(ta["text"].astype(str)):
                if t in pos_b and t not in seen:
                    seen.add(t)
                    ea.append(ya[i])
                    eb.append(yb[pos_b[t]])
    if not ea:
        raise ValueError(f"no strings shared by {enc_a} and {enc_b}")
    return np.stack(ea), np.stack(eb)


def _text_group_keys(texts: pd.DataFrame) -> np.ndarray:
    return (texts["label_level"].astype(str) + "\x00" + texts["label"].astype(str)).to_numpy()


def _viewer_points(za: np.ndarray, zt: np.ndarray, dim: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Aligned audio + text points for the viewer scatter, kept small for the repo: one joint PCA (an isometry-ish
    projection of the shared space, label-free, visualisation only) to ``dim`` dims, float16."""
    both = np.concatenate([za, zt]).astype(np.float64)
    mean = both.mean(0)
    _, _, vt = np.linalg.svd(both - mean, full_matrices=False)
    proj = (both - mean) @ vt[:dim].T
    return proj[: len(za)].astype(np.float16), proj[len(za):].astype(np.float16)


def run(
    dataset: str,
    audio_encoder: str,
    text_encoder: str,
    text_set: str,
    method: str,
    seed: int = 0,
    audio_variant: str = "resample",
    layer: int | str = "last",
    split: str = "fit",
    params: dict | None = None,
    n_null: int = 50,
    anchors_per_class: int = 1,
    pair_level: str | None = None,
    per_clip: bool = True,
    tag: str | None = None,
    save: bool = True,
    text_reduce: str = "none",
    anchor_classes: int = 0,
    pivot_audio_encoder: str = "larger_clap_general",
    pivot_text_encoder: str | None = None,
    text_pivot: str | None = None,
) -> dict:
    params = dict(params or {})
    t0 = time.time()
    man = manifest.load(dataset)
    X, ids, ainfo = cache.load_audio(dataset, audio_encoder, audio_variant, layer)
    Y, texts, tinfo = cache.load_text(dataset, text_encoder, text_set)

    # join audio rows to the manifest on clip_id (cache order is authoritative for X)
    man = man.set_index("clip_id")
    known = np.array([i in man.index for i in ids])
    X, ids = X[known], [i for i, k in zip(ids, known) if k]
    m = man.loc[ids]
    split_col = m["split"].to_numpy()
    fit_rows = np.flatnonzero(split_col == "fit")
    eval_rows = np.flatnonzero(split_col == split)
    if len(fit_rows) == 0:
        raise ValueError(f"no cached clips of {dataset} in the 'fit' split")
    labels = {lv: m[lv].astype(str).to_numpy() for lv in LABEL_LEVELS}  # used only below for scoring / oracles

    level_choices = evaluate.levels_to_score(texts, {lv: labels[lv][fit_rows] for lv in LABEL_LEVELS})
    pair_level = pair_level or (level_choices[0] if level_choices else None)
    oracle = method in align.ORACLE_METHODS
    fit_kwargs: dict = {}
    X_fit, Y_fit = X[fit_rows], Y
    excluded: set[int] = set()
    centroid_classes: list[str] = []
    text_classes: list[str] = []  # row names of Y_fit when the texts are reduced to one point per class

    if oracle:
        if pair_level is None:
            raise ValueError("oracle methods need a label level present in both the manifest and the texts")
        tmeans = _class_text_means(Y, texts, pair_level)
        lab_fit = labels[pair_level][fit_rows]
        usable = np.array([lb in tmeans for lb in lab_fit])
        if method == "procrustes_full":
            rows = fit_rows[usable]
        elif method == "procrustes_fewpair":
            rng = np.random.default_rng(seed)
            rows = []
            for c in sorted(set(lab_fit[usable])):
                cand = fit_rows[usable & (lab_fit == c)]
                rows.extend(rng.choice(cand, size=min(anchors_per_class, len(cand)), replace=False).tolist())
            rows = np.array(sorted(rows))
            excluded = set(rows.tolist())
            params.setdefault("anchors_per_class", anchors_per_class)
        if method in align.PAIRED_METHODS:
            fit_kwargs["pairs"] = (X[rows], np.stack([tmeans[labels[pair_level][r]] for r in rows]))
        else:  # centroid_qap: class centroids on both sides, built from labels
            centroid_classes = sorted(set(lab_fit[usable]))
            Xn = l2(X_fit)
            X_fit = np.stack([Xn[lab_fit == c].mean(0) for c in centroid_classes])
            Y_fit = np.stack([tmeans[c] for c in centroid_classes])

    if text_reduce not in TEXT_REDUCE:
        raise ValueError(f"text_reduce must be one of {TEXT_REDUCE}")
    if method == "cluster_qap":
        text_reduce = "class_mean"  # the method matches audio clusters to one text point per class
    anchor_names: list[str] = []
    if anchor_classes:
        if method not in align.ANCHOR_METHODS + ("procrustes_fewpair",):
            raise ValueError(f"--anchor-classes is not supported for {method}")
        if pair_level is None:
            raise ValueError("anchor classes need a label level present in both the manifest and the texts")
        tmeans = _class_text_means(Y, texts, pair_level)
        lab_fit = labels[pair_level][fit_rows]
        cand = sorted(set(lab_fit) & set(tmeans))
        rng = np.random.default_rng(seed)
        # prefix of one seeded permutation: the anchor sets for k = 1, 2, 3, ... are nested (clean anchor curve)
        anchor_names = sorted(rng.permutation(cand)[: int(anchor_classes)].tolist())
        Xn = l2(X[fit_rows])
        anchor_pairs = (np.stack([l2(Xn[lab_fit == c].mean(0)) for c in anchor_names]),
                        np.stack([tmeans[c] for c in anchor_names]))
        oracle = True
        if method == "procrustes_fewpair":  # anchors alone: Procrustes on the k centroid pairs, nothing excluded
            fit_kwargs["pairs"] = anchor_pairs
            excluded = set()
            params.pop("anchors_per_class", None)
        else:
            fit_kwargs["anchors"] = anchor_pairs
    if text_reduce == "class_mean" and method != "centroid_qap":
        # one text point per class (mean of its texts): uses the text labels only, no audio labels -> still unpaired
        if pair_level is None:
            raise ValueError("text_reduce=class_mean needs a label level present in the texts")
        text_classes, Y_fit = _reduce_texts(Y, texts, pair_level)

    elif params.get("self_train") and method != "centroid_qap":
        # which texts describe the same class (text-side information only): one self-training target per class
        key = texts["label_level"].astype(str) + "\x00" + texts["label"].astype(str)
        fit_kwargs["text_groups"] = pd.factorize(key)[0].astype(np.int64)

    fit_params = {k: v for k, v in params.items() if k != "anchors_per_class"}
    bridge_info: dict = {}
    zs_names: np.ndarray | None = None
    fit_used = fit_rows  # fit rows given to align.fit (bridge methods: the fit clips that P has too)
    pivot_text_encoder = pivot_text_encoder or pivot_audio_encoder
    if text_pivot and method != "pivot":
        raise ValueError("--text-pivot only applies to --method pivot")
    if method == "pivot":
        if text_encoder != pivot_text_encoder:
            raise ValueError(f"pivot scores in P's text space: --text-encoder must be {pivot_text_encoder}")
        P, prow = _load_pivot_audio(dataset, pivot_audio_encoder, [ids[r] for r in fit_rows])
        have = prow >= 0
        fit_used = fit_rows[have]
        X_fit = X[fit_used]
        fit_kwargs["bridge"] = (X_fit, P[prow[have]])
        bridge_info = {"pivot_audio_encoder": pivot_audio_encoder, "n_bridge_missing": int((~have).sum())}
        if text_pivot:
            Yq, tq, _ = cache.load_text(dataset, text_pivot, text_set)
            qrow = _rows_by_id(tq["text_id"].astype(str).tolist(), texts["text_id"].astype(str).tolist())
            if (qrow < 0).any():
                raise ValueError(f"{text_pivot}/{text_set} lacks {(qrow < 0).sum()} texts of {text_encoder}")
            Y = np.hstack([Y, Yq[qrow]])  # [P text | second text encoder], split again inside the mapper
            Y_fit = Y
            scope = fit_params.pop("text_corpus", "dataset")
            corpus_p, corpus_q = _text_corpus(dataset, pivot_text_encoder, text_pivot, scope)
            fit_kwargs["text_bridge"] = (corpus_q, corpus_p)
            fit_params.setdefault("text_map_cache", str(cache.EMBEDDINGS.parent / "cache" / "text_ridge"))
            bridge_info.update(text_pivot=text_pivot, text_corpus=scope)
    elif method == "pseudo_procrustes":
        if text_reduce != "none":
            raise ValueError("pseudo_procrustes fits on all texts (text_reduce=none)")
        if pair_level is None:
            raise ValueError("pseudo_procrustes needs a label level present in the texts")
        P, prow = _load_pivot_audio(dataset, pivot_audio_encoder, [ids[r] for r in fit_rows])
        have = prow >= 0
        fit_used = fit_rows[have]
        X_fit = X[fit_used]
        Yp, tp, _ = cache.load_text(dataset, pivot_text_encoder, text_set)
        if Yp.shape[1] != P.shape[1]:
            raise ValueError(f"{pivot_audio_encoder} audio and {pivot_text_encoder} text do not share a space")
        groups, uniq = pd.factorize(_text_group_keys(texts))
        uniq = list(uniq)
        keys_p = _text_group_keys(tp)
        cls_keys = [u for u in uniq if u.split("\x00")[0] == pair_level and (keys_p == u).any()]
        score = fit_params.pop("pseudo_score", "mean")
        pa, pt = l2(P[prow[have]]), l2(Yp)
        if fit_params.pop("pseudo_center", False):  # modality-gap fix: centre each side at its own mean (label-free)
            pa, pt = l2(pa - pa.mean(0)), l2(pt - pt.mean(0))
            bridge_info["pseudo_center"] = True
        cols = [(pa @ pt[keys_p == u].T).max(1) if score == "max" else pa @ l2(pt[keys_p == u].mean(0))
                for u in cls_keys]
        fit_kwargs.update(zs_scores=np.stack(cols, 1).astype(np.float32),
                          zs_groups=np.array([uniq.index(u) for u in cls_keys], dtype=np.int64),
                          text_groups=groups.astype(np.int64))
        zs_names = np.array([u.split("\x00", 1)[1] for u in cls_keys])
        bridge_info.update(pivot_audio_encoder=pivot_audio_encoder, pivot_text_encoder=pivot_text_encoder,
                           pseudo_score=score, n_bridge_missing=int((~have).sum()))
    mapper = align.fit(method, X_fit, Y_fit, seed, **fit_kwargs, **fit_params)
    t_fit = time.time() - t0

    fit_info = {k: v for k, v in mapper.info.items()
                if k not in ("permutation", "pseudo_labels", "zs_assign", "pseudo_keep")}
    fit_info.update(bridge_info)
    if zs_names is not None:  # scoring only: how good were the bridge's pseudo-labels?
        zs_lab = zs_names[np.asarray(mapper.info["zs_assign"])]
        keep = np.asarray(mapper.info["pseudo_keep"], dtype=bool)
        truth = labels[pair_level][fit_used]
        scored = np.isin(truth, zs_names)
        fit_info["zs_fit_acc"] = float((zs_lab[scored] == truth[scored]).mean()) if scored.any() else None
        ks = keep & scored
        fit_info["pseudo_label_acc"] = float((zs_lab[ks] == truth[ks]).mean()) if ks.any() else None
    try:  # label-free objectives of the fitted map (text-side class ids only for the spread measure)
        fit_info["unsup"] = align.unsupervised_objectives(
            mapper.transform(X[fit_used]), mapper.transform_text(Y), pd.factorize(_text_group_keys(texts))[0],
            seed=seed)
    except Exception as e:  # noqa: BLE001 - a diagnostic must never kill a run
        fit_info["unsup"] = {"error": repr(e)}
    if "pseudo_labels" in mapper.info and text_classes:  # scoring only: how good was the cluster matching?
        pl = np.asarray(mapper.info["pseudo_labels"])
        names = np.array(text_classes + [""])[pl]
        truth = labels[pair_level][fit_rows]
        scored = np.isin(truth, text_classes)
        fit_info["pseudo_label_acc"] = float((names[scored] == truth[scored]).mean()) if scored.any() else None
        fit_info["pseudo_label_coverage"] = float((pl >= 0).mean())
    if anchor_names:
        fit_info["anchor_classes"] = anchor_names
    if method == "centroid_qap":
        perm = np.asarray(mapper.info["permutation"])
        fit_info["centroid_match_acc"] = float((perm == np.arange(len(perm))).mean())
        fit_info["centroid_matches"] = {c: centroid_classes[j] for c, j in zip(centroid_classes, perm)}
    if "refine" in params:
        fit_info["refine"] = params["refine"]

    eval_rows = np.array([r for r in eval_rows if r not in excluded], dtype=int)
    X_eval = X[eval_rows]
    metrics, baselines = evaluate.evaluate(
        mapper, X_eval, Y, texts, {lv: labels[lv][eval_rows] for lv in LABEL_LEVELS}, n_null=n_null, seed=seed
    )

    eval_labels = {lv: labels[lv][eval_rows] for lv in LABEL_LEVELS}
    if anchor_names and pair_level in metrics:
        pc = metrics[pair_level]["per_class_acc"]
        lab_eval = eval_labels[pair_level]
        rest = [c for c in pc if c not in anchor_names]
        n_rest = np.array([(lab_eval == c).sum() for c in rest])
        metrics[pair_level]["acc_non_anchor"] = (float(np.dot([pc[c] for c in rest], n_rest) / n_rest.sum())
                                                 if n_rest.sum() else None)
        metrics[pair_level]["n_anchor_classes"] = len(anchor_names)
    if len(mapper.rounds) > 1:  # self-training: accuracy of the map before round 1 and after every round
        fit_info["self_train_acc"] = evaluate.accuracy_per_weight(mapper, mapper.rounds, X_eval, Y, texts, eval_labels)

    layer_idx = ainfo["last_layer"] if layer == "last" else int(layer)
    # run ids have minute resolution: a short hash of the whole configuration keeps parallel queue jobs that
    # differ only in layer / text set / params from overwriting each other
    cfg = [audio_variant, layer_idx, text_set, params, n_null, pair_level, text_reduce, anchor_classes]
    if method in align.BRIDGE_METHODS:  # older methods keep their config hash
        cfg += [pivot_audio_encoder, pivot_text_encoder, text_pivot]
    config = json.dumps(cfg, sort_keys=True, default=str)
    parts = [dataset, audio_encoder, text_encoder, method, f"s{seed}", split] + ([tag] if tag else [])
    run_id = results.new_run_id(*parts, "c" + hashlib.sha1(config.encode()).hexdigest()[:6])
    result = {
        "run_id": run_id,
        "dataset": dataset,
        "audio_encoder": audio_encoder,
        "audio_variant": audio_variant,
        "layer": layer_idx,
        "text_encoder": text_encoder,
        "text_set": text_set,
        "text_reduce": text_reduce,
        "method": method,
        **({"pivot_audio_encoder": pivot_audio_encoder, "pivot_text_encoder": pivot_text_encoder,
            "text_pivot": text_pivot} if method in ("pivot", "pseudo_procrustes") else {}),
        "seed": seed,
        "params": params,
        "split": split,
        "tag": tag,
        "oracle": oracle,
        "oracle_level": pair_level if oracle else None,
        "anchor_classes": anchor_names,
        "n_anchor_classes": len(anchor_names),
        "anchors_per_class": anchors_per_class if method == "procrustes_fewpair" and not anchor_names else None,
        "n_fit_clips": int(len(fit_used)),
        "n_eval_clips": int(len(eval_rows)),
        "n_texts": int(len(texts)),
        "fit_info": fit_info,
        "metrics": metrics,
        "baselines": baselines,
        "seconds": round(time.time() - t0, 2),
        "seconds_fit": round(t_fit, 2),
    }
    if per_clip and len(eval_rows):
        z = mapper.transform(X_eval)
        idx, sc = evaluate.top_k_texts(z, mapper.transform_text(Y), 3)
        clip_ids = [ids[r] for r in eval_rows]
        tid = texts["text_id"].astype(str).to_numpy()
        ttx = texts["text"].astype(str).to_numpy()
        df = pd.DataFrame({"clip_id": clip_ids, "split": split_col[eval_rows],
                           "text_ids": [list(tid[i]) for i in idx], "scores": [list(map(float, s)) for s in sc]})
        for j in range(idx.shape[1]):
            df[f"text_id_{j + 1}"] = tid[idx[:, j]]
            df[f"text_{j + 1}"] = ttx[idx[:, j]]
            df[f"score_{j + 1}"] = sc[:, j]
        rel = f"per_clip/{run_id}.parquet"
        rel_mapped = f"per_clip/{run_id}_mapped.npz"
        result["per_clip"] = rel
        result["mapped"] = rel_mapped
        if save:
            (results.RESULTS / "per_clip").mkdir(parents=True, exist_ok=True)
            df.to_parquet(results.RESULTS / rel, index=False)
            za, zt = _viewer_points(z, mapper.transform_text(Y))
            np.savez_compressed(results.RESULTS / rel_mapped, audio=za, audio_ids=np.array(clip_ids, dtype=str),
                                text=zt, text_ids=np.array(tid, dtype=str))
    if save:
        results.save(result)
    return result
