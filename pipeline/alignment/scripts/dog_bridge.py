"""Dog bridge experiment: Y = projection(dog2vec(x)) into the CLAP space, then pick the words that cover Y.

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -s pipeline/alignment/scripts/dog_bridge.py --name 2026-11-28_dog-bridge          # DogSpeak -> Barkopedia

Steps (details in pipeline/alignment/dog_bridge/):
  1. split the fit dataset by dog (70 / 10 / 20 %), sweep the source layers with ridge, keep the best layer
  2. fit every map (ridge, reduced rank, Procrustes, MLP) and score it on held-out dogs and on the test dataset
  3. zero-shot check on the test dataset's labels (does Y still line up with CLAP text?)
  4. for every Y (each map, plus CLAP(x) itself as the reference) and every text prompt: choose k words of the
     vocabulary with every selection algorithm, and score the word sets on held-out dogs and on the test dataset.
     One of them clusters the SOURCE space (k-means on dog2vec, --src-ks), carries each cluster through the map
     and names it by its nearest words (clusters.json holds that dictionary)

Small results go to pipeline/alignment/runs/<name>/, large ones (maps, Y, similarity-free) to HK_WORK/dog_bridge/<name>/.
The test dataset's labels are only used for scoring (AGENTS.md D7): no word is chosen by looking at them.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))  # pipeline/alignment

from dog_bridge import metrics, projection, selection, store  # noqa: E402

REPO = HERE.parents[3]
NOT_A_CALL = {"synchronisation marker", "beep", "eating sound"}   # MeerKAT event labels that are not vocalisations
CATCH_ALL = {"other call"}


def has_call(w: pd.DataFrame) -> np.ndarray:
    """Windows with at least one annotated vocalisation event (MeerKAT: 66k of 385k clips; the rest is unannotated
    background)."""
    return np.fromiter((len(set(e) - NOT_A_CALL) > 0 for e in w.event_labels), bool, len(w))


def window_labels(w: pd.DataFrame) -> np.ndarray:
    """One label per window for scoring, None where there is none. Datasets with a clip-level label use it
    (lower-cased). Datasets labelled by events (MeerKAT) use the rule of the validation benchmark: a clip counts
    only if all its events carry the same label, and that label is a call type (not technical, not 'other call')."""
    if w.behavior_label.notna().any():
        lab = w.behavior_label.str.lower()
        return np.array([x if isinstance(x, str) else None for x in lab], dtype=object)
    out = []
    for e in w.event_labels:
        s = set(e)
        out.append(next(iter(s)) if len(s) == 1 and not (s & (NOT_A_CALL | CATCH_ALL)) else None)
    return np.array(out, dtype=object)


def split_groups(groups: np.ndarray, seed: int, fractions=(0.7, 0.1, 0.2)):
    """Row indices of train / validation / test, with every group (dog) in exactly one part."""
    uniq = np.unique(groups)
    uniq = uniq[np.random.default_rng(seed).permutation(len(uniq))]
    a, b = int(fractions[0] * len(uniq)), int((fractions[0] + fractions[1]) * len(uniq))
    parts = [set(uniq[:a]), set(uniq[a:b]), set(uniq[b:])]
    return [np.flatnonzero(np.fromiter((g in p for g in groups), bool, len(groups))) for p in parts]


def fit_ridge_best(X, C, tr, va, lams=(10.0, 100.0, 1000.0, 10000.0)):
    best = None
    for lam in lams:
        m = projection.ridge(X[tr], C[tr], lam)
        s = projection.score(m.apply(X[va]), C[va], m.mean_y)
        if best is None or s["top1"] > best[1]["top1"]:
            best = (m, s)
    return best


def run_algos(Y, T, ks, seed, lam_splice, log=print):
    """Every selection algorithm on clips Y [n, d] and candidate words T [V, d]. Returns {algo: {k: word rows}},
    plus the facility-location curve."""
    kmax, out = max(ks), {}
    S = Y @ T.T
    short = selection.shortlist(S)
    Ss, Ts = S[:, short], T[short]
    sh = short.cpu().numpy()
    v, vc = selection.knn_vote(S, kmax), selection.knn_vote(S, kmax, use_csls=True)
    out["knn_vote"] = {k: v[:k] for k in ks}
    out["csls_vote"] = {k: vc[:k] for k in ks}
    fac, curve = selection.facility(Ss, kmax)
    out["facility"] = {k: sh[fac[:k]] for k in ks}
    mass = selection.ot_mass(Ss)
    out["ot_mass"] = {k: sh[mass.topk(k).indices.cpu().numpy()] for k in ks}
    sub = torch.randperm(len(Y), generator=torch.Generator().manual_seed(seed))[:5000].to(Y.device)
    W = selection.splice(Y[sub], Ts[:2000], lam=lam_splice)
    out["splice"] = {k: sh[W.sum(0).topk(k).indices.cpu().numpy()] for k in ks}
    nnz = float((W > 1e-6).sum(1).float().mean())
    out["kmeans_match"] = {k: sh[selection.kmeans_match(Y, Ts, k, seed)] for k in ks}
    log(f"    shortlist {len(sh)} words, splice uses {nnz:.1f} words per clip")
    return out, {"facility_curve": curve.tolist(), "splice_words_per_clip": nnz, "shortlist": int(len(sh))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name: folder under pipeline/alignment/runs and HK_WORK/dog_bridge")
    ap.add_argument("--fit", default="dogspeak", help="dataset the map and the word selection are fitted on")
    ap.add_argument("--test", default="barkopedia_activity", help="labelled dataset the result is tested on")
    ap.add_argument("--window", default="whole")
    ap.add_argument("--rows", default="all", choices=["all", "calls"], help="calls: only windows with an annotated "
                    "vocalisation event (MeerKAT)")
    ap.add_argument("--animal", default="dog", help="species name used in the class-name prompts of the zero-shot check")
    ap.add_argument("--min-per-class", type=int, default=10, help="classes with fewer scored clips are left out")
    ap.add_argument("--max-per-class", type=int, default=2000, help="at most this many scored clips per class")
    ap.add_argument("--src", default="dog2vec")
    ap.add_argument("--dst", default="larger_clap_general")
    ap.add_argument("--src-layers", default="all")
    ap.add_argument("--maps", default="ridge,rrr32,rrr128,procrustes,mlp")
    ap.add_argument("--plan-run", help="bridge-plan run whose unpaired maps (kinds u_miniv2v, u_ngma, u_vec2vec) are used")
    ap.add_argument("--vocab", default="wordnet")
    ap.add_argument("--baseline-vocab", default="dog_translator_v1")
    ap.add_argument("--prompts", default="word,sound,dog")
    ap.add_argument("--cand-sets", default="wn,wn_freq,wn_rel", help="candidate word sets (dog_bridge/store.py)")
    ap.add_argument("--relevance-prompt", default="sound", help="prompt whose embeddings rank words for wn_rel "
                    "('the sound of {}' is the one where CLAP puts bark, yelp, yap next to bark audio)")
    ap.add_argument("--ks", default="50,100,200")
    ap.add_argument("--src-ks", default="10,30,50,100,200", help="cluster counts of the k-means in the source space")
    ap.add_argument("--n-select", type=int, default=20000, help="clips of the training dogs used to choose words")
    ap.add_argument("--splice-lam", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    os.umask(0o002)
    t0 = time.time()
    log = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
    run_dir = REPO / "pipeline" / "alignment" / "runs" / a.name
    out_dir = store.WORK / "dog_bridge" / a.name
    for d in (run_dir, out_dir / "maps", out_dir / "Y"):
        d.mkdir(parents=True, exist_ok=True)
    ks, dev, rng = [int(k) for k in a.ks.split(",")], a.device, np.random.default_rng(a.seed)

    # ---------------------------------------------------------------- data
    dst_layer = int(store.audio_meta(a.fit, a.window, a.dst)["last_layer"])
    src_meta = store.audio_meta(a.fit, a.window, a.src)
    layers = src_meta["layers"] if a.src_layers == "all" else [int(x) for x in a.src_layers.split(",")]
    same = a.fit == a.test
    keep = {}
    for ds in {a.fit, a.test}:
        w = store.windows(ds, a.window)
        keep[ds] = has_call(w) if a.rows == "calls" else np.ones(len(w), bool)
    load = lambda ds, model, layer: store.audio(ds, a.window, model, layer)[keep[ds]]
    wf = store.windows(a.fit, a.window)[keep[a.fit]].reset_index(drop=True)
    wt = wf if same else store.windows(a.test, a.window)[keep[a.test]].reset_index(drop=True)
    Cf = load(a.fit, a.dst, dst_layer)
    Ct = Cf if same else load(a.test, a.dst, dst_layer)
    group_of = lambda w: w.caller_id.where(w.caller_id.notna(), w.key).to_numpy()   # individual, else recording
    groups = group_of(wf)
    tr, va, te = split_groups(groups, a.seed)
    # rows of the test dataset that may be scored: all of it, or (one dataset for both) everything outside the fit
    test_rows = np.setdiff1d(np.arange(len(wt)), tr) if same else np.arange(len(wt))
    log(f"{a.fit}: {len(wf)} windows ({a.rows}), {len(np.unique(groups))} groups -> train {len(tr)}, val {len(va)}, "
        f"test {len(te)}; {a.test}: {len(test_rows)} windows to score; {a.dst} layer {dst_layer} (d={Cf.shape[1]}), "
        f"device {dev}")
    labels = window_labels(wt)
    scored = np.intersect1d(np.flatnonzero(np.array([x is not None for x in labels])), test_rows)
    counts = pd.Series(labels[scored]).value_counts()
    classes = sorted(counts.index[counts >= a.min_per_class])
    has_labels = len(classes) >= 2
    if has_labels:
        scored = np.sort(np.concatenate([rng.permutation(scored[labels[scored] == c])[:a.max_per_class] for c in classes]))
        split = wt.split.to_numpy()[scored]
        if {"train", "validation"} <= set(split):          # the dataset's own split (Barkopedia)
            lab_tr, lab_va = scored[split == "train"], scored[split == "validation"]
        else:                                              # 75 / 25 % by individual or recording
            i_tr, _, i_va = split_groups(group_of(wt)[scored], a.seed, (0.75, 0.0, 0.25))
            lab_tr, lab_va = scored[i_tr], scored[i_va]
        lab_all = np.concatenate([lab_tr, lab_va])
        majority = float(pd.Series(labels[lab_all]).value_counts(normalize=True).iloc[0])
        chance = 1 / len(classes)
        log(f"{a.test}: {len(lab_tr)} + {len(lab_va)} labelled windows for the probe, {len(classes)} classes "
            f"(chance {chance:.3f}, majority class {majority:.3f}): {classes}")
    else:   # an unlabelled dataset (DSWP): the map and the word sets are still fitted and measured, nothing is scored
        classes, majority, chance = [], None, None
        lab_tr = lab_va = np.array([], dtype=int)
        lab_all = np.sort(rng.permutation(test_rows)[:20000])
        labels = np.full(len(wt), "-", dtype=object)
        log(f"{a.test}: no labels; label scores (zero-shot, probes, NMI) are skipped")
    class_templates = {"word": "{}", "animal": "a %s {}" % a.animal, "sound": "the sound of a %s {}" % a.animal}

    for ds, k in keep.items():   # which rows of the store's windows.parquet the saved Y matrices hold
        (out_dir / "Y" / ds).mkdir(exist_ok=True)
        np.save(out_dir / "Y" / ds / "store_rows.npy", np.flatnonzero(k))

    # ---------------------------------------------------------------- 1. layer sweep
    report = {"args": vars(a), "dst_layer": dst_layer, "layer_sweep": {}, "maps": {}, "zero_shot": {}, "probe": {}}
    for L in layers:
        X = load(a.fit, a.src, L)
        m, s = fit_ridge_best(X, Cf, tr, va)
        report["layer_sweep"][L] = {"lam": m.info["lam"], "val": s}
        log(f"layer {L:2d}: ridge lam={m.info['lam']:g} val r2={s['r2']:.3f} top1={s['top1']:.3f} top10={s['top10']:.3f}")
    best_layer = max(report["layer_sweep"], key=lambda L: report["layer_sweep"][L]["val"]["top1"])
    lam = report["layer_sweep"][best_layer]["lam"]
    report["best_layer"] = best_layer
    log(f"best source layer: {best_layer}")

    # ---------------------------------------------------------------- 2. maps
    Xf = load(a.fit, a.src, best_layer)
    Xt = Xf if same else load(a.test, a.src, best_layer)
    norm = lambda Z: Z / np.linalg.norm(Z, axis=1, keepdims=True)
    variants = {"clap": (norm(Cf), norm(Ct))}                     # reference: the target space itself
    for kind in [k for k in a.maps.split(",") if k]:
        if kind == "ridge":
            m = projection.ridge(Xf[tr], Cf[tr], lam)
        elif kind.startswith("rrr"):
            m = projection.reduced_rank(Xf[tr], Cf[tr], int(kind[3:]), lam)
        elif kind == "procrustes":
            m = projection.procrustes(Xf[tr], Cf[tr])
        elif kind == "mlp":
            m = projection.mlp(Xf[tr], Cf[tr], Xf[va], Cf[va], lam=lam, seed=a.seed, device=dev)
        elif kind.startswith("u_"):
            # a map found WITHOUT pairs by a separate job (dog_bridge/unpaired.py); needs --plan-run to find it
            from dog_bridge import unpaired
            m = unpaired.find(a.plan_run, kind, dev)
        elif kind in ("mlp2", "mlp2_nce"):
            # a plain two-layer MLP from scratch (width 4096), with the regression loss, or regression + contrastive
            batch = int(min(1024, max(128, len(tr) // 16)))
            m = projection.mlp2(Xf[tr], Cf[tr], Xf[va], Cf[va], hidden=(4096,), nce=0.5 if kind == "mlp2_nce" else 0.0,
                                batch=batch, seed=a.seed, device=dev, name=kind,
                                epochs=int(min(400, max(60, np.ceil(2000 / np.ceil(len(tr) / batch))))))
        elif kind in ("res_nce", "res_nce_only"):
            # the strongest maps of the MLP sweep: an MLP correction on top of ridge, trained with a contrastive
            # term (res_nce: plus the regression loss; res_nce_only: contrastive only, so only directions are right)
            batch = int(min(1024, max(128, len(tr) // 16)))
            m = projection.mlp2(Xf[tr], Cf[tr], Xf[va], Cf[va], hidden=(4096,), ridge_lam=lam, lr=3e-4, dropout=0.5, nce=0.5,
                                loss="cos+mse" if kind == "res_nce" else "", batch=batch, seed=a.seed, device=dev, name=kind,
                                epochs=int(min(400, max(60, np.ceil(2000 / np.ceil(len(tr) / batch))))))
        else:
            raise SystemExit(f"unknown map {kind}")
        Yf, Yt = m.apply(Xf), m.apply(Xt)
        variants[kind] = (Yf, Yt)
        report["maps"][kind] = {"fit_heldout_dogs": projection.score(Yf[te], Cf[te], m.mean_y),
                                "test_dataset": projection.score(Yt[test_rows], Ct[test_rows], m.mean_y),
                                **{k: v for k, v in m.info.items() if np.isscalar(v)}}
        s1, s2 = report["maps"][kind]["fit_heldout_dogs"], report["maps"][kind]["test_dataset"]
        log(f"map {kind:10s} held-out groups r2={s1['r2']:.3f} top1={s1['top1']:.3f} | {a.test} r2={s2['r2']:.3f} "
            f"top1={s2['top1']:.3f} top10={s2['top10']:.3f}")
        arrays = {k: v for k, v in m.info.items() if isinstance(v, np.ndarray)}
        arrays.update({f"state.{k}": v for k, v in m.info.get("state", {}).items()})
        np.savez(out_dir / "maps" / f"{kind}.npz", mean_x=m.mean_x, std_x=m.std_x, mean_y=m.mean_y, **arrays)
        for ds, Y in ({a.fit: Yf, a.test: Yt}).items():
            (out_dir / "Y" / ds).mkdir(exist_ok=True)
            np.save(out_dir / "Y" / ds / f"{kind}.npy", Y.astype(np.float16))

    # ---------------------------------------------------------------- 3. zero-shot and probes on the embeddings
    if has_labels:
        try:
            from hackatum.encoders.text import clap as text_clap
            enc = text_clap.load(device=dev, variant=a.dst)
            class_text = {p: enc.embed([t.format(c) for c in classes]) for p, t in class_templates.items()}
            np.savez(out_dir / "class_text.npz", classes=np.array(classes), **class_text)
            del enc
        except Exception as e:  # the experiment still runs without the text tower (e.g. in an env without transformers)
            log(f"zero-shot skipped: {type(e).__name__}: {e}")
            class_text = {}
        for yname, (_, Yt) in variants.items():
            mu = Yt.mean(0)
            raw, cen = selection.prepare(Yt[lab_all], 0 * mu, dev), selection.prepare(Yt[lab_all], mu, dev)
            zs = {}
            for p, C in class_text.items():
                zs[p] = {"raw": metrics.zero_shot(raw, selection.prepare(C, 0 * C[0], dev), labels[lab_all], classes),
                         "centred": metrics.zero_shot(cen, selection.prepare(C, C.mean(0), dev), labels[lab_all], classes)}
            report["zero_shot"][yname] = zs
            report["probe"][yname] = {**metrics.probe((Yt - mu)[lab_tr], labels[lab_tr], (Yt - mu)[lab_va], labels[lab_va],
                                                      device=dev),
                                      "cv_acc": metrics.probe_cv((Yt - mu)[lab_all], labels[lab_all], seed=a.seed, device=dev)}
            zs_txt = ", ".join(f"{p} {v['raw']:.3f}/{v['centred']:.3f}" for p, v in zs.items())
            log(f"{yname:10s} probe acc={report['probe'][yname]['acc']:.3f} cv={report['probe'][yname]['cv_acc']:.3f} | "
                f"zero-shot raw/centred: {zs_txt}")
        report["probe"][f"{a.src}_L{best_layer}"] = {
            **metrics.probe(Xt[lab_tr], labels[lab_tr], Xt[lab_va], labels[lab_va], device=dev),
            "cv_acc": metrics.probe_cv(Xt[lab_all], labels[lab_all], seed=a.seed, device=dev)}
        log(f"{a.src} layer {best_layer} probe acc={report['probe'][f'{a.src}_L{best_layer}']['acc']:.3f} "
            f"cv={report['probe'][f'{a.src}_L{best_layer}']['cv_acc']:.3f} (chance {chance:.3f})")
    report.update(chance=chance, majority=majority, has_labels=has_labels, classes=classes, n_probe_train=len(lab_tr),
                  n_probe_validation=len(lab_va), n_fit_windows=len(wf), n_fit_groups=int(len(np.unique(groups))),
                  rows_kept={ds: int(k.sum()) for ds, k in keep.items()})
    (run_dir / "projection.json").write_text(json.dumps(report, indent=1, default=str))

    # ---------------------------------------------------------------- 4. word selection
    sel_rows = rng.permutation(tr)[:a.n_select]
    half = torch.as_tensor(np.isin(groups[sel_rows], np.unique(groups[sel_rows])[::2]), device=dev)
    ev_fit = rng.permutation(te)[:20000]
    rows, chosen, lifts, extras, clusters = [], {}, {}, {}, {}
    kmid = ks[len(ks) // 2]
    ix = lambda idx: torch.as_tensor(np.asarray(idx), device=dev)
    # k-means in the SOURCE space (dog2vec, standardised with training statistics), once per cluster count
    mx, sx = Xf[tr].mean(0), Xf[tr].std(0) + 1e-6
    tt = lambda Z: torch.as_tensor((Z - mx) / sx, dtype=torch.float32, device=dev)
    src = {}
    for K in [int(k) for k in a.src_ks.split(",") if k]:
        C, assign = selection.kmeans_euclid(tt(Xf[sel_rows]), K, a.seed)
        test_assign = selection.assign_euclid(tt(Xt[lab_all]), C).cpu().numpy()
        src[K] = (assign, test_assign)
        report.setdefault("source_clusters", {})[K] = {
            "nmi_with_labels": metrics.nmi(labels[lab_all], test_assign) if has_labels else None,
            "sizes_fit": torch.bincount(assign, minlength=K).tolist(),
            "sizes_test": np.bincount(test_assign, minlength=K).tolist()}
        log(f"source k-means K={K}: NMI with {a.test} labels {report['source_clusters'][K]['nmi_with_labels']}")
    (run_dir / "projection.json").write_text(json.dumps(report, indent=1, default=str))

    y_lab = labels[lab_all]
    n_tr = len(lab_tr)
    T_rel = store.vocab(a.vocab, a.relevance_prompt, a.dst)[0]   # prompt used to rank words by closeness to the audio
    for prompt in a.prompts.split(","):
        T, words = store.vocab(a.vocab, prompt, a.dst)
        Tb_raw, bwords = store.vocab(a.baseline_vocab, prompt, a.dst)
        all_words = words.word.to_numpy()
        for yname, (Yf, Yt) in variants.items():
            mu_f, mu_t = Yf[tr].mean(0), Yt.mean(0)   # each dataset is centred with its own mean (no labels needed)
            Ysel = selection.prepare(Yf[sel_rows], mu_f, dev)
            Yev = {"fit": selection.prepare(Yf[ev_fit], mu_f, dev), "test": selection.prepare(Yt[test_rows], mu_t, dev)}
            Ylab = selection.prepare(Yt[lab_all], mu_t, dev)
            for cset in a.cand_sets.split(","):
                cand = store.filter_words(words, **store.CANDIDATE_SETS[cset])
                if cset == "wn_rel":      # the words CLAP itself places closest to these barks (uncentred cosine)
                    rel = T_rel[cand] @ (mu_f / np.linalg.norm(mu_f))
                    cand = cand[np.argsort(-rel)[:store.RELEVANT_TOP]]
                cand_words = all_words[cand]
                mean_t = T[cand].mean(0)                       # text is centred with the candidate set's own mean
                Tc, Tb = selection.prepare(T[cand], mean_t, dev), selection.prepare(Tb_raw, mean_t, dev)
                tag = f"{prompt}/{cset}/{yname}"

                def evaluate(Tsel, with_probe=True, cv=True):
                    r = {}
                    for part, Y in Yev.items():   # fit = held-out dogs of the fit dataset, test = the test dataset
                        r.update({f"{k}_{part}": v for k, v in metrics.coverage(Y @ Tsel.T).items()})
                    F = Ylab @ Tsel.T
                    if has_labels:
                        r["nmi"] = metrics.nmi(y_lab, F.argmax(1).cpu().numpy())
                    if with_probe and has_labels:
                        Fn = F.cpu().numpy()
                        r["probe_acc"] = metrics.probe(Fn[:n_tr], y_lab[:n_tr], Fn[n_tr:], y_lab[n_tr:], device=dev)["acc"]
                        if cv:   # 5 more fits: only for the rows the summary compares
                            r["probe_cv"] = metrics.probe_cv(Fn, y_lab, seed=a.seed, device=dev)
                    return r

                def add(algo, k, r, **kw):
                    rows.append({"prompt": prompt, "cands": cset, "y": yname, "algo": algo, "k": k, **r, **kw})

                sel, extras[tag] = run_algos(Ysel, Tc, ks, a.seed, a.splice_lam, log)
                sel_a, _ = run_algos(Ysel[half], Tc, [kmid], a.seed, a.splice_lam, lambda *_: None)
                sel_b, _ = run_algos(Ysel[~half], Tc, [kmid], a.seed, a.splice_lam, lambda *_: None)
                for algo, by_k in sel.items():
                    for k, idx in by_k.items():
                        sa, sb = set(sel_a[algo][kmid]), set(sel_b[algo][kmid])
                        add(algo, k, evaluate(Tc[ix(idx)], cv=k == kmid and algo == "facility"),
                            stability=len(sa & sb) / len(sa | sb) if k == kmid else None)
                        chosen[f"{tag}/{algo}/{k}"] = cand_words[idx].tolist()
                for K, (assign, test_assign) in src.items():   # source-space clusters, named by their nearest words
                    Sc, near = selection.name_clusters(Ysel, assign, Tc)
                    one = linear_sum_assignment(-Sc.cpu().numpy())[1]            # one distinct word per cluster
                    union3 = np.unique(near[:, :3].cpu().numpy())                  # 3 nearest words per cluster, merged
                    for algo, idx in (("src_kmeans", one), ("src_kmeans_nn3", union3)):
                        add(algo, len(idx), evaluate(Tc[ix(idx)], cv=algo == "src_kmeans" and K == kmid), clusters=K)
                        chosen[f"{tag}/{algo}/K{K}"] = cand_words[idx].tolist()
                    top = []
                    for c in range(K):
                        lab_c = y_lab[test_assign == c]
                        vals, counts = np.unique(lab_c, return_counts=True) if len(lab_c) else (np.array(["-"]), np.array([0]))
                        top.append({"cluster": c, "n_fit": int((assign == c).sum()), "n_test": int(len(lab_c)),
                                    "words": [(cand_words[j], round(float(Sc[c, j]), 3)) for j in near[c].tolist()],
                                    "assigned_word": cand_words[one[c]],
                                    "top_label": str(vals[counts.argmax()]) if has_labels else None,
                                    "top_label_share": round(float(counts.max() / max(len(lab_c), 1)), 3) if has_labels else None})
                    clusters[f"{tag}/K{K}"] = top
                for k in ks:                                  # null: random candidate words, mean of 3 draws
                    rs = [evaluate(Tc[ix(selection.random_words(len(cand), k, a.seed + i))], cv=k == kmid and i == 0)
                          for i in range(3)]
                    add("random", k, {m: float(np.mean([r[m] for r in rs if m in r])) for m in rs[0]})
                add("handmade", len(bwords), evaluate(Tb))
                add("all_candidates", len(cand), evaluate(Tc, with_probe=len(cand) <= 2500, cv=False))
                for algo, Tsel, ws in (("facility", Tc[ix(sel["facility"][kmid])], cand_words[sel["facility"][kmid]].tolist()),
                                       ("handmade", Tb, bwords.word.tolist())):
                    if has_labels:
                        lifts[f"{tag}/{algo}"] = metrics.lift_table(Ylab @ Tsel.T, y_lab, ws)
                last = [r for r in rows if (r["prompt"], r["cands"], r["y"]) == (prompt, cset, yname)
                        and (r["k"] in (kmid, len(bwords)) or r.get("clusters") == kmid)]
                log(f"  {tag} ({len(cand)} candidates): " + "; ".join(
                    f"{r['algo']} cov={r['coverage_test']:.3f} cv={r.get('probe_cv') or float('nan'):.3f}" for r in last))
                log(f"    facility: {', '.join(chosen[f'{tag}/facility/{kmid}'][:30])}")
                log(f"    src_kmeans K={min(src)}: {', '.join(chosen[f'{tag}/src_kmeans/K{min(src)}'])}")
                del Tc
    pd.DataFrame(rows).to_csv(run_dir / "results.csv", index=False)
    (run_dir / "selections.json").write_text(json.dumps(chosen, indent=1))
    (run_dir / "lifts.json").write_text(json.dumps(lifts, indent=1))
    (run_dir / "clusters.json").write_text(json.dumps(clusters, indent=1))
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    (run_dir / "run.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "git_commit": commit, "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "host": os.uname().nodename, "seconds": round(time.time() - t0), "large_outputs": str(out_dir),
        "selection_extras": extras, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
    log(f"done: {run_dir} and {out_dir}")


if __name__ == "__main__":
    main()
