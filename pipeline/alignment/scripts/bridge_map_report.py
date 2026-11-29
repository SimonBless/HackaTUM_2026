"""Map report for one bridge run: how good is the map from the audio model into the CLAP audio space?

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -s pipeline/alignment/scripts/bridge_map_report.py --run 2026-11-28_bridge_dswp_wham

Everything here is about audio -> audio: no words are involved. For the run's dataset and audio model (best layer
from runs/<run>/projection.json, same split of individuals as dog_bridge.py) it fits every map we have on the
training clips and scores each on held-out clips:

    top1 / top5 / top10   the mapped clip finds its own CLAP embedding among the held-out clips
    median rank, MRR      where its own clip lands on average
    cos, r2               closeness of the mapped embedding to the true CLAP embedding

plus: the layer sweep, a learning curve (does more data help?), where the map fails (by cluster of the audio
model's space), the label probe when the dataset has labels, results of the unpaired methods run separately
(vec2vec, NGMA), and listening examples: for a few held-out query clips, the clips each map retrieves.

Writes HK_FLEET_PUBLISH/bridge_maps/<run>.json (+ index.json) and audio / spectrograms under
HK_FLEET_PUBLISH/bridge_examples/<run>/; shown by the dashboard page /bridge_maps. A copy of the JSON without the
media goes to runs/<run>/map_report.json.
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.append(str(HERE.parent))

import bridge_plan  # noqa: E402
from dog_bridge import metrics, projection, selection, store  # noqa: E402
from dog_bridge import mini_vec2vec as mv  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / f"{name.split('__')[0]}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


db = _load("dog_bridge__script")
ex = _load("bridge_examples__script")
KS = (1, 2, 5, 10, 20, 50, 100)


def unit(Z):
    return (Z / np.linalg.norm(Z, axis=1, keepdims=True)).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--queries", type=int, default=8)
    ap.add_argument("--retrieved", type=int, default=3)
    ap.add_argument("--pool", type=int, default=3000, help="at most this many held-out clips form the retrieval pool")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-media", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    os.umask(0o002)
    t0 = time.time()
    log = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
    dev = a.device
    r = next(x for x in bridge_plan.plan() if x["name"] == a.run)
    rep = json.loads((bridge_plan.RUNS / a.run / "projection.json").read_text())
    layer, dst_layer, same = int(rep["best_layer"]), int(rep["dst_layer"]), r["fit"] == r["test"]
    w = store.windows(r["fit"], r["window"])
    keep = db.has_call(w) if r["rows"] == "calls" else np.ones(len(w), bool)
    w = w[keep].reset_index(drop=True)
    X = store.audio(r["fit"], r["window"], r["src"], layer)[keep]
    C = store.audio(r["fit"], r["window"], r["dst"], dst_layer)[keep]
    groups = w.caller_id.where(w.caller_id.notna(), w.key).to_numpy()
    tr, va, te = db.split_groups(groups, a.seed)
    rng = np.random.default_rng(a.seed)
    pool = np.sort(rng.permutation(te)[:a.pool])            # held-out clips: queries and retrieval pool
    lam = float(rep["layer_sweep"][str(layer)]["lam"])
    Cn = unit(C)
    log(f"{a.run}: {r['src']} layer {layer} (d={X.shape[1]}) -> {r['dst']} (d={C.shape[1]}); train {len(tr)}, "
        f"validation {len(va)}, held out {len(te)} ({len(pool)} scored)")

    def ranks(Y, mean_y):
        """Rank (1 = best) of every pool clip's own CLAP embedding given its mapped embedding Y[pool]."""
        P, T = selection.prepare(Y, mean_y, dev), selection.prepare(Cn[pool], mean_y, dev)
        S = P @ T.T
        return (S > S.diag()[:, None]).sum(1).cpu().numpy() + 1, S.diag().cpu().numpy(), S

    def measure(Y, mean_y):
        rk, cos, _ = ranks(Y, mean_y)
        r2 = 1 - ((Y - Cn[pool]) ** 2).sum() / ((Cn[pool] - Cn[pool].mean(0)) ** 2).sum()
        return {"top1": float((rk == 1).mean()), "top5": float((rk <= 5).mean()), "top10": float((rk <= 10).mean()),
                "median_rank": float(np.median(rk)), "mrr": float((1 / rk).mean()), "cos": float(cos.mean()), "r2": float(r2),
                "cdf": {str(k): float((rk <= k).mean()) for k in KS}}

    # ---------------------------------------------------------------- supervised maps (fitted with pairs)
    batch = int(min(1024, max(128, len(tr) // 16)))
    epochs = int(min(400, max(60, np.ceil(2000 / np.ceil(len(tr) / batch)))))
    common = dict(epochs=epochs, batch=batch, seed=a.seed, device=dev)
    fits = [
        ("ridge", "Ridge", "linear", "least squares with an L2 penalty", lambda: projection.ridge(X[tr], C[tr], lam)),
        ("rrr32", "Reduced rank 32", "linear", "ridge restricted to its 32 strongest output directions",
         lambda: projection.reduced_rank(X[tr], C[tr], 32, lam)),
        ("rrr128", "Reduced rank 128", "linear", "ridge restricted to 128 output directions",
         lambda: projection.reduced_rank(X[tr], C[tr], 128, lam)),
        ("procrustes", "Rotation (Procrustes)", "linear", "rotation and one scale only: keeps the audio model's geometry",
         lambda: projection.procrustes(X[tr], C[tr])),
        ("mlp2", "Two-layer MLP", "non-linear", "from scratch, width 4096, regression loss",
         lambda: projection.mlp2(X[tr], C[tr], X[va], C[va], hidden=(4096,), name="mlp2", **common)),
        ("mlp2_nce", "Two-layer MLP + contrastive", "non-linear", "from scratch, width 4096, regression + contrastive loss",
         lambda: projection.mlp2(X[tr], C[tr], X[va], C[va], hidden=(4096,), nce=0.5, name="mlp2_nce", **common)),
        ("res", "Ridge + MLP correction", "non-linear", "MLP learns a correction to the ridge map, regression loss",
         lambda: projection.mlp2(X[tr], C[tr], X[va], C[va], hidden=(4096,), ridge_lam=lam, lr=3e-4, dropout=0.5, name="res", **common)),
        ("res_nce", "Ridge + MLP correction + contrastive", "non-linear",
         "correction to ridge, regression + contrastive loss (strongest recipe of the sweep)",
         lambda: projection.mlp2(X[tr], C[tr], X[va], C[va], hidden=(4096,), ridge_lam=lam, lr=3e-4, dropout=0.5, nce=0.5,
                                 name="res_nce", **common)),
        ("res_nce_only", "Ridge + MLP correction, contrastive only", "non-linear",
         "correction to ridge trained only to pick the own clip: direction is right, length is not CLAP's",
         lambda: projection.mlp2(X[tr], C[tr], X[va], C[va], hidden=(4096,), ridge_lam=lam, lr=3e-4, dropout=0.5, nce=0.5,
                                 loss="", name="res_nce_only", **common)),
    ]
    maps, fitted = [], {}
    for key, title, kind, note, make in fits:
        t = time.time()
        m = make()
        fitted[key] = m
        row = {"key": key, "title": title, "kind": kind, "pairs": True, "note": note, **measure(m.apply(X[pool]), m.mean_y),
               "val_top1": projection.score(m.apply(X[va]), C[va], m.mean_y, n_retrieval=a.pool)["top1"],
               "best_epoch": m.info.get("best_epoch"), "epochs": epochs if "best_epoch" in m.info else None,
               "seconds": round(time.time() - t, 1)}
        maps.append(row)
        log(f"  {title:42s} top1 {row['top1']:.3f} top10 {row['top10']:.3f} median rank {row['median_rank']:.0f} cos {row['cos']:.3f} r2 {row['r2']:.3f}")
    best = max((m for m in maps if m["pairs"]), key=lambda m: m["val_top1"])["key"]

    # ---------------------------------------------------------------- unpaired: mini-vec2vec here, others from their runs
    g = np.unique(groups[tr])
    g = g[rng.permutation(len(g))]
    in_a = np.isin(groups[tr], g[::2])
    rows_a, rows_b = tr[in_a][:50000], tr[~in_a][:50000]
    mx, mc = X[rows_a].mean(0), Cn[rows_b].mean(0)
    A0, B0 = unit(X[rows_a] - mx), unit(Cn[rows_b] - mc)
    T_ = lambda Z: torch.as_tensor(np.ascontiguousarray(Z), dtype=torch.float32, device=dev)
    for how in ("pad", "pca"):
        if how == "pca" and X.shape[1] <= C.shape[1]:
            continue
        A, B, cut, P = mv.lift(A0, B0, how)
        Xe = unit(unit(X[pool] - mx) @ P) if P is not None else np.pad(unit(X[pool] - mx), ((0, 0), (0, A.shape[1] - A0.shape[1])))
        Wm, _ = mv.fit(T_(A), T_(B), seed=a.seed, log=lambda *_: None)
        Y = (T_(Xe) @ Wm)[:, :cut]
        Y = torch.nn.functional.normalize(Y, dim=1).cpu().numpy() + mc      # a unit direction around the target mean
        row = {"key": f"miniv2v_{how}", "title": f"mini-vec2vec ({'zero-padded CLAP' if how == 'pad' else 'PCA of the audio model'})",
               "kind": "unpaired", "pairs": False, "note": f"no pairs: {len(rows_a)} audio-model and {len(rows_b)} CLAP "
               "embeddings of different clips; rotation found from cluster structure", **measure(Y, mc)}
        maps.append(row)
        log(f"  {row['title']:42s} top1 {row['top1']:.3f} top10 {row['top10']:.3f} median rank {row['median_rank']:.0f}")
    external = []
    for f in sorted(bridge_plan.RUNS.glob("2026-11-29_v2v_*/result.json")):
        x = json.loads(f.read_text())
        if x["run"] == a.run and not x["sanity"]:
            external.append({"method": "vec2vec (adversarial, no pairs)", "run": x["name"], "rows": x["rows"], "seed": x["seed"],
                             "n_unpaired": x["n_unpaired"], "steps": x["steps"], **x["final"],
                             "best_seen_top1": x["best_seen_with_pairs"]["top1"]})
    import pandas as pd
    for f in sorted(list(bridge_plan.RUNS.glob("2026-11-29_ngma_*/results.csv")) + list(bridge_plan.RUNS.glob("2026-11-29_miniv2v_*/results.csv"))):
        d = pd.read_csv(f)
        if "final" not in d:                                  # files written before the column existed
            d["final"] = d["method"].str.contains("refine 2|WITH pairs|floor")
        d = d[~d["method"].str.contains("WITH pairs|floor")]
        d = d[(d.run == a.run) & (d["final"] == True) & (~d.sanity) & (d.seed >= 0)]   # noqa: E712
        for _, x in d.iterrows():
            external.append({"method": x["method"].split(",")[0] + " (no pairs)", "run": f.parent.name, "rows": x["rows"],
                             "seed": int(x["seed"]), "n_unpaired": [int(x["n_a"]), int(x["n_b"])], "lift": x["lift"],
                             "top1": float(x["top1"]), "top10": float(x["top10"]), "cos": float(x["cos"])})

    # ---------------------------------------------------------------- learning curve: does more data help?
    curve = []
    for frac in (0.1, 0.25, 0.5, 1.0):
        sub = np.sort(rng.permutation(tr)[:max(50, int(frac * len(tr)))])
        b = int(min(1024, max(64, len(sub) // 16)))
        e = int(min(400, max(60, np.ceil(2000 / np.ceil(len(sub) / b)))))
        m1 = projection.ridge(X[sub], C[sub], lam)
        m2 = projection.mlp2(X[sub], C[sub], X[va], C[va], hidden=(4096,), ridge_lam=lam, lr=3e-4, dropout=0.5, nce=0.5,
                             epochs=e, batch=b, seed=a.seed, device=dev)
        curve.append({"n_train": int(len(sub)), "ridge": measure(m1.apply(X[pool]), m1.mean_y)["top1"],
                      "res_nce": measure(m2.apply(X[pool]), m2.mean_y)["top1"]})
        log(f"  learning curve n={len(sub)}: ridge {curve[-1]['ridge']:.3f}, ridge+MLP+contrastive {curve[-1]['res_nce']:.3f}")

    # ---------------------------------------------------------------- where it fails: clusters of the audio model's space
    mxs, sxs = X[tr].mean(0), X[tr].std(0) + 1e-6
    tt = lambda Z: torch.as_tensor((Z - mxs) / sxs, dtype=torch.float32, device=dev)
    cent, assign_tr = selection.kmeans_euclid(tt(X[tr]), 10, a.seed)
    Xp = tt(X[pool])
    dist = (Xp ** 2).sum(1)[:, None] + (cent ** 2).sum(1)[None] - 2 * Xp @ cent.T
    assign = dist.argmin(1).cpu().numpy()
    rk = {k: ranks(fitted[k].apply(X[pool]), fitted[k].mean_y) for k in {best, "ridge"}}
    dur = w.duration_s.to_numpy()[pool] if "duration_s" in w else np.zeros(len(pool))
    clusters = [{"id": int(c), "n_train": int((assign_tr == c).sum()), "n_scored": int((assign == c).sum()),
                 "median_seconds": float(np.median(dur[assign == c])) if (assign == c).any() else None,
                 **{f"top1_{k}": float((rk[k][0][assign == c] == 1).mean()) if (assign == c).any() else None for k in rk}}
                for c in np.argsort(-np.bincount(assign, minlength=10))]

    # ---------------------------------------------------------------- labels (when the dataset has them)
    labels_block = None
    if same:
        bm = _load("bridge_mlp__script")
        test_rows = np.setdiff1d(np.arange(len(w)), tr)
        labels, lab_tr, lab_va = bm.scored_rows(w, test_rows, np.random.default_rng(a.seed), a.seed)
        if lab_tr is not None:
            def probe(Z):
                return metrics.probe(Z[lab_tr], labels[lab_tr], Z[lab_va], labels[lab_va], device=dev)["acc"]
            lab_all = np.concatenate([lab_tr, lab_va])
            labels_block = {"n": [int(len(lab_tr)), int(len(lab_va))], "classes": sorted(set(labels[lab_all])),
                            "majority": float(pd.Series(labels[lab_all]).value_counts(normalize=True).iloc[0]),
                            "audio_model": probe(X), "clap": probe(Cn - Cn.mean(0)),
                            "maps": {k: probe(fitted[k].apply(X) - fitted[k].mean_y) for k in fitted}}

    # ---------------------------------------------------------------- listen: what does each map retrieve?
    media = bridge_plan.PUBLISH / "bridge_examples" / a.run
    written = {}

    def clip(i):
        """Audio + spectrogram of pool clip i (written once); returns its record."""
        if i in written:
            return written[i]
        row = w.iloc[pool[i]]
        stem = f"{row.key}" + (f"_{int(row.t0)}" if row.t1 > row.t0 else "")
        rec = {"key": stem, "seconds": round(float(row.duration_s), 2) if "duration_s" in w else None,
               "audio": f"bridge_examples/{a.run}/{stem}.wav", "spec": f"bridge_examples/{a.run}/{stem}.png"}
        if not a.no_media:
            media.mkdir(parents=True, exist_ok=True)
            wave, sr = ex.read_window(r["fit"], row)
            if sr > 48000:                                   # browsers: keep listening copies at 48 kHz or below
                step = int(np.ceil(sr / 48000))
                wave, sr = wave[::step], sr // step
            peak = float(np.abs(wave).max()) or 1.0
            sf.write(media / f"{stem}.wav", (wave / peak * 0.9).astype(np.float32), sr, subtype="PCM_16")
            ex.spectrogram_png(wave, sr, media / f"{stem}.png")
            rec["sample_rate"] = sr
        written[i] = rec
        return rec

    show = [best, "ridge"] if best != "ridge" else ["ridge"]
    sims = {k: rk[k][2] for k in show}
    Tc = selection.prepare(Cn[pool], Cn[tr].mean(0), dev)
    clap_self = Tc @ Tc.T
    clap_self.fill_diagonal_(-2)
    big = [c["id"] for c in clusters if c["n_scored"] > 0][:a.queries]
    queries = []
    for c in big:
        mine = np.flatnonzero(assign == c)
        q = int(mine[np.argmin(dist[mine, c].cpu().numpy())])
        rows = []
        for k in show:
            top = sims[k][q].topk(a.retrieved).indices.tolist()
            rows.append({"map": k, "own_rank": int(rk[k][0][q]),
                         "retrieved": [{**clip(j), "similarity": round(float(sims[k][q, j]), 3), "is_own": j == q} for j in top]})
        top = clap_self[q].topk(a.retrieved).indices.tolist()
        rows.append({"map": "clap_reference", "own_rank": None,
                     "retrieved": [{**clip(j), "similarity": round(float(clap_self[q, j]), 3), "is_own": False} for j in top]})
        queries.append({"cluster": int(c), "query": clip(q), "rows": rows})

    out = {"run": a.run, "dataset": r["fit"], "animal": r["animal"], "window": r["window"], "rows": r["rows"], "src": r["src"],
           "dst": r["dst"], "fits": r["fits"], "layer": layer, "n_layers": len(rep["layer_sweep"]), "d_src": int(X.shape[1]),
           "d_dst": int(C.shape[1]), "n_train": int(len(tr)), "n_validation": int(len(va)), "n_held_out": int(len(te)),
           "n_scored": int(len(pool)), "chance_top1": 1 / len(pool), "maps": maps, "best": best, "external": external,
           "layer_sweep": [{"layer": int(L), "val_top1": v["val"]["top1"]} for L, v in sorted(rep["layer_sweep"].items(), key=lambda kv: int(kv[0]))],
           "learning_curve": curve, "clusters": clusters, "labels": labels_block, "queries": queries, "ks": list(KS),
           "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": os.uname().nodename, "seconds": round(time.time() - t0)}
    pub = bridge_plan.PUBLISH / "bridge_maps"
    pub.mkdir(parents=True, exist_ok=True)
    bridge_plan.write_atomic(pub / f"{a.run}.json", json.dumps(out))
    (bridge_plan.RUNS / a.run / "map_report.json").write_text(json.dumps(out, indent=1))
    index = []
    for f in sorted(pub.glob("2*.json")):
        if f.name.endswith(".vocab.json"):      # the vocabulary exports of bridge_vocab_report.py live in the same folder
            continue
        x = json.loads(f.read_text())
        b = next(m for m in x["maps"] if m["key"] == x["best"])
        index.append({"run": x["run"], "dataset": x["dataset"], "src": x["src"], "animal": x["animal"], "best": b["title"],
                      "best_top1": b["top1"], "ridge_top1": next(m["top1"] for m in x["maps"] if m["key"] == "ridge"),
                      "n_train": x["n_train"], "generated": x["generated"]})
    bridge_plan.write_atomic(pub / "index.json", json.dumps(index))
    log(f"done: best map {best}; {pub / (a.run + '.json')}, {len(written)} clips in {media}")


if __name__ == "__main__":
    main()
