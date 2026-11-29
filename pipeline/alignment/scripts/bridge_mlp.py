"""Which non-linear map from an audio model into the CLAP space works best? A sweep of MLP settings against ridge.

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -s pipeline/alignment/scripts/bridge_mlp.py --name 2026-11-28_bridge-mlp            # every run of the plan whose inputs exist
    $PY -s pipeline/alignment/scripts/bridge_mlp.py --name smoke --only zebra_finch --quick

For every run of the bridge plan (pipeline/alignment/configs/bridge_plan.yaml) that already has its embeddings and
a best source layer (runs/<run>/projection.json), it uses the same split of individuals as dog_bridge.py, fits each
map on the training individuals and scores it on individuals it never saw:

    top1 / top10   the mapped embedding finds its own clip's CLAP embedding among 3000 clips
    r2, cos        how close the mapped embedding is to the CLAP embedding
    probe          accuracy of a linear probe for the dataset's labels on the mapped embedding (unseen individuals)
    transfer_top1  top1 on the test dataset when it differs from the fit dataset (DogSpeak -> Barkopedia)

Output: pipeline/alignment/runs/<name>/results.csv (one row per run x map) and summary.md.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))   # pipeline/alignment: the dog_bridge package
sys.path.append(str(HERE.parent))          # scripts: bridge_plan (after the package, the script dog_bridge.py shares its name)

import importlib.util  # noqa: E402

import bridge_plan  # noqa: E402
from dog_bridge import metrics, projection, store  # noqa: E402

_spec = importlib.util.spec_from_file_location("dog_bridge_script", HERE.parent / "dog_bridge.py")
db = importlib.util.module_from_spec(_spec)   # the experiment script: its split and label rules are reused here
_spec.loader.exec_module(db)

# name -> arguments of projection.mlp2 (ridge and the current ridge+residual map are always included)
CONFIGS = {
    "mlp2_h1024": dict(hidden=(1024,)),
    "mlp2_h2048": dict(hidden=(2048,)),
    "mlp2_h4096": dict(hidden=(4096,)),
    "mlp2_h2048_drop0.3": dict(hidden=(2048,), dropout=0.3),
    "mlp2_h2048_wd0.1": dict(hidden=(2048,), weight_decay=0.1),
    "mlp2_h2048_mse": dict(hidden=(2048,), loss="mse"),
    "mlp2_h2048_nce": dict(hidden=(2048,), nce=0.5),
    "mlp2_h4096_nce": dict(hidden=(4096,), nce=0.5),
    "mlp2_h4096_nce_drop0.3": dict(hidden=(4096,), nce=0.5, dropout=0.3),
    "mlp3_h2048x2": dict(hidden=(2048, 2048)),
    "mlp3_h2048x2_nce": dict(hidden=(2048, 2048), nce=0.5),
    "res_h2048": dict(hidden=(2048,), ridge_lam=100.0, lr=3e-4),
    "res_h2048_nce": dict(hidden=(2048,), ridge_lam=100.0, lr=3e-4, nce=0.5),
    "res_h4096_nce_drop0.3": dict(hidden=(4096,), ridge_lam=100.0, lr=3e-4, nce=0.5, dropout=0.3),
}
QUICK = ("mlp2_h2048", "mlp2_h2048_nce", "res_h2048_nce")
# second round (--set followup): around the best setting of the first round, ridge + residual MLP + contrastive term
_BEST = dict(hidden=(4096,), ridge_lam=100.0, lr=3e-4, nce=0.5, dropout=0.3)
FOLLOWUP = {
    "res_h4096_nce_drop0.3": _BEST,
    "res_h4096_nce_drop0.3_e150": {**_BEST, "epochs": 150},
    "res_h4096_nce_drop0.3_e300": {**_BEST, "epochs": 300},
    "res_h8192_nce_drop0.3_e150": {**_BEST, "hidden": (8192,), "epochs": 150},
    "res_h4096_nce1.0_drop0.3_e150": {**_BEST, "nce": 1.0, "epochs": 150},
    "res_h4096_nce_t0.02_drop0.3_e150": {**_BEST, "temperature": 0.02, "epochs": 150},
    "res_h4096_nce_t0.1_drop0.3_e150": {**_BEST, "temperature": 0.1, "epochs": 150},
    "res_h4096_nce_drop0.5_e150": {**_BEST, "dropout": 0.5, "epochs": 150},
    "res_h4096x2_nce_drop0.3_e150": {**_BEST, "hidden": (4096, 4096), "epochs": 150},
    "res_h4096_nceonly_drop0.3_e150": {**_BEST, "loss": "", "epochs": 150},
}


def scored_rows(wt, test_rows, rng, seed, min_per_class=10, max_per_class=2000):
    """Labelled rows of the test dataset split for the probe, as in dog_bridge.py."""
    labels = db.window_labels(wt)
    scored = np.intersect1d(np.flatnonzero(np.array([x is not None for x in labels])), test_rows)
    counts = pd.Series(labels[scored]).value_counts()
    classes = sorted(counts.index[counts >= min_per_class])
    if len(classes) < 2:
        return labels, None, None
    scored = np.sort(np.concatenate([rng.permutation(scored[labels[scored] == c])[:max_per_class] for c in classes]))
    split = wt.split.to_numpy()[scored]
    if {"train", "validation"} <= set(split):
        return labels, scored[split == "train"], scored[split == "validation"]
    group = wt.caller_id.where(wt.caller_id.notna(), wt.key).to_numpy()[scored]
    i_tr, _, i_va = db.split_groups(group, seed, (0.75, 0.0, 0.25))
    return labels, scored[i_tr], scored[i_va]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--only", default="", help="comma-separated substrings of run names to keep")
    ap.add_argument("--quick", action="store_true", help="three configurations only")
    ap.add_argument("--set", default="first", choices=["first", "followup"], help="which list of configurations")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--min-steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    os.umask(0o002)
    out = bridge_plan.RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
    rows = []
    for r in bridge_plan.plan():
        pj = bridge_plan.RUNS / r["name"] / "projection.json"
        if (a.only and not any(s in r["name"] for s in a.only.split(","))) or not pj.exists():
            continue
        rep = json.loads(pj.read_text())
        layer, same, rng = int(rep["best_layer"]), r["fit"] == r["test"], np.random.default_rng(a.seed)
        keep = {}
        for ds in {r["fit"], r["test"]}:
            w = store.windows(ds, r["window"])
            keep[ds] = db.has_call(w) if r["rows"] == "calls" else np.ones(len(w), bool)
        load = lambda ds, model, L: store.audio(ds, r["window"], model, L)[keep[ds]]
        wf = store.windows(r["fit"], r["window"])[keep[r["fit"]]].reset_index(drop=True)
        wt = wf if same else store.windows(r["test"], r["window"])[keep[r["test"]]].reset_index(drop=True)
        dst_layer = int(rep["dst_layer"])
        Xf, Cf = load(r["fit"], r["src"], layer), load(r["fit"], r["dst"], dst_layer)
        Xt, Ct = (Xf, Cf) if same else (load(r["test"], r["src"], layer), load(r["test"], r["dst"], dst_layer))
        groups = wf.caller_id.where(wf.caller_id.notna(), wf.key).to_numpy()
        tr, va, te = db.split_groups(groups, a.seed)
        test_rows = np.setdiff1d(np.arange(len(wt)), tr) if same else np.arange(len(wt))
        labels, lab_tr, lab_va = scored_rows(wt, test_rows, rng, a.seed)
        lam = float(rep["layer_sweep"][str(layer)]["lam"])
        log(f"{r['name']}: {r['src']} layer {layer} -> {r['dst']}; train {len(tr)}, val {len(va)}, test {len(te)} windows; "
            f"probe rows {None if lab_tr is None else (len(lab_tr), len(lab_va))}")

        def record(kind, m, seconds):
            Yf, Yt = m.apply(Xf), (None if same else m.apply(Xt))
            s = projection.score(Yf[te], Cf[te], m.mean_y)
            row = {"run": r["name"], "fit": r["fit"], "test": r["test"], "src": r["src"], "layer": layer, "n_train": len(tr),
                   "map": kind, **{k: s[k] for k in ("r2", "cos", "top1", "top10")}, "seconds": round(seconds, 1)}
            if not same:
                row["transfer_top1"] = projection.score(Yt[test_rows], Ct[test_rows], m.mean_y)["top1"]
            if lab_tr is not None:
                Y = Yf if same else Yt
                mu = Y.mean(0)
                row["probe"] = metrics.probe((Y - mu)[lab_tr], labels[lab_tr], (Y - mu)[lab_va], labels[lab_va],
                                             device=a.device)["acc"]
            for k in ("best_epoch", "val_top1", "n_params"):
                if k in m.info:
                    row[k] = m.info[k]
            rows.append(row)
            log(f"  {kind:26s} top1={row['top1']:.3f} top10={row['top10']:.3f} r2={row['r2']:.3f}"
                + (f" transfer={row['transfer_top1']:.3f}" if "transfer_top1" in row else "")
                + (f" probe={row['probe']:.3f}" if "probe" in row else "")
                + (f" (epoch {row['best_epoch']}, {seconds:.0f} s)" if "best_epoch" in row else ""))
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)

        t = time.time()
        record("ridge", projection.ridge(Xf[tr], Cf[tr], lam), time.time() - t)
        if lab_tr is not None:   # references: the probe on the source embedding and on CLAP itself
            X = Xf if same else Xt
            C = (Cf if same else Ct) / np.linalg.norm(Cf if same else Ct, axis=1, keepdims=True)
            for kind, Z in (("(audio model itself)", X), ("(CLAP itself)", C - C.mean(0))):
                rows.append({"run": r["name"], "fit": r["fit"], "test": r["test"], "src": r["src"], "layer": layer,
                             "n_train": len(tr), "map": kind,
                             "probe": metrics.probe(Z[lab_tr], labels[lab_tr], Z[lab_va], labels[lab_va], device=a.device)["acc"]})
                log(f"  {kind:26s} probe={rows[-1]['probe']:.3f}")
        for kind, cfg in (FOLLOWUP if a.set == "followup" else CONFIGS).items():
            if a.quick and kind not in QUICK:
                continue
            cfg = dict(cfg)
            own_epochs = cfg.pop("epochs", None)
            t = time.time()
            # small datasets get smaller batches and more epochs, so every fit has about 2000 optimiser steps or more
            batch = int(min(1024, max(128, len(tr) // 16)))
            epochs = int(min(400, max(own_epochs or a.epochs, np.ceil(a.min_steps / np.ceil(len(tr) / batch)))))
            m = projection.mlp2(Xf[tr], Cf[tr], Xf[va], Cf[va], epochs=epochs, batch=batch, seed=a.seed, device=a.device, name=kind,
                                **{**cfg, **({"ridge_lam": lam} if "ridge_lam" in cfg else {})})
            record(kind, m, time.time() - t)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    lines = ["# MLP sweep: maps from an audio model into the CLAP space", "",
             "Own clip found among 3000 clips of unseen individuals (top1), per run and map. Details: results.csv.", ""]
    piv = df[~df["map"].str.startswith("(")].pivot_table(index="map", columns="run", values="top1", sort=False)
    piv.columns = [c.replace("2026-11-28_bridge_", "").replace("2026-11-28_", "") for c in piv.columns]
    lines += ["| map | " + " | ".join(piv.columns) + " |", "|---|" + "---:|" * len(piv.columns)]
    lines += [f"| {k} | " + " | ".join("–" if pd.isna(v) else f"{v:.3f}" for v in row) + " |" for k, row in piv.iterrows()] + [""]
    (out / "summary.md").write_text("\n".join(lines))
    log(f"done: {out}")


if __name__ == "__main__":
    main()
