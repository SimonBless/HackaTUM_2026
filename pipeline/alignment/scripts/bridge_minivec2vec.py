"""mini-vec2vec on our audio embeddings: a linear audio model -> CLAP map found WITHOUT paired clips.

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -s pipeline/alignment/scripts/bridge_minivec2vec.py --name 2026-11-29_miniv2v_dog --run 2026-11-28_dog-bridge
    $PY -s ... --run 2026-11-28_bridge_meerkat_perch_v2 --rows all          # all 385k MeerKAT clips, not only calls
    $PY -s ... --run 2026-11-28_dog-bridge --sanity                          # known answer: a rotation of CLAP itself

Data as in bridge_vec2vec.py: the training individuals of a bridge-plan run are split into two disjoint halves,
one gives only audio-model embeddings, the other only CLAP embeddings (at most --cap points each); held-out
individuals with both embeddings are used only for scoring (own clip found among 3000, chance 0.03 %).
The two spaces have different widths; `--lifts` chooses how they are brought to one width (pad = append zero
coordinates to CLAP, pca = reduce the audio model to CLAP's width). References fitted WITH pairs are scored the
same way: the best orthogonal map (the ceiling of any method of this kind) and ridge.
Method: pipeline/alignment/dog_bridge/mini_vec2vec.py. Output: pipeline/alignment/runs/<name>/results.csv, result.json.
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.append(str(HERE.parent))

import bridge_plan  # noqa: E402
from dog_bridge import mini_vec2vec as mv  # noqa: E402
from dog_bridge import projection, store  # noqa: E402

_spec = importlib.util.spec_from_file_location("dog_bridge_script", HERE.parent / "dog_bridge.py")
db = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(db)


def unit(Z):
    return (Z / np.linalg.norm(Z, axis=1, keepdims=True)).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--rows", default=None, choices=["all", "calls"])
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--lifts", default="pad,pca")
    ap.add_argument("--cap", type=int, default=50000, help="at most this many unpaired points per side")
    ap.add_argument("--method", default="mini", choices=["mini", "ngma"], help="mini = mini-vec2vec; ngma = the "
                    "Euclidean variant of Neural Gromov-Monge Alignment (dog_bridge/ngma.py; needs POT: env hk-align)")
    ap.add_argument("--clusters", type=int, default=20)
    ap.add_argument("--src-prep", default="center", choices=["center", "zscore"], help="zscore also divides every "
                    "source dimension by its standard deviation (as the supervised maps do)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    os.umask(0o002)
    out = bridge_plan.RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
    dev = a.device
    T = lambda Z: torch.as_tensor(np.ascontiguousarray(Z), dtype=torch.float32, device=dev)

    r = next(x for x in bridge_plan.plan() if x["name"] == a.run)
    rep = json.loads((bridge_plan.RUNS / a.run / "projection.json").read_text())
    layer, dst_layer, rows = int(rep["best_layer"]), int(rep["dst_layer"]), a.rows or r["rows"]
    w = store.windows(r["fit"], r["window"])
    keep = db.has_call(w) if rows == "calls" else np.ones(len(w), bool)
    w = w[keep].reset_index(drop=True)
    C = unit(store.audio(r["fit"], r["window"], r["dst"], dst_layer)[keep])
    groups = w.caller_id.where(w.caller_id.notna(), w.key).to_numpy()
    tr, va, te = db.split_groups(groups, 0)
    idx = te[np.random.default_rng(0).permutation(len(te))[:3000]]
    results = []
    label = "mini-vec2vec" if a.method == "mini" else "NGMA (Euclidean)"

    def scorer(Xe, Ce, cut):
        Xe, Ce = T(Xe), T(Ce)

        def evaluate(W):
            S = torch.nn.functional.normalize((Xe @ W)[:, :cut], dim=1) @ Ce.T
            rank = (S > S.diag()[:, None]).sum(1)
            return {"top1": float((rank == 0).float().mean()), "top10": float((rank < 10).float().mean()),
                    "cos": float(S.diag().mean())}
        return evaluate

    for seed in [int(s) for s in a.seeds.split(",")]:
        rng = np.random.default_rng(seed)
        if a.sanity:
            Q = np.linalg.qr(rng.standard_normal((C.shape[1], C.shape[1])))[0].astype(np.float32)
            X = C @ Q
        else:
            X = store.audio(r["fit"], r["window"], r["src"], layer)[keep]
        g = np.unique(groups[tr])
        g = g[rng.permutation(len(g))]
        in_a = np.isin(groups[tr], g[::2])
        rows_a, rows_b = rng.permutation(tr[in_a])[:a.cap], rng.permutation(tr[~in_a])[:a.cap]
        # each side: centred with its own mean, then L2-normalised (the paper's preprocessing). No per-dimension
        # scaling: it would change the similarities between points, which are all these methods have to go on.
        mx, mc = X[rows_a].mean(0), C[rows_b].mean(0)
        sx = X[rows_a].std(0) + 1e-6 if a.src_prep == "zscore" else 1.0
        prep_a, prep_b = (lambda Z: unit((Z - mx) / sx)), (lambda Z: unit(Z - mc))
        A0, B0, Xe0, Ce0 = prep_a(X[rows_a]), prep_b(C[rows_b]), prep_a(X[idx]), prep_b(C[idx])
        log(f"{a.run}{' SANITY (rotated CLAP as source)' if a.sanity else ''} seed {seed}: {r['src']} layer {layer} "
            f"(d={X.shape[1]}) -> CLAP (d={C.shape[1]}); unpaired {len(rows_a)} / {len(rows_b)} of {len(g)} groups; "
            f"{len(idx)} held-out pairs; rows={rows}")
        base = {"run": a.run, "sanity": a.sanity, "rows": rows, "seed": seed, "src": "rotated CLAP" if a.sanity else r["src"],
                "n_a": len(rows_a), "n_b": len(rows_b)}
        for how in [h for h in a.lifts.split(",") if h]:
            if how == "pca" and X.shape[1] <= C.shape[1]:
                continue
            A, B, cut, P = mv.lift(A0, B0, how)
            Xe = unit(Xe0 @ P) if P is not None else np.pad(Xe0, ((0, 0), (0, A.shape[1] - Xe0.shape[1])))
            evaluate = scorer(Xe, Ce0, cut)
            if seed == int(a.seeds.split(",")[0]):   # references with pairs, same preprocessing and scoring
                pa = np.random.default_rng(0).permutation(tr)[:2 * a.cap]
                Ap = prep_a(X[pa]) @ P if P is not None else np.pad(prep_a(X[pa]), ((0, 0), (0, A.shape[1] - A0.shape[1])))
                Ap = unit(Ap) if P is not None else Ap
                Bp = np.pad(prep_b(C[pa]), ((0, 0), (0, A.shape[1] - B0.shape[1])))
                ref = evaluate(mv.procrustes(T(Ap), T(Bp)))
                results.append({**base, "seed": -1, "lift": how, "method": "orthogonal map fitted WITH pairs", "final": True, **ref})
                log(f"  {how}: orthogonal map fitted with pairs (ceiling for this kind of map): {ref}")
                Wr = torch.linalg.qr(torch.randn(A.shape[1], A.shape[1], generator=torch.Generator().manual_seed(0)))[0].to(dev)
                results.append({**base, "seed": -1, "lift": how, "method": "random rotation (floor)", "final": True, **evaluate(Wr)})
            t1 = time.time()
            if a.method == "mini":
                W, info = mv.fit(T(A), T(B), seed=seed, clusters=a.clusters, evaluate=evaluate, log=log)
                stages = [{"stage": k, **v} for k, v in info["stages"].items()]
            else:
                from dog_bridge import ngma
                W, stages = ngma.fit(T(A), T(B), seed=seed, evaluate=evaluate, log=log)
            # the map itself, so that other scripts can apply it (dog_bridge/unpaired.py): rows are prepared as
            # unit((x - mean_x) / std_x), lifted (PCA matrix P, or zero-padded to W's width), multiplied by W, cut
            big = store.WORK / "dog_bridge" / a.name
            big.mkdir(parents=True, exist_ok=True)
            np.savez(big / f"map_{how}_s{seed}.npz", W=W.cpu().numpy(), mean_x=mx, std_x=np.asarray(sx, dtype=np.float32),
                     mean_c=mc, P=P if P is not None else np.zeros((0, 0), np.float32), cut=cut, top1=stages[-1]["top1"],
                     top10=stages[-1]["top10"], method=a.method, run=a.run, rows=rows)
            for i, m in enumerate(stages):
                results.append({**base, "lift": how, "method": f"{label}, {m['stage']}", "final": i == len(stages) - 1,
                                **{k: v for k, v in m.items() if k != "stage"}, "seconds": round(time.time() - t1)})
            pd.DataFrame(results).to_csv(out / "results.csv", index=False)
            log(f"  {how} seed {seed}: final top1 {stages[-1]['top1']:.3f} ({time.time() - t1:.0f} s)")
    df = pd.DataFrame(results)
    df.to_csv(out / "results.csv", index=False)
    final = df[df["final"] == True].copy()   # noqa: E712
    final["method"] = final["method"].str.replace(r", .*", "", regex=True)
    summary = final.groupby(["lift", "method"])[["top1", "top10", "cos"]].agg(["mean", "min", "max"]).round(4)
    (out / "result.json").write_text(json.dumps({"name": a.name, "run": a.run, "sanity": a.sanity, "rows": rows,
                                                 "chance_top1": 1 / len(idx), "summary": json.loads(summary.to_json(orient="index")),
                                                 "seconds": round(time.time() - t0)}, indent=1, default=str))
    log("done\n" + summary.to_string())


if __name__ == "__main__":
    main()
