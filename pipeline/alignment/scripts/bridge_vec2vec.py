"""vec2vec on our audio embeddings: learn audio model -> CLAP WITHOUT paired clips, then check with the pairs.

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -s pipeline/alignment/scripts/bridge_vec2vec.py --name 2026-11-29_v2v_dog_s0 --run 2026-11-28_dog-bridge --seed 0
    $PY -s pipeline/alignment/scripts/bridge_vec2vec.py --name ... --run 2026-11-28_bridge_meerkat_perch_v2 --rows all
    $PY -s pipeline/alignment/scripts/bridge_vec2vec.py --name ... --run 2026-11-28_dog-bridge --sanity   # known answer

`--run` names a run of the bridge plan (dataset, audio model, its best layer from runs/<run>/projection.json).
The training individuals of that run are split into two disjoint halves: the audio-model embeddings of one half and
the CLAP embeddings of the other half are all the method sees, so no clip appears on both sides. The held-out
individuals (the same as in dog_bridge.py) have both embeddings and are used only to measure:

    top1 / top10   the translated embedding finds its own clip's CLAP embedding among 3000 clips (chance 0.03 %)
    cos            cosine between the translated and the true CLAP embedding

For comparison the supervised ridge map (fitted WITH pairs on all training individuals) is scored the same way.
`--sanity` replaces the audio model by a random rotation of the CLAP embeddings themselves: the two spaces then
have exactly the same geometry, so a working implementation with enough training must solve it.
Method and settings: pipeline/alignment/dog_bridge/vec2vec.py. Small outputs: pipeline/alignment/runs/<name>/.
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
from dog_bridge import projection, store, vec2vec  # noqa: E402

_spec = importlib.util.spec_from_file_location("dog_bridge_script", HERE.parent / "dog_bridge.py")
db = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(db)


def unit(Z):
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", required=True, help="a run name of the bridge plan")
    ap.add_argument("--rows", default=None, choices=["all", "calls"], help="override the plan's row filter")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--src-prep", default="center", choices=["center", "zscore"])
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a vec2vec setting, "
                    f"one of {sorted(vec2vec.DEFAULTS)} (repeatable)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    os.umask(0o002)
    out = bridge_plan.RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
    overrides = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        overrides[k] = type(vec2vec.DEFAULTS[k])(v)

    r = next(x for x in bridge_plan.plan() if x["name"] == a.run)
    rep = json.loads((bridge_plan.RUNS / a.run / "projection.json").read_text())
    layer, dst_layer, rows = int(rep["best_layer"]), int(rep["dst_layer"]), a.rows or r["rows"]
    w = store.windows(r["fit"], r["window"])
    keep = db.has_call(w) if rows == "calls" else np.ones(len(w), bool)
    w = w[keep].reset_index(drop=True)
    C = unit(store.audio(r["fit"], r["window"], r["dst"], dst_layer)[keep])
    groups = w.caller_id.where(w.caller_id.notna(), w.key).to_numpy()
    tr, va, te = db.split_groups(groups, 0)                 # the split of dog_bridge.py (seed 0), whatever --seed is
    rng = np.random.default_rng(a.seed)
    if a.sanity:
        Q = np.linalg.qr(rng.standard_normal((C.shape[1], C.shape[1])))[0].astype(np.float32)
        X = C @ Q
    else:
        X = store.audio(r["fit"], r["window"], r["src"], layer)[keep]
    g = np.unique(groups[tr])
    g = g[rng.permutation(len(g))]
    in_a = np.isin(groups[tr], g[::2])
    rows_a, rows_b = tr[in_a], tr[~in_a]                    # disjoint individuals: A gives sources, B gives targets
    # each side: centred with the mean of its own unpaired half, then L2-normalised (the paper's preprocessing);
    # --src-prep zscore also divides every source dimension by its standard deviation, as the supervised maps do
    mx, mc = X[rows_a].mean(0), C[rows_b].mean(0)
    sx = X[rows_a].std(0) + 1e-6 if a.src_prep == "zscore" else np.float32(1.0)
    prep_a = lambda Z: unit((Z - mx) / sx).astype(np.float32)
    prep_b = lambda Z: unit(Z - mc).astype(np.float32)
    dev = a.device
    A, B = torch.as_tensor(prep_a(X[rows_a]), device=dev), torch.as_tensor(prep_b(C[rows_b]), device=dev)
    idx = te[np.random.default_rng(0).permutation(len(te))[:3000]]
    Xe, Ce = torch.as_tensor(prep_a(X[idx]), device=dev), torch.as_tensor(prep_b(C[idx]), device=dev)
    log(f"{a.run}{' (SANITY: rotated CLAP as source)' if a.sanity else ''}: {r['src']} layer {layer} (d={X.shape[1]}) -> "
        f"{r['dst']} (d={C.shape[1]}); unpaired halves {len(rows_a)} / {len(rows_b)} windows of {len(g)} groups, "
        f"{len(idx)} held-out pairs for scoring; rows={rows}, seed {a.seed}, device {dev}, overrides {overrides}")

    # supervised reference: ridge WITH pairs on all training individuals, scored in the same way
    ref = {}
    if not a.sanity:
        m = projection.ridge(X[tr], C[tr], float(rep["layer_sweep"][str(layer)]["lam"]))
        P = torch.nn.functional.normalize(torch.as_tensor(m.apply(X[idx]) - mc, device=dev), dim=1)
        S = P @ Ce.T
        rank = (S > S.diag()[:, None]).sum(1)
        ref = {"ridge_paired_top1": float((rank == 0).float().mean()), "ridge_paired_top10": float((rank < 10).float().mean()),
               "ridge_paired_cos": float(S.diag().mean())}
        log(f"reference, ridge fitted with pairs: {ref}")

    def evaluate(net):
        res = {}
        for name, src, dst, Z, T in (("", "a", "b", Xe, Ce), ("rev_", "b", "a", Ce, Xe)):
            S = net.translate(Z, src, dst) @ T.T
            rank = (S > S.diag()[:, None]).sum(1)
            res.update({f"{name}top1": float((rank == 0).float().mean()), f"{name}top10": float((rank < 10).float().mean()),
                        f"{name}cos": float(S.diag().mean())})
        return res

    def save(history):
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    hist = []
    net, hist = vec2vec.train(A, B, a.steps, seed=a.seed, evaluate=evaluate, eval_every=a.eval_every,
                              log=lambda s: (log(s), None)[1], **overrides)
    save(hist)
    h = pd.DataFrame(hist)
    crit = h["cc"] + h["rec"] + h["vsp"] + h["cc_vsp"]       # an unsupervised criterion: no pairs involved
    pick, best = h.loc[crit.idxmin()], h.loc[h["top1"].idxmax()]
    result = {"name": a.name, "run": a.run, "sanity": a.sanity, "rows": rows, "seed": a.seed, "steps": a.steps,
              "src": r["src"], "layer": layer, "d_src": int(X.shape[1]), "d_dst": int(C.shape[1]),
              "n_unpaired": [int(len(rows_a)), int(len(rows_b))], "n_scored": int(len(idx)), "overrides": overrides, "src_prep": a.src_prep,
              "chance_top1": 1 / len(idx), **ref,
              "final": {k: float(h.iloc[-1][k]) for k in ("top1", "top10", "cos", "rev_top1")},
              "picked_without_pairs": {"step": int(pick["step"]), **{k: float(pick[k]) for k in ("top1", "top10", "cos")}},
              "best_seen_with_pairs": {"step": int(best["step"]), **{k: float(best[k]) for k in ("top1", "top10", "cos")}},
              "seconds": round(time.time() - t0), "slurm_job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    big = store.WORK / "dog_bridge" / a.name
    big.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "mean_x": mx, "std_x": sx, "mean_c": mc, "result": result}, big / "translator.pt")
    log(f"done: final top1 {result['final']['top1']:.3f}, top10 {result['final']['top10']:.3f}, cos {result['final']['cos']:.3f} "
        f"(chance {result['chance_top1']:.4f}; ridge with pairs {ref.get('ridge_paired_top1')}); {out}")


if __name__ == "__main__":
    main()
