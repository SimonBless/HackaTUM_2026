"""A collection of re-trainings of the whale run's strongest map ("ridge + MLP correction, contrastive only").

    $PY -s pipeline/alignment/scripts/whale_seed_maps.py --seeds 0,1,2,3,4,5,6,7,8,9,10

The map the experiment saved (HK_WORK/dog_bridge/<RUN>__nce/maps/res_nce_only.npz, seed 0, trained on CPU) is copied
into the collection as `original.npz`. Then the same recipe (dog_bridge.py: projection.mlp2, hidden 4096, residual on
the ridge map, lr 3e-4, dropout 0.5, contrastive weight 0.5, no regression loss, same split and epochs) is trained once
per seed; only the seed differs (weight init, batch order, dropout). Seed 0 repeats the original and is only compared
with it, not kept. Every map is saved with float32 weights, the precision it was trained in:

    HK_WORK/dog_bridge/whale_preview/_maps/res_nce_only/{original,seed_<n>}.npz   mean_x, std_x, mean_y, W, state.*
    .../collection.json    per map: seed, held-out and validation scores, best epoch, agreement with the original

whale_preview.py build lists them as maps `res_nce_only_s<n>`; they share the vocabularies of `res_nce_only`.
"""

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.append(str(HERE.parent))

import bridge_plan  # noqa: E402

RUN, KEY = "2026-11-28_bridge_dswp_wham", "res_nce_only"
OUT = bridge_plan.WORK / "dog_bridge" / "whale_preview" / "_maps" / KEY


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "__script", HERE.parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    os.umask(0o002)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--device", default="cpu", help="cpu, as the original was trained")
    a = ap.parse_args(argv)
    db, wp = _load("dog_bridge"), _load("whale_preview")
    from dog_bridge import projection, store
    OUT.mkdir(parents=True, exist_ok=True)
    r = next(x for x in bridge_plan.plan() if x["name"] == RUN)
    rep = json.loads((bridge_plan.RUNS / RUN / "projection.json").read_text())
    layer, dst_layer = int(rep["best_layer"]), int(rep["dst_layer"])
    w = store.windows(r["fit"], r["window"])
    X, C = store.audio(r["fit"], r["window"], r["src"], layer), store.audio(r["fit"], r["window"], r["dst"], dst_layer)
    groups = w.caller_id.where(w.caller_id.notna(), w.key).to_numpy()
    tr, va, te = db.split_groups(groups, 0)
    orig_rep = json.loads((bridge_plan.RUNS / f"{RUN}__nce" / "projection.json").read_text())["maps"][KEY]
    lam = float(orig_rep["ridge_lam"])
    batch = int(min(1024, max(128, len(tr) // 16)))
    epochs = int(min(400, max(60, np.ceil(2000 / np.ceil(len(tr) / batch)))))
    assert epochs == int(orig_rep["epochs"]), (epochs, orig_rep["epochs"])
    src = bridge_plan.WORK / "dog_bridge" / f"{RUN}__nce" / "maps" / f"{KEY}.npz"
    if not (OUT / "original.npz").exists():
        shutil.copyfile(src, OUT / "original.partial.npz")
        (OUT / "original.partial.npz").rename(OUT / "original.npz")
    orig = wp.stored_map(KEY)
    Yo = orig.apply(X[te])
    unit = lambda Z: Z / np.linalg.norm(Z, axis=1, keepdims=True)
    Yoc = unit(Yo - orig.mean_y)
    f = OUT / "collection.json"
    col = json.loads(f.read_text()) if f.exists() else {"run": RUN, "map": KEY, "maps": {}}
    col.update(recipe={"hidden": [4096], "ridge_lam": lam, "lr": 3e-4, "dropout": 0.5, "nce": 0.5, "loss": "", "batch": batch,
                       "epochs": epochs, "device": a.device, "split_seed": 0, "n_train": int(len(tr)), "n_validation": int(len(va)),
                       "n_held_out": int(len(te))}, weights_dtype="float32")
    col["maps"]["original"] = {"file": "original.npz", "seed": 0, "copied_from": str(src), **projection.score(Yo, C[te], orig.mean_y),
                               "val_top1": orig_rep["val_top1"], "best_epoch": orig_rep["best_epoch"]}
    for seed in [int(x) for x in a.seeds.split(",")]:
        t0 = time.time()
        m = projection.mlp2(X[tr], C[tr], X[va], C[va], hidden=(4096,), ridge_lam=lam, lr=3e-4, dropout=0.5, nce=0.5, loss="",
                            batch=batch, seed=seed, device=a.device, name=KEY, epochs=epochs)
        Y = m.apply(X[te])
        sc = projection.score(Y, C[te], m.mean_y)
        cos_to_orig = float((unit(Y - m.mean_y) * Yoc).sum(1).mean())    # same clip, this map vs the original (centred cosine)
        arrays = {"W": m.info["W"], **{f"state.{k}": v for k, v in m.info["state"].items()}}
        assert all(v.dtype == np.float32 for v in arrays.values())
        entry = {"seed": seed, **sc, "val_top1": m.info["val_top1"], "best_epoch": m.info["best_epoch"], "cos_to_original": cos_to_orig,
                 "seconds": round(time.time() - t0)}
        if seed == 0:   # the original's seed: a repeat, to see whether training reproduces; not part of the collection
            z = np.load(src)
            entry["max_weight_difference_to_original"] = float(max(np.abs(arrays[k] - z[k]).max() for k in arrays))
            col["repeat_of_original_seed0"] = entry
        else:
            np.savez(OUT / f"seed_{seed}.partial.npz", mean_x=m.mean_x.astype(np.float32), std_x=m.std_x.astype(np.float32),
                     mean_y=m.mean_y.astype(np.float32), **arrays)
            (OUT / f"seed_{seed}.partial.npz").rename(OUT / f"seed_{seed}.npz")
            col["maps"][f"seed_{seed}"] = {"file": f"seed_{seed}.npz", **entry}
        bridge_plan.write_atomic(f, json.dumps(col, indent=1))
        print(f"seed {seed}: held-out top1 {sc['top1']:.3f} top10 {sc['top10']:.3f}, validation top1 {m.info['val_top1']:.3f} at epoch "
              f"{m.info['best_epoch']}, cosine to the original {cos_to_orig:.3f}, {time.time() - t0:.0f} s" +
              (f", largest weight difference to the original {entry['max_weight_difference_to_original']:.2e}" if seed == 0 else ""), flush=True)


if __name__ == "__main__":
    main()
