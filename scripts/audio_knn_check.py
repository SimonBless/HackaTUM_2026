"""Sanity check of the audio caches: 1-nearest-neighbour class accuracy per dataset x encoder (uses labels).

    python -I scripts/audio_knn_check.py --dataset watkins,animal_mix [--encoder beats,...] [--layer last]

Cosine 1-NN on mean-centred embeddings. `loo_fit` = leave-one-out inside the fit split, `heldout` = heldout clips
classified by their nearest fit clip. The label level comes from configs/class_names.yaml. CPU only.
"""

import argparse

import numpy as np

from hackatum import cache, manifest, text_sets


def knn_scores(x: np.ndarray, y: np.ndarray, split: np.ndarray) -> dict:
    x = x - x[split == "fit"].mean(0)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    fit, held = x[split == "fit"], x[split == "heldout"]
    yf, yh = y[split == "fit"], y[split == "heldout"]
    s = fit @ fit.T
    np.fill_diagonal(s, -np.inf)
    out = {"loo_fit": float((yf[s.argmax(1)] == yf).mean()), "n_fit": len(yf), "n_heldout": len(yh)}
    out["heldout"] = float((yf[(held @ fit.T).argmax(1)] == yh).mean()) if len(yh) else float("nan")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="comma list")
    p.add_argument("--encoder", default="all", help="comma list or 'all' (every cached encoder)")
    p.add_argument("--variant", default="resample")
    p.add_argument("--layer", default="last")
    a = p.parse_args(argv)
    print("| dataset | encoder | layer | classes | chance | 1-NN LOO fit | 1-NN fit->heldout | n fit / heldout |")
    print("|---|---|---|---|---|---|---|---|")
    for ds in a.dataset.split(","):
        df = manifest.load(ds).set_index("clip_id")
        level, _ = text_sets.class_names(ds)
        root = cache.EMBEDDINGS / "audio" / ds
        encoders = sorted(d.name for d in root.iterdir()) if a.encoder == "all" else a.encoder.split(",")
        for enc in encoders:
            if not (cache.audio_dir(ds, enc, a.variant) / "info.json").exists():
                continue
            x, ids, info = cache.load_audio(ds, enc, a.variant, a.layer)
            rows = df.loc[ids]
            keep = (rows[level] != "").to_numpy() & rows["split"].isin(["fit", "heldout"]).to_numpy()
            y = rows[level].to_numpy()[keep]
            r = knn_scores(x[keep], y, rows["split"].to_numpy()[keep])
            layer = info["last_layer"] if a.layer == "last" else a.layer
            n_cls = len(set(y))
            print(f"| {ds} | {enc} | {layer} | {n_cls} | {1 / n_cls:.3f} | {r['loo_fit']:.3f} | {r['heldout']:.3f} "
                  f"| {r['n_fit']} / {r['n_heldout']} |", flush=True)


if __name__ == "__main__":
    main()
