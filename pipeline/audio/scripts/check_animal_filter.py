"""Sanity check of the animal-sound score (annotation animal_clap2l) on datasets with known content.

    PYTHONPATH=src:pipeline/audio $HK_ENV_ROOT/hk-text/bin/python -s -P pipeline/audio/scripts/check_animal_filter.py \
        --out pipeline/audio/runs/2026-11-28_animal-filter [--meerkat-sample 3000 --device cuda]

Uses stored annotations where they exist (window `whole`). With --meerkat-sample N it also embeds N MeerKAT 1 s
windows with call events and N without (both from annotated clips, first shards only) with clap2_large and
scores them in memory (nothing written to the store). Prints AUCs and writes metrics.json to --out.

Ground truth (positive = contains an animal sound):
  esc50          species set (the 10 animal classes + crickets/chirping_birds) vs the 38 other classes
  urbansound8k   dog_bark (species = dog) vs the 9 other classes
  humbugdb       mosquito species vs 'non-mosquito' (background); 'others' reported separately
  zebra_finch, catmeows   all calls (positive only: fraction above threshold)
  meerkat 1 s    windows overlapping a vocal call event vs windows without any event, in annotated clips
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/audio (audio_pipeline)

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from audio_pipeline import animal  # noqa: E402
from audio_pipeline import emb_store as es  # noqa: E402

NON_VOCAL = {"synchronisation marker", "beep", "eating sound"}


def auc(pos, neg) -> float:
    """P(score_pos > score_neg) (Mann-Whitney, ties count 1/2)."""
    x = np.concatenate([pos, neg])
    r = pd.Series(x).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def loaded(ds, window="whole"):
    if not animal.is_done(ds, window):
        return None
    return pd.read_parquet(es.window_dir(ds, window) / "windows.parquet").merge(
        pd.read_parquet(animal.ann_paths(ds, window)[0]), on="row")


def meerkat_sample(n, device, seed=0):
    from hackatum.embed_audio import resample
    from hackatum.encoders import audio as audio_encoders

    w = pd.read_parquet(es.window_dir("meerkat", "1s") / "windows.parquet")
    shards = sorted(w.shard.unique())[:3]
    w = w[w.shard.isin(shards) & (w.behavior_label_kind == "call_type")]
    vocal = w.event_labels.map(lambda e: any(lbl not in NON_VOCAL for lbl in e))
    empty = w.event_labels.map(len) == 0
    rng = np.random.default_rng(seed)
    pick = np.concatenate([rng.choice(np.flatnonzero(vocal), min(n, vocal.sum()), replace=False),
                           rng.choice(np.flatnonzero(empty), min(n, empty.sum()), replace=False)])
    sub = w.iloc[np.sort(pick)].reset_index(drop=True)
    enc = audio_encoders.load(animal.MODEL, device=device)
    key = enc.info["final_key"]
    pos = {r: i for i, r in enumerate(sub.row)}
    X = np.zeros((len(sub), 0), np.float32)
    for rows, waves in es.iter_audio("meerkat", sub, enc.sample_rate, resample):
        emb = enc.embed(waves)[key]
        if X.shape[1] == 0:
            X = np.zeros((len(sub), emb.shape[1]), np.float32)
        X[[pos[r] for r in rows]] = emb
    sub["is_pos"] = sub.event_labels.map(lambda e: any(lbl not in NON_VOCAL for lbl in e)).to_numpy()
    return sub, X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--meerkat-sample", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--meerkat-cache", type=Path, help="npz with the sampled MeerKAT embeddings (reused if present)")
    a = ap.parse_args()
    sets = {}  # name -> (scores_pos, scores_neg) for p_animal; also keep the other columns
    res = {}

    def add(name, df, is_pos, note=""):
        pos, neg = df[is_pos], df[~is_pos]
        r = dict(n_pos=int(len(pos)), n_neg=int(len(neg)), note=note,
                 p_animal_median_pos=float(pos.p_animal.median()) if len(pos) else None,
                 p_animal_median_neg=float(neg.p_animal.median()) if len(neg) else None,
                 p_animal_std_mean=float(df.p_animal_std.mean()))
        if len(pos) and len(neg):
            r.update(auc_p_animal=auc(pos.p_animal.values, neg.p_animal.values),
                     auc_sim_diff=auc((pos.animal_sim - pos.noise_sim).values, (neg.animal_sim - neg.noise_sim).values),
                     auc_animal_sim=auc(pos.animal_sim.values, neg.animal_sim.values))
        res[name] = r
        sets[name] = (pos.p_animal.values, neg.p_animal.values)

    if (d := loaded("esc50")) is not None:
        add("esc50 whole", d, d.species.notna().to_numpy(), "animal classes vs the other 38")
    if (d := loaded("urbansound8k")) is not None:
        add("urbansound8k whole", d, (d.species == "dog").to_numpy(), "dog_bark vs the other 9 classes")
    if (d := loaded("humbugdb")) is not None:
        m = d[d.species != "others"]
        add("humbugdb whole", m, (m.species != "non-mosquito").to_numpy(), "mosquito vs non-mosquito background")
        o = d[d.species == "others"]
        res["humbugdb others"] = dict(n=int(len(o)), p_animal_median=float(o.p_animal.median()),
                                      frac_gt_0_5=float((o.p_animal > 0.5).mean()))
    for ds in ("zebra_finch", "catmeows"):
        if (d := loaded(ds)) is not None:
            add(f"{ds} whole", d, np.ones(len(d), bool), "all windows are calls")
    if a.meerkat_sample:
        caps = animal.load_captions()
        text, scale, _ = animal.text_embeddings(caps)
        cache = a.meerkat_cache
        if cache and cache.exists():
            z = np.load(cache, allow_pickle=True)
            sub, X = pd.DataFrame({"row": z["row"], "is_pos": z["is_pos"]}), z["X"]
        else:
            sub, X = meerkat_sample(a.meerkat_sample, a.device)
            if cache:
                np.savez(cache, row=sub.row.to_numpy(), is_pos=sub.is_pos.to_numpy(), X=X)
        texts, is_animal = animal.caption_list(caps)
        d = pd.concat([sub, animal.score(X, text, is_animal, scale, texts)], axis=1)
        add("meerkat 1s sample", d, d.is_pos.to_numpy(), "annotated clips: vocal call event vs no event")

    # threshold: maximise balanced accuracy over the sets that have both classes, each set weighted equally
    grid = np.linspace(0.01, 0.99, 99)
    both = {k: v for k, v in sets.items() if len(v[0]) and len(v[1])}
    bal = [np.mean([((p > t).mean() + (n <= t).mean()) / 2 for p, n in both.values()]) for t in grid]
    t_best = float(grid[int(np.argmax(bal))])
    thr = {}
    for t in sorted({0.1, 0.3, 0.5, 0.7, 0.9, round(t_best, 2)}):
        thr[str(t)] = {k: dict(tpr=float((p > t).mean()) if len(p) else None,
                               tnr=float((n <= t).mean()) if len(n) else None) for k, (p, n) in sets.items()}
    out = dict(results=res, best_threshold_balanced=t_best, best_balanced_accuracy=float(max(bal)), thresholds=thr,
               captions=animal.load_captions()["hash"])
    for k, r in res.items():
        print(f"{k:22s} " + " ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in r.items()
                                     if a != "note"))
    print(f"best threshold (mean balanced accuracy over sets) {t_best:.2f}: {max(bal):.3f}")
    for t, v in thr.items():
        print(f"t={t}: " + "  ".join(f"{k.split()[0]} tpr={x['tpr']:.2f}" + (f"/tnr={x['tnr']:.2f}" if x['tnr'] is not None else "")
                                     for k, x in v.items() if x["tpr"] is not None))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "metrics.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
