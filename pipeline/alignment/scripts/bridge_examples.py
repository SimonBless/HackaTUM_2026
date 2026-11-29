"""Qualitative examples for one bridge run: train the strongest map, then show what clips "say".

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -s pipeline/alignment/scripts/bridge_examples.py --run 2026-11-28_bridge_dswp_wham

For the run's dataset and audio model (best layer from runs/<run>/projection.json, same split of individuals):
  1. fit three maps into the CLAP space on the training clips: ridge; ridge + MLP correction trained with a
     contrastive term (the strongest recipe of the MLP sweep, runs/2026-11-28_bridge-mlp_*); the same with the
     contrastive term only. Score each on held-out clips; the one with the best validation score is used below.
  2. cluster the audio model's embeddings of the training clips (k-means, 10 clusters, no labels)
  3. name every cluster by the words nearest to its clips' mapped embeddings ("the sound of {word}", centred
     cosine, as in dog_bridge.py), once through the map and once through CLAP's own audio embedding
  4. per cluster, take the held-out clips nearest to its centre: audio, spectrogram, and each clip's own words

Writes runs/<run>/examples.json (small) and the audio and spectrogram files to the dashboard folder
(HK_FLEET_PUBLISH/bridge_examples/<run>/), where the bridge page shows them.
"""

import argparse
import importlib.util
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.append(str(HERE.parent))

import bridge_plan  # noqa: E402
from dog_bridge import projection, selection, store  # noqa: E402

_spec = importlib.util.spec_from_file_location("dog_bridge_script", HERE.parent / "dog_bridge.py")
db = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(db)

# dark-to-bright colour ramp for spectrograms (quiet = dark blue, loud = yellow)
RAMP = np.array([[8, 12, 40], [40, 30, 110], [110, 40, 130], [190, 60, 100], [240, 120, 50], [250, 220, 90]], float)


def spectrogram_png(wave: np.ndarray, sr: int, path: Path, width: int = 420, height: int = 140) -> None:
    x = torch.as_tensor(wave, dtype=torch.float32)
    n_fft = 1024 if sr >= 32000 else 512
    S = torch.stft(x, n_fft, hop_length=max(1, len(x) // 600), window=torch.hann_window(n_fft), return_complex=True).abs()
    db_ = 20 * torch.log10(S.clamp(min=1e-8))
    db_ = ((db_ - db_.max()).clamp(min=-70) + 70) / 70                      # 0 (70 dB below the peak) .. 1 (peak)
    img = db_.flip(0).numpy()
    pos = img * (len(RAMP) - 1)
    lo = np.floor(pos).astype(int).clip(0, len(RAMP) - 2)
    rgb = RAMP[lo] + (RAMP[lo + 1] - RAMP[lo]) * (pos - lo)[..., None]
    Image.fromarray(rgb.astype(np.uint8)).resize((width, height), Image.BILINEAR).save(path, optimize=True)


def read_window(dataset: str, row) -> tuple[np.ndarray, int]:
    """The audio of one window from the dataset's webdataset (mono)."""
    with tarfile.open(bridge_plan.WEBDATASETS / dataset / row.shard) as t:
        data, sr = sf.read(io.BytesIO(t.extractfile(f"{row.key}.flac").read()), dtype="float32", always_2d=True)
    data = data.mean(1)
    return data[int(row.t0 * sr):int(row.t1 * sr)] if row.t1 > row.t0 else data, sr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--clusters", type=int, default=10)
    ap.add_argument("--per-cluster", type=int, default=3)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--prompt", default="sound")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    os.umask(0o002)
    t0 = time.time()
    log = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
    dev = a.device
    r = next(x for x in bridge_plan.plan() if x["name"] == a.run)
    if r["fit"] != r["test"]:
        raise SystemExit("examples are implemented for runs fitted and shown on one dataset")
    rep = json.loads((bridge_plan.RUNS / a.run / "projection.json").read_text())
    layer, dst_layer = int(rep["best_layer"]), int(rep["dst_layer"])
    w = store.windows(r["fit"], r["window"])
    keep = db.has_call(w) if r["rows"] == "calls" else np.ones(len(w), bool)
    w = w[keep].reset_index(drop=True)
    X, C = store.audio(r["fit"], r["window"], r["src"], layer)[keep], store.audio(r["fit"], r["window"], r["dst"], dst_layer)[keep]
    groups = w.caller_id.where(w.caller_id.notna(), w.key).to_numpy()
    tr, va, te = db.split_groups(groups, a.seed)
    held = np.concatenate([va, te])
    lam = float(rep["layer_sweep"][str(layer)]["lam"])
    labels = db.window_labels(w)
    log(f"{a.run}: {r['src']} layer {layer} -> {r['dst']}; train {len(tr)}, held out {len(held)} windows")

    # ---- 1. maps
    batch = int(min(1024, max(128, len(tr) // 16)))
    epochs = int(min(400, max(60, np.ceil(2000 / np.ceil(len(tr) / batch)))))
    strong = dict(hidden=(4096,), ridge_lam=lam, lr=3e-4, nce=0.5, dropout=0.5, epochs=epochs, batch=batch, seed=a.seed, device=dev)
    maps = {"ridge": (projection.ridge(X[tr], C[tr], lam), "ridge (linear)"),
            "mlp_nce": (projection.mlp2(X[tr], C[tr], X[va], C[va], name="mlp_nce", **strong),
                        "ridge + MLP correction, regression + contrastive loss"),
            "mlp_nce_only": (projection.mlp2(X[tr], C[tr], X[va], C[va], name="mlp_nce_only", **{**strong, "loss": ""}),
                             "ridge + MLP correction, contrastive loss only")}
    scores = {}
    for name, (m, label) in maps.items():
        s_te, s_va = projection.score(m.apply(X[te]), C[te], m.mean_y), projection.score(m.apply(X[va]), C[va], m.mean_y)
        scores[name] = {"label": label, "top1": s_te["top1"], "top10": s_te["top10"], "r2": s_te["r2"], "val_top1": s_va["top1"],
                        "best_epoch": m.info.get("best_epoch"), "epochs": epochs if name != "ridge" else None}
        log(f"  {name:13s} held-out top1 {s_te['top1']:.3f} top10 {s_te['top10']:.3f} r2 {s_te['r2']:.3f} | validation top1 {s_va['top1']:.3f}")
    best = max(scores, key=lambda k: scores[k]["val_top1"])
    log(f"  used for the examples: {best}")
    Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
    Ys = {"map": maps[best][0].apply(X), "clap": Cn}

    # ---- 2. clusters in the audio model's space
    mx, sx = X[tr].mean(0), X[tr].std(0) + 1e-6
    tt = lambda Z: torch.as_tensor((Z - mx) / sx, dtype=torch.float32, device=dev)
    cent, assign_tr = selection.kmeans_euclid(tt(X[tr]), a.clusters, a.seed)
    Xh = tt(X[held])
    dist = (Xh ** 2).sum(1)[:, None] + (cent ** 2).sum(1)[None] - 2 * Xh @ cent.T
    assign_h = dist.argmin(1).cpu().numpy()

    # ---- 3. words
    T, words = store.vocab(r["vocab"], a.prompt, r["dst"])
    all_words = words.word.to_numpy()
    text = {}
    for yname, Y in Ys.items():
        mu = Y[tr].mean(0)
        for cset in ("wn_rel", "wn_freq"):
            cand = store.filter_words(words, **store.CANDIDATE_SETS[cset])
            if cset == "wn_rel":
                cand = cand[np.argsort(-(T[cand] @ (mu / np.linalg.norm(mu))))[:store.RELEVANT_TOP]]
            text[yname, cset] = (selection.prepare(T[cand], T[cand].mean(0), dev), all_words[cand], mu)

    def top_words(vecs, yname, cset):
        Tc, names, mu = text[yname, cset]
        S = selection.prepare(np.atleast_2d(vecs), mu, dev) @ Tc.T
        v, i = S.topk(a.top, dim=1)
        return [[[names[j], round(float(s), 3)] for j, s in zip(ii, vv)] for ii, vv in zip(i.tolist(), v.tolist())]

    def word_sets(vecs_by_y):
        return {y: {cs: top_words(vecs_by_y[y], y, cs)[0] for cs in ("wn_rel", "wn_freq")} for y in vecs_by_y}

    # own-clip rank of every held-out clip through the chosen map
    m = maps[best][0]
    P = selection.prepare(Ys["map"][held], m.mean_y, dev)
    Tg = selection.prepare(Cn[held], m.mean_y, dev)
    S = P @ Tg.T
    rank = (S > S.diag()[:, None]).sum(1).cpu().numpy() + 1

    # ---- 4. examples
    media = bridge_plan.PUBLISH / "bridge_examples" / a.run
    media.mkdir(parents=True, exist_ok=True)
    clusters = []
    at = assign_tr.cpu().numpy()
    for c in np.argsort(-np.bincount(at, minlength=a.clusters)):
        members = tr[at == c]
        if len(members) == 0:
            continue
        mine = np.flatnonzero(assign_h == c)
        order = mine[np.argsort(dist[mine, c].cpu().numpy())][:a.per_cluster]
        examples = []
        for h in order:
            row = w.iloc[held[h]]
            wave, sr = read_window(r["fit"], row)
            stem = f"{row.key}" + (f"_{int(row.t0)}" if row.t1 > row.t0 else "")
            peak = float(np.abs(wave).max()) or 1.0
            sf.write(media / f"{stem}.wav", (wave / peak * 0.9).astype(np.float32), sr, subtype="PCM_16")
            spectrogram_png(wave, sr, media / f"{stem}.png")
            examples.append({"key": row.key, "seconds": round(len(wave) / sr, 2), "sample_rate": sr,
                             "audio": f"bridge_examples/{a.run}/{stem}.wav", "spec": f"bridge_examples/{a.run}/{stem}.png",
                             "own_clip_rank": int(rank[h]), "label": labels[held[h]],
                             "words": word_sets({y: Y[held[h]] for y, Y in Ys.items()})})
        lab = [x for x in labels[held[mine]] if x is not None]
        top = max(set(lab), key=lab.count) if lab else None
        clusters.append({"id": int(c), "n_train": int(len(members)), "n_held_out": int(len(mine)),
                         "top_label": top, "top_label_share": round(lab.count(top) / len(lab), 3) if lab else None,
                         "words": word_sets({y: Y[members].mean(0) for y, Y in Ys.items()}), "examples": examples})
        log(f"  cluster {c}: {len(members)} train clips; map words: " + ", ".join(x[0] for x in clusters[-1]["words"]["map"]["wn_freq"][:6]))
    out = {"run": a.run, "dataset": r["fit"], "animal": r["animal"], "src": r["src"], "layer": layer, "dst": r["dst"],
           "n_train": int(len(tr)), "n_held_out": int(len(held)), "maps": scores, "used_map": best, "prompt": a.prompt,
           "candidate_sets": {"wn_rel": "the 2,000 WordNet words closest to the audio", "wn_freq": "frequent single words (about 5,700)"},
           "median_own_clip_rank": float(np.median(rank)), "clusters": clusters,
           "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": os.uname().nodename}
    (bridge_plan.RUNS / a.run / "examples.json").write_text(json.dumps(out, indent=1))
    log(f"done: {bridge_plan.RUNS / a.run / 'examples.json'} and {media} ({len(list(media.glob('*.wav')))} clips)")


if __name__ == "__main__":
    main()
