"""Whale "translation" preview: slide a window over a recording and name every window with a word.

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -s pipeline/alignment/scripts/whale_preview.py prepare --standin                 # held-out DSWP codas in a row
    $PY -s pipeline/alignment/scripts/whale_preview.py prepare --video file.mp4 --id N144xRl1FOQ --title "..." --youtube N144xRl1FOQ
    <hk-wham python> -s pipeline/alignment/scripts/whale_preview.py embed --id <id> [<id> ...] --model wham --layer 19
    $PY -s pipeline/alignment/scripts/whale_preview.py embed --id <id> [<id> ...] --model larger_clap_general
    $PY -s pipeline/alignment/scripts/whale_preview.py build --id <id> [<id> ...]     # stored maps applied to all of them
    $PY -s pipeline/alignment/scripts/whale_preview.py stage --id <id> [<id> ...]     # only the audio player's spectrogram

For every window size (1, 2, 3, 5 s) a window starts every 0.25 s. Each window is embedded by WhAM (the layer the
whale run uses), mapped into the CLAP space by every map of the whale run (loaded from the weights the experiment
runs saved, so the maps are the ones the vocabularies were built with and a rebuild gives the same words), and compared with the words of every vocabulary built for that map (dog_bridge.py: prompt "the
sound of {word}", clips and words mean-centred, cosine). The five nearest words and their similarities are stored for
every window, map and vocabulary. Stride, cleaning (dropping quiet and outlier windows, merging repeats) and playback
happen in the page (/whale), which only picks among these precomputed results: nothing is computed live.

Videos (--video) are re-encoded once to H.264 + AAC in an MP4 (long side at most 1280 pixels, "faststart"), which every
browser plays and seeks in; the audio that is embedded is decoded from that same file, so the page's video clock and
the window times agree. The page plays the video in its own player and shows the current word over it.

Files: work data in HK_WORK/dog_bridge/whale_preview/<id>/ (the recording, video.mp4, the window embeddings); the
page's data in HK_FLEET_PUBLISH/whale/<id>/ (index.json, map_<map>.json, video.mp4 for videos, audio.wav only for
audio recordings marked --serve-audio).
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.append(str(HERE.parent))

import bridge_plan  # noqa: E402

RUN = "2026-11-28_bridge_dswp_wham"
SIZES, HOP, SR = (1.0, 2.0, 3.0, 5.0), 0.25, 44100
TOPK = 5   # the nearest words stored per window (the page shows them next to the player)
SEEDS_OF = "res_nce_only"   # the map with a collection of re-trainings (whale_seed_maps.py): maps <key>_s<seed>
TIERED_EXTRA = ("basic_communication_v2", "basic_communication_v3")   # more hand-made nested lists, shown in the preview only
PX_PER_S = 80   # the audio player's scrolling spectrogram: image columns per second
WORKDIR = bridge_plan.WORK / "dog_bridge" / "whale_preview"
PUB = bridge_plan.PUBLISH / "whale"


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "__script", HERE.parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def starts(duration: float, size: float) -> np.ndarray:
    return np.arange(0, max(duration - size, 0) + 1e-9, HOP)


def prepare(a):
    d = WORKDIR / a.id
    d.mkdir(parents=True, exist_ok=True)
    if a.standin:
        db, ex = _load("dog_bridge"), _load("bridge_examples")
        from dog_bridge import store
        from hackatum.embed_audio import resample
        r = next(x for x in bridge_plan.plan() if x["name"] == RUN)
        w = store.windows(r["fit"], r["window"])
        groups = w.caller_id.where(w.caller_id.notna(), w.key).to_numpy()
        _, _, te = db.split_groups(groups, 0)
        rng = np.random.default_rng(0)
        pick = rng.permutation(te)[:a.n_clips]
        parts, segments, t = [], [], 0.0
        gap = np.zeros(int(0.6 * SR), np.float32)
        for i in pick:
            wave, sr = ex.read_window(r["fit"], w.iloc[i])
            wave = resample(wave, sr, SR)
            wave = wave / (np.abs(wave).max() or 1.0) * 0.8
            segments.append({"t0": round(t, 3), "t1": round(t + len(wave) / SR, 3), "key": w.iloc[i].key})
            parts += [wave, gap]
            t += (len(wave) + len(gap)) / SR
        audio = np.concatenate(parts)
        meta = {"id": a.id, "title": f"{len(pick)} held-out DSWP codas played one after another (0.6 s of silence between them)",
                "kind": "audio", "serve_audio": True, "segments": segments,
                "note": "stand-in recording: codas the maps were not fitted on, from the public DSWP release (CC BY 4.0)"}
    else:
        src = a.audio
        if a.video:   # the file the page plays; the embedded audio is decoded from it, so both share one clock
            tmp = d / "video.partial.mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "8", "-i", a.video, "-map", "0:v:0", "-map", "0:a:0",
                            "-vf", "scale=w=1280:h=1280:force_original_aspect_ratio=decrease:force_divisible_by=2",
                            "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(tmp)], check=True)
            tmp.rename(d / "video.mp4")
            src = str(d / "video.mp4")
        old = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        if a.keep_audio:   # already embedded: keep source.wav (and so the embeddings), only change how it is shown
            audio, _ = sf.read(d / "source.wav", dtype="float32")
        else:
            tmp = d / "source_raw.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", str(SR), str(tmp)], check=True)
            audio, _ = sf.read(tmp, dtype="float32")
            tmp.unlink()
        kind = "video" if a.video else "youtube" if a.youtube else "audio"
        meta = {"id": a.id, "title": a.title or old.get("title") or Path(a.video or a.audio).name, "kind": kind,
                "youtube": a.youtube, "video": "video.mp4" if a.video else None, "serve_audio": bool(a.serve_audio),
                "segments": [], "note": a.note if a.note is not None else old.get("note", "")}
        if a.video:
            meta["video_source"] = {"file": Path(a.video).name, "kept_audio": bool(a.keep_audio)}
    if not getattr(a, "keep_audio", False):
        sf.write(d / "source.wav", audio, SR, subtype="PCM_16")
    meta.update(duration=round(len(audio) / SR, 3), sample_rate=SR, sizes=list(SIZES), hop=HOP)
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"prepared {a.id}: {meta['duration']} s, {sum(len(starts(meta['duration'], s)) for s in SIZES)} windows -> {d}")


def stored_map(key: str, dev: str = "cpu"):
    """The map `key` exactly as the experiment fitted it, loaded from the weights dog_bridge.py saved
    (HK_WORK/dog_bridge/<RUN>[__nce|__mlp2]/maps/<key>.npz). These are the maps the vocabularies were built with, so a
    preview built from them matches its vocabularies, and building again gives the same words: nothing is trained here.

    File layout: mean_x, std_x, mean_y; `W` for a linear part (ridge, reduced rank, rotation, or the ridge map under
    a correction); `state.<i>.weight|bias` for the layers of an MLP (GELU between them, as in projection.mlp/mlp2)."""
    import torch
    from dog_bridge import projection
    seed_dir = WORKDIR / "_maps" / SEEDS_OF
    if key.startswith(SEEDS_OF + "_s"):   # a re-training of the collection: same recipe, another seed
        files, col = [seed_dir / f"seed_{key.rsplit('_s', 1)[1]}.npz"], json.loads((seed_dir / "collection.json").read_text())
        if not files[0].exists():
            raise FileNotFoundError(files[0])
    else:
        files = sorted((bridge_plan.WORK / "dog_bridge").glob(f"{RUN}*/maps/{key}.npz"))
        files = [f for f in files if f.parent.parent.name in (RUN, RUN + "__nce", RUN + "__mlp2")]
        col = None
    if len(files) != 1:
        raise FileNotFoundError(f"expected one stored map for {key}, found {[str(f) for f in files]}")
    z = np.load(files[0])
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    W = t(z["W"]) if "W" in z.files else None
    idx = sorted({int(n.split(".")[1]) for n in z.files if n.startswith("state.")})
    layers = [(t(z[f"state.{i}.weight"]), t(z[f"state.{i}.bias"])) for i in idx]
    assert W is not None or layers, files[0]

    def fn(Z):
        with torch.no_grad():
            out = []
            for i in range(0, len(Z), 8192):
                a = t(Z[i:i + 8192])
                y = a @ W if W is not None else 0
                h = a
                for n, (w, b) in enumerate(layers):
                    h = h @ w.T + b
                    if n < len(layers) - 1:
                        h = torch.nn.functional.gelu(h)
                out.append((y + h if layers else y).cpu().numpy())
            return np.concatenate(out)

    run = files[0].parent.parent.name   # the map's own held-out score, from the run that fitted and saved it
    if col is not None:
        sc, run = col["maps"][files[0].stem], "whale_seed_maps"
    else:
        sc = json.loads((bridge_plan.RUNS / run / "projection.json").read_text())["maps"][key]["fit_heldout_dogs"]
    return projection.Map(key, z["mean_x"], z["std_x"], z["mean_y"], fn,
                          {"file": str(files[0]), "run": run, "top1": sc["top1"], "top10": sc["top10"]})


def stage_png(wave: np.ndarray, sr: int, path: Path, height: int = 256) -> None:
    """The whole recording as one wide spectrogram, PX_PER_S columns per second: the page scrolls it past a fixed
    playhead, so the clicks of a coda are a few pixels apart instead of merging. Same colours as the map report."""
    import torch
    from PIL import Image
    ex = _load("bridge_examples")
    x = torch.as_tensor(wave, dtype=torch.float32)
    width = max(1, int(round(len(wave) / sr * PX_PER_S)))
    S = torch.stft(x, 1024, hop_length=max(1, sr // PX_PER_S), window=torch.hann_window(1024), center=True, return_complex=True).abs()
    db_ = 20 * torch.log10(S.clamp(min=1e-8))
    db_ = ((db_ - db_.max()).clamp(min=-70) + 70) / 70
    img = db_.flip(0).numpy()
    pos = img * (len(ex.RAMP) - 1)
    lo = np.floor(pos).astype(int).clip(0, len(ex.RAMP) - 2)
    rgb = ex.RAMP[lo] + (ex.RAMP[lo + 1] - ex.RAMP[lo]) * (pos - lo)[..., None]
    tmp = path.with_suffix(".partial.png")
    Image.fromarray(rgb.astype(np.uint8)).resize((width, height), Image.BILINEAR).save(tmp, format="PNG", optimize=True)
    tmp.rename(path)


def stage(a):
    """Write the scrolling spectrogram of every given audio recording and add it to its published index.json."""
    for rid in a.id:
        f = PUB / rid / "index.json"
        idx = json.loads(f.read_text())
        if idx.get("kind") != "audio" or not idx.get("audio"):
            print(f"{rid}: not a served audio recording; skipped", flush=True)
            continue
        wave, sr = sf.read(WORKDIR / rid / "source.wav", dtype="float32")
        stage_png(wave, sr, PUB / rid / "spectrogram.png")
        idx.update(spectrogram=f"whale/{rid}/spectrogram.png", spec_px_per_s=PX_PER_S)
        bridge_plan.write_atomic(f, json.dumps(idx))
        print(f"{rid}: spectrogram {len(wave) / sr:.1f} s x {PX_PER_S} px/s", flush=True)


def embed(a):
    import torch
    from hackatum.embed_audio import resample
    from hackatum.encoders import audio as encoders
    todo = []
    for rid in a.id:
        d = WORKDIR / rid
        f = d / f"emb_{a.model}.npz"
        if f.exists() and f.stat().st_mtime > (d / "source.wav").stat().st_mtime:
            print(f"{rid}: {f.name} is newer than the recording; kept", flush=True)
        else:
            todo.append(rid)
    if not todo:
        return
    enc = encoders.load(a.model, "cuda" if torch.cuda.is_available() else "cpu")
    layer = a.layer if a.layer is not None else int(enc.info.get("last_layer", enc.num_layers))
    for rid in todo:
        d = WORKDIR / rid
        wave, sr = sf.read(d / "source.wav", dtype="float32")
        out, t0 = {}, time.time()
        for size in SIZES:
            st, n = starts(len(wave) / sr, size), int(round(size * sr))
            vecs = []
            for i in range(0, len(st), 32):
                clips = [resample(wave[int(round(t * sr)):int(round(t * sr)) + n], sr, enc.sample_rate) for t in st[i:i + 32]]
                vecs.append(np.asarray(enc.embed(clips)[layer], dtype=np.float32))
            out[f"w{size:g}"] = np.concatenate(vecs)
            print(f"{rid} {a.model} layer {layer}: window {size:g} s, {len(st)} windows, {time.time() - t0:.0f} s", flush=True)
        np.savez(d / f"emb_{a.model}.partial.npz", layer=layer, **out)
        (d / f"emb_{a.model}.partial.npz").rename(d / f"emb_{a.model}.npz")


def build(a):
    import torch
    db, vr = _load("dog_bridge"), _load("bridge_vocab_report")
    from dog_bridge import projection, selection, store
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r = next(x for x in bridge_plan.plan() if x["name"] == RUN)
    rep = json.loads((bridge_plan.RUNS / RUN / "projection.json").read_text())
    layer, dst_layer = int(rep["best_layer"]), int(rep["dst_layer"])
    recs = []   # every recording of this build; the stored maps are loaded once and applied to all of them
    for rid in a.id:
        d = WORKDIR / rid
        meta = json.loads((d / "meta.json").read_text())
        wave, sr = sf.read(d / "source.wav", dtype="float32")
        Ew, Ec = np.load(d / "emb_wham.npz"), np.load(d / "emb_larger_clap_general.npz")
        assert int(Ew["layer"]) == layer, (rid, int(Ew["layer"]), layer)
        n_by_size = {f"{s:g}": int(len(starts(meta["duration"], s))) for s in SIZES}
        for s in SIZES:
            assert len(Ew[f"w{s:g}"]) == len(Ec[f"w{s:g}"]) == n_by_size[f"{s:g}"], (rid, s)
        recs.append({"id": rid, "dir": d, "meta": meta, "wave": wave, "sr": sr, "Ew": Ew, "Ec": Ec,
                     "out": PUB / rid, "n_by_size": n_by_size})
    w = store.windows(r["fit"], r["window"])
    X, C = store.audio(r["fit"], r["window"], r["src"], layer), store.audio(r["fit"], r["window"], r["dst"], dst_layer)
    groups = w.caller_id.where(w.caller_id.notna(), w.key).to_numpy()
    tr, _, _ = db.split_groups(groups, 0)
    unit = lambda Z: Z / np.linalg.norm(Z, axis=1, keepdims=True)
    Cn = unit(C)
    # key -> (title, kind, loader). Nothing is trained here: every map is loaded from the weights its experiment run
    # saved (stored_map), i.e. the very map its vocabularies were built with. A build therefore gives the same words
    # every time; before 2026-11-29 the maps were re-trained per build and the words of the trained maps moved.
    titles = {"ridge": ("Ridge", "linear"), "rrr32": ("Reduced rank 32", "linear"), "rrr128": ("Reduced rank 128", "linear"),
              "procrustes": ("Rotation (Procrustes)", "linear"), "mlp2": ("Two-layer MLP", "non-linear"),
              "mlp2_nce": ("Two-layer MLP + contrastive", "non-linear"), "mlp": ("Ridge + MLP correction", "non-linear"),
              "res_nce": ("Ridge + MLP correction + contrastive", "non-linear"),
              "res_nce_only": ("Ridge + MLP correction, contrastive only", "non-linear")}
    fits = {key: (title, kind, (lambda key=key: stored_map(key, dev))) for key, (title, kind) in titles.items()}
    for f in sorted((WORKDIR / "_maps" / SEEDS_OF).glob("seed_*.npz"), key=lambda f: int(f.stem.split("_")[1])):
        if ".partial" not in f.name:
            sd = f.stem.split("_")[1]
            fits[f"{SEEDS_OF}_s{sd}"] = (f"{titles[SEEDS_OF][0]}, re-trained with seed {sd}", "retrained",
                                         (lambda k=f"{SEEDS_OF}_s{sd}": stored_map(k, dev)))
    fits["clap"] = ("CLAP's own audio embedding (no map)", "reference", None)
    from dog_bridge import unpaired   # maps found without pairs, saved by their own jobs
    for ukind, utitle in unpaired.KINDS.items():
        try:
            um = unpaired.find(RUN, ukind, dev)
            fits[ukind] = (utitle, "unpaired", (lambda um=um: um))
        except FileNotFoundError as e:
            print(f"{ukind}: {e}", flush=True)
    vocab = vr.build(r)
    T, words = store.vocab(r["vocab"], "sound", r["dst"])
    row_of = {wd: i for i, wd in enumerate(words.word)}
    Tb, bwords = store.vocab(r["baseline_vocab"], "sound", r["dst"])
    tiered = {}                                              # hand-made lists with nested sizes: first N rows = N words
    for name in (*vr.TIERED, *TIERED_EXTRA):
        import pandas as pd
        tw = pd.read_parquet(bridge_plan.WORK / "vocab" / name / "words.parquet")
        tiered[name] = (store.vocab(name, "sound", r["dst"])[0], tw)
    report = bridge_plan.PUBLISH / "bridge_maps" / f"{RUN}.json"
    scores = {m["key"]: m for m in json.loads(report.read_text())["maps"]} if report.exists() else {}
    for rec in recs:
        rec["out"].mkdir(parents=True, exist_ok=True)
    index_maps = []
    for key, (title, kind, make) in fits.items():
        lkey = SEEDS_OF if kind == "retrained" else key   # re-trainings use the vocabularies built for the original map
        if f"sound/wn_freq/{lkey}" not in vocab["lists"]:
            print(f"{key}: no vocabularies built for this map; skipped", flush=True)
            continue
        m = make() if make else None
        Ytr = m.apply(X[tr]) if m else Cn[tr]
        mu = Ytr.mean(0)
        vocabs, T_of = [], {}
        for cset in ("wn_freq", "wn_rel"):
            cand = store.filter_words(words, **store.CANDIDATE_SETS[cset])
            if cset == "wn_rel":
                cand = cand[np.argsort(-(T[cand] @ (mu / np.linalg.norm(mu))))[:store.RELEVANT_TOP]]
            mean_t = T[cand].mean(0)
            for name, wl in vocab["lists"][f"sound/{cset}/{lkey}"].items():
                vid = f"{cset}/{name}"
                vocabs.append({"id": vid, "cands": cset, "method": name.split("/")[0], "size": name.split("/")[1], "words": wl})
                T_of[vid] = selection.prepare(T[[row_of[x] for x in wl]], mean_t, dev)
            vid = f"{cset}/handmade"
            vocabs.append({"id": vid, "cands": cset, "method": "handmade", "size": str(len(bwords)), "words": bwords.word.tolist()})
            T_of[vid] = selection.prepare(Tb, mean_t, dev)
            if cset == "wn_freq":   # the hand-made lists do not depend on the candidate pool: list them once
                listed = set()   # a later list repeats the smaller sizes of an earlier one: show each word list once
                for name, (Tt, tw) in tiered.items():
                    for size in sorted(tw.tier.unique()):
                        if tuple(tw.word[tw.tier <= size]) in listed:
                            continue
                        listed.add(tuple(tw.word[tw.tier <= size]))
                        vid = f"handmade/{name}/{size}"
                        vocabs.append({"id": vid, "cands": "handmade", "method": name, "size": str(size), "words": tw.word[tw.tier <= size].tolist()})
                        T_of[vid] = selection.prepare(Tt[:size], mean_t, dev)
        for rec in recs:
            windows = {}
            for size in SIZES:
                E = rec["Ew"][f"w{size:g}"] if m else None
                Y = selection.prepare(m.apply(E) if m else unit(rec["Ec"][f"w{size:g}"]), mu, dev)
                pred, sim = {}, {}
                k = min(TOPK, min(len(Tv) for Tv in T_of.values()))
                for vid, Tv in T_of.items():   # window-major: [window 0: rank 1..k, window 1: rank 1..k, ...]
                    v, i = (Y @ Tv.T).topk(k, dim=1)
                    pred[vid], sim[vid] = i.flatten().tolist(), [int(round(1000 * x)) for x in v.flatten().tolist()]
                windows[f"{size:g}"] = {"k": k, "pred": pred, "sim": sim}
            bridge_plan.write_atomic(rec["out"] / f"map_{key}.json", json.dumps({"map": key, "title": title, "vocabs": vocabs, "windows": windows}))
        sc = m.info if m is not None else scores.get(key, {})   # the score of the map that is actually applied
        index_maps.append({"key": key, "title": title, "kind": kind, "top1": sc.get("top1"), "top10": sc.get("top10")})
        print(f"{key}: {len(vocabs)} vocabularies x {len(recs)} recordings", flush=True)
    for rec in recs:
        meta, wave, sr, out, rid = rec["meta"], rec["wave"], rec["sr"], rec["out"], rec["id"]
        rms = {}
        for size in SIZES:
            n = int(round(size * sr))
            rms[f"{size:g}"] = [round(float(10 * np.log10(np.mean(wave[int(round(t * sr)):int(round(t * sr)) + n] ** 2) + 1e-12)), 1)
                               for t in starts(meta["duration"], size)]
        if meta.get("serve_audio"):
            sf.write(out / "audio.wav", wave, sr, subtype="PCM_16")
            stage_png(wave, sr, out / "spectrogram.png")
        if meta.get("video"):   # copy, then rename: a page that is open never sees half a file
            shutil.copyfile(rec["dir"] / meta["video"], out / "video.partial.mp4")
            (out / "video.partial.mp4").rename(out / "video.mp4")
        bridge_plan.write_atomic(out / "index.json", json.dumps({**meta, "run": RUN, "maps": index_maps, "n_windows": rec["n_by_size"], "rms_db": rms,
                                                                "audio": f"whale/{rid}/audio.wav" if meta.get("serve_audio") else None,
                                                                "video": f"whale/{rid}/video.mp4" if meta.get("video") else None,
                                                                "spectrogram": f"whale/{rid}/spectrogram.png" if meta.get("serve_audio") else None,
                                                                "spec_px_per_s": PX_PER_S,
                                                                "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z")}))
        print(f"done: {out}", flush=True)
    sources = [json.loads(f.read_text()) for f in sorted(PUB.glob("*/index.json"))]
    bridge_plan.write_atomic(PUB / "sources.json", json.dumps([{"id": s["id"], "title": s["title"], "kind": s["kind"], "duration": s["duration"]} for s in sources]))


def main(argv=None):
    os.umask(0o002)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--standin", action="store_true")
    p.add_argument("--id", default="dswp_heldout")
    p.add_argument("--n-clips", type=int, default=40)
    p.add_argument("--audio")
    p.add_argument("--video", help="video file: re-encoded and played by the page's own player, its audio is embedded")
    p.add_argument("--keep-audio", action="store_true", help="keep the existing source.wav and its embeddings (with --video)")
    p.add_argument("--title")
    p.add_argument("--youtube", help="YouTube video id: a link to the original; without --video the page embeds the YouTube player")
    p.add_argument("--serve-audio", action="store_true", help="only for recordings we are allowed to host")
    p.add_argument("--note")
    p = sub.add_parser("embed")
    p.add_argument("--id", nargs="+", default=["dswp_heldout"])
    p.add_argument("--model", required=True)
    p.add_argument("--layer", type=int)
    p = sub.add_parser("build")
    p.add_argument("--id", nargs="+", default=["dswp_heldout"])
    p = sub.add_parser("stage")
    p.add_argument("--id", nargs="+", default=["dswp_heldout"])
    a = ap.parse_args(argv)
    {"prepare": prepare, "embed": embed, "build": build, "stage": stage}[a.cmd](a)


if __name__ == "__main__":
    main()
