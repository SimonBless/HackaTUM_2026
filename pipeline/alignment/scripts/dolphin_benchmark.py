"""Dolphin translation benchmark: translate DOLPHINFREE recordings into words and let an LLM judge the result.

    AUD=~/miniconda3/envs/hk-audio/bin/python; PY=~/miniconda3/envs/hk-text/bin/python
    $AUD -s pipeline/alignment/scripts/dolphin_benchmark.py embed        # OpenWhistle embeddings of sliding windows
    $PY  -s pipeline/alignment/scripts/dolphin_benchmark.py translate    # fit the map, translate, write the preview data
    $PY  -s pipeline/alignment/scripts/dolphin_benchmark.py judge        # ask the LLM (needs the key file, see below)
    $PY  -s pipeline/alignment/scripts/dolphin_benchmark.py report       # numbers, tables, dashboard file

Setting (a teammate, 2026-11-29): audio model OpenWhistle wav2vec2; the map into CLAP is "ridge + MLP correction,
contrastive only", fitted on the OpenWhistle pretraining audio (10 s windows, the same split as the bridge-plan run
RUN); vocabulary = the hand-made basic communication list, 200 words ("the sound of {word}").

Benchmark: the 187 DOLPHINFREE recordings that have one behavioural state (travelling, attraction to the boat,
socialising, foraging, milling). For every window size and stride of the sweep a recording is translated as on the
preview page: every window gets its nearest word, quiet and low-confidence windows are dropped, repeats are merged.
The LLM then sees ONLY the word sequence and the five states (in random order, with one-line definitions): it
scores each state from 0 to 10 and names the best fit. It is never told the true state, so "how close is the
translation to the target" is the score it gave the true state, and it can be compared with the scores of the other
states, with shuffled labels, and with sentences of random words from the same vocabulary.

The OpenAI key is read from ~/.config/hackatum/openai_api_key (private file, never written to the repo or to logs).
Small outputs: pipeline/alignment/runs/<NAME>/; window embeddings: HK_WORK/dog_bridge/<NAME>/; the preview and the
benchmark table for the dashboard page /dolphin: HK_FLEET_PUBLISH/dolphin/.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import os
import random
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.append(str(HERE.parent))

import bridge_plan  # noqa: E402

NAME = "2026-11-29_dolphin-translation-benchmark"
RUN = "2026-11-28_bridge_openwhistle-to-dolphinfree_openwhistle_w2v2"
MODEL, DATASET, VOCAB = "openwhistle_w2v2", "dolphinfree", "basic_communication_v1"
SIZES, HOP = (2.0, 5.0, 10.0), 1.0
SWEEP = [(2.0, 1.0), (2.0, 2.0), (5.0, 1.0), (5.0, 5.0), (10.0, 1.0), (10.0, 10.0)]   # (window, stride) in seconds
MAPS = {"res_nce_only": "Ridge + MLP correction, contrastive only", "ridge": "Ridge"}
JUDGE = "gpt-5.5-2026-04-23"
KEY_FILE = Path.home() / ".config" / "hackatum" / "openai_api_key"
STATES = {   # DOLPHINFREE's behavioural states of the group, with a plain one-line description for the judge
    "travelling": "the group moves steadily in one direction",
    "foraging": "the group searches for or feeds on prey",
    "socialising": "the animals interact with each other: chasing, touching, playing, mating",
    "milling": "the group stays in one area and moves without a clear direction",
    "attraction to the boat": "the animals approach the boat and stay with it, for example riding its bow wave",
}
OUT, BIG, PUB = bridge_plan.RUNS / NAME, bridge_plan.WORK / "dog_bridge" / NAME, bridge_plan.PUBLISH / "dolphin"


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "__script", HERE.parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recordings() -> pd.DataFrame:
    from dog_bridge import store
    w = store.windows(DATASET, "whole")
    return w[w.behavior_label.notna()].reset_index(drop=True)


def starts(duration: float, size: float) -> np.ndarray:
    return np.arange(0, max(duration - size, 0) + 1e-9, HOP)


# ------------------------------------------------------------------------------------------------ 1. embed
def embed(a):
    import torch
    from hackatum.embed_audio import resample
    from hackatum.encoders import audio as encoders
    BIG.mkdir(parents=True, exist_ok=True)
    rec = recordings()
    layer = int(json.loads((bridge_plan.RUNS / RUN / "projection.json").read_text())["best_layer"])
    enc = encoders.load(MODEL, "cuda" if torch.cuda.is_available() else "cpu")
    t0, done = time.time(), 0
    for shard, part in rec.groupby("shard"):
        with tarfile.open(bridge_plan.WEBDATASETS / DATASET / shard) as t:
            for row in part.itertuples():
                f = BIG / "windows" / f"{row.key}.npz"
                if f.exists():
                    continue
                f.parent.mkdir(exist_ok=True)
                data, sr = sf.read(io.BytesIO(t.extractfile(f"{row.key}.flac").read()), dtype="float32", always_2d=True)
                wave = resample(data.mean(1), sr, enc.sample_rate)
                out = {}
                for size in SIZES:
                    st, n = starts(len(wave) / enc.sample_rate, size), int(round(size * enc.sample_rate))
                    clips = [wave[int(round(s * enc.sample_rate)):int(round(s * enc.sample_rate)) + n] for s in st]
                    out[f"w{size:g}"] = np.concatenate([np.asarray(enc.embed(clips[i:i + 32])[layer], np.float32)
                                                        for i in range(0, len(clips), 32)])
                    out[f"rms{size:g}"] = np.array([10 * np.log10(np.mean(c ** 2) + 1e-12) for c in clips], np.float32)
                listen = resample(wave, enc.sample_rate, 48000) if enc.sample_rate != 48000 else wave   # for the preview page
                sf.write(BIG / "windows" / f"{row.key}.wav", (listen / (np.abs(listen).max() or 1.0) * 0.9).astype(np.float32), 48000, subtype="PCM_16")
                np.savez(f, layer=layer, duration=len(wave) / enc.sample_rate, **out)
                done += 1
                if done % 20 == 0:
                    print(f"{done} recordings, {time.time() - t0:.0f} s", flush=True)
    print(f"embedded {done} new recordings ({len(rec)} labelled in total) with {MODEL} layer {layer} -> {BIG / 'windows'}")


# ------------------------------------------------------------------------------------------------ 2. translate
def clean(words: list[str], sim: np.ndarray, rms: np.ndarray, t0: np.ndarray, W: float, stride: float) -> list[dict]:
    """The clean-up of the preview page (whale.html, translate()): drop quiet windows and the least confident
    tenth, replace one odd word between two equal neighbours when windows overlap by at least half, merge repeats."""
    seq = [dict(t0=float(t), word=w, sim=float(s), rms=float(r)) for t, w, s, r in zip(t0, words, sim, rms)]
    if not seq:
        return []
    loud = max(x["rms"] for x in seq)
    seq = [x for x in seq if x["rms"] > loud - 35]
    if seq:
        s = sorted(x["sim"] for x in seq)
        thr = s[min(len(s) - 1, int(0.1 * len(s)))]
        seq = [x for x in seq if x["sim"] >= thr]
    if stride <= W / 2:
        for i in range(1, len(seq) - 1):
            if seq[i]["word"] != seq[i - 1]["word"] and seq[i - 1]["word"] == seq[i + 1]["word"] and seq[i + 1]["t0"] - seq[i - 1]["t0"] <= 2.5 * stride:
                seq[i]["word"] = seq[i - 1]["word"]
    segs = []
    for x in seq:
        if segs and segs[-1]["word"] == x["word"] and x["t0"] - segs[-1]["last"] <= max(W, 3 * stride) + 1e-9:
            segs[-1]["last"] = x["t0"]
            segs[-1]["n"] += 1
        else:
            segs.append(dict(word=x["word"], t0=x["t0"], last=x["t0"], n=1))
    return segs


def sentence(segs: list[dict]) -> str:
    words = [g["word"] for g in segs]
    return " · ".join(w for i, w in enumerate(words) if i == 0 or w != words[i - 1])


def translate(a):
    import torch
    db = _load("dog_bridge")
    from dog_bridge import projection, selection, store
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    r = next(x for x in bridge_plan.plan() if x["name"] == RUN)
    rep = json.loads((bridge_plan.RUNS / RUN / "projection.json").read_text())
    layer, dst_layer = int(rep["best_layer"]), int(rep["dst_layer"])
    lam = float(rep["layer_sweep"][str(layer)]["lam"])
    w = store.windows(r["fit"], r["window"])
    X, C = store.audio(r["fit"], r["window"], r["src"], layer), store.audio(r["fit"], r["window"], r["dst"], dst_layer)
    groups = w.caller_id.where(w.caller_id.notna(), w.key).to_numpy()
    tr, va, te = db.split_groups(groups, 0)
    batch = 1024
    fits = {"ridge": lambda: projection.ridge(X[tr], C[tr], lam),
            "res_nce_only": lambda: projection.mlp2(X[tr], C[tr], X[va], C[va], hidden=(4096,), ridge_lam=lam, lr=3e-4, dropout=0.5,
                                                    nce=0.5, loss="", epochs=60, batch=batch, seed=0, device=dev)}
    # how good is each map on OpenWhistle clips it never saw, and does it carry over to DOLPHINFREE (10 s windows)?
    Xd, Cd = store.audio(DATASET, "10s", r["src"], layer), store.audio(DATASET, "10s", r["dst"], dst_layer)
    maps, quality = {}, {}
    for key, make in fits.items():
        m = maps[key] = make()
        quality[key] = {"title": MAPS[key], "openwhistle_heldout": projection.score(m.apply(X[te]), C[te], m.mean_y),
                        "dolphinfree_10s": projection.score(m.apply(Xd), Cd, m.mean_y)}
        print(f"{key}: own clip found on held-out OpenWhistle {quality[key]['openwhistle_heldout']['top1']:.3f}, "
              f"on DOLPHINFREE {quality[key]['dolphinfree_10s']['top1']:.3f} (chance {1 / min(3000, len(Xd)):.4f})", flush=True)
    # vocabularies: the tiered hand-made list (first N rows = N words); words centred with the frequent-word pool
    T, words = store.vocab(r["vocab"], "sound", r["dst"])
    mean_t = T[store.filter_words(words, **store.CANDIDATE_SETS["wn_freq"])].mean(0)
    Tv, vw = store.vocab(VOCAB, "sound", r["dst"])
    vocab_words = vw.word.tolist()
    sizes_v = sorted(int(x) for x in vw.tier.unique())
    Tc = selection.prepare(Tv, mean_t, dev)
    rec = recordings()
    emb = {row.key: np.load(BIG / "windows" / f"{row.key}.npz") for row in rec.itertuples()}
    translations, preview = [], {}
    for key, m in maps.items():
        # every window of every recording through the map; centred with the mean over all DOLPHINFREE windows of
        # that size (a statistic that needs no labels), as the experiments centre a new dataset
        for size in SIZES:
            Y = {k: m.apply(e[f"w{size:g}"]) for k, e in emb.items()}
            mu = np.concatenate(list(Y.values())).mean(0)
            for row in rec.itertuples():
                S = selection.prepare(Y[row.key], mu, dev) @ Tc.T
                st = starts(float(emb[row.key]["duration"]), size)
                rms = emb[row.key][f"rms{size:g}"]
                for nv in sizes_v:
                    v, i = S[:, :nv].max(1)
                    preview.setdefault((key, row.key), {}).setdefault(f"{size:g}", {})[str(nv)] = (i.tolist(), [int(round(1000 * x)) for x in v.tolist()])
                    if nv != 200:
                        continue
                    for W, stride in SWEEP:
                        if W != size:
                            continue
                        step = int(round(stride / HOP))
                        shift = (W - min(stride, W)) / 2
                        idx = np.arange(0, len(st), step)
                        ws = [vocab_words[j] for j in i[idx].tolist()]
                        segs = clean(ws, v[idx].cpu().numpy(), rms[idx], st[idx] + shift, W, stride)
                        translations.append({"map": key, "window": W, "stride": stride, "key": row.key, "label": row.behavior_label,
                                             "n_windows": int(len(idx)), "n_segments": len(segs), "raw": " · ".join(ws), "sentence": sentence(segs)})
    pd.DataFrame(translations).to_json(OUT / "translations.json", orient="records", indent=1)
    (OUT / "map_quality.json").write_text(json.dumps(quality, indent=1))
    t = pd.DataFrame(translations)
    print(t.groupby(["map", "window", "stride"]).agg(recordings=("key", "size"), mean_words=("sentence", lambda s: s.str.count(" · ").add(1).mean()),
                                                     distinct=("sentence", lambda s: len({x for y in s for x in y.split(" · ")}))).round(1).to_string())
    # ---- preview data for the page (same file layout as the whale preview): a few recordings per state
    PUB.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    show = pd.concat([g.iloc[rng.permutation(len(g))[:a.per_state]] for _, g in rec.groupby("behavior_label")])
    sources = []
    for row in show.itertuples():
        d = PUB / row.key
        d.mkdir(exist_ok=True)
        dur = float(emb[row.key]["duration"])
        wave, sr = sf.read(BIG / "windows" / f"{row.key}.wav", dtype="float32")
        sf.write(d / "audio.wav", wave, sr, subtype="PCM_16")
        vocabs = [{"id": f"handmade/{VOCAB}/{nv}", "cands": "handmade", "method": VOCAB, "size": str(nv), "words": vocab_words[:nv]} for nv in sizes_v]
        for key in maps:
            wins = {s: {"pred": {f"handmade/{VOCAB}/{nv}": p[0] for nv, p in by.items()}, "sim": {f"handmade/{VOCAB}/{nv}": p[1] for nv, p in by.items()}}
                    for s, by in preview[(key, row.key)].items()}
            bridge_plan.write_atomic(d / f"map_{key}.json", json.dumps({"map": key, "title": MAPS[key], "vocabs": vocabs, "windows": wins}))
        title = f"{row.behavior_label}: recording {row.key[:10]}"
        index = {"id": row.key, "title": title, "kind": "audio", "serve_audio": True, "segments": [], "label": row.behavior_label,
                 "note": f"DOLPHINFREE (CC BY 4.0), observed state of the group: {row.behavior_label}", "duration": round(dur, 3),
                 "sample_rate": sr, "sizes": list(SIZES), "hop": HOP, "strides": [1, 2, 5, 10], "run": RUN,
                 "maps": [{"key": k, "title": MAPS[k], "kind": "non-linear" if k != "ridge" else "linear",
                           "top1": quality[k]["dolphinfree_10s"]["top1"]} for k in maps],
                 "n_windows": {f"{s:g}": int(len(starts(dur, s))) for s in SIZES},
                 "rms_db": {f"{s:g}": [round(float(x), 1) for x in emb[row.key][f"rms{s:g}"]] for s in SIZES},
                 "audio": f"dolphin/{row.key}/audio.wav", "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        bridge_plan.write_atomic(d / "index.json", json.dumps(index))
        sources.append({"id": row.key, "title": title, "kind": "audio", "duration": round(dur, 3), "label": row.behavior_label})
    old = json.loads((PUB / "sources.json").read_text()) if (PUB / "sources.json").exists() else []
    sources = [x for x in old if x.get("kind") == "video"] + sources      # videos added with video-build stay listed
    bridge_plan.write_atomic(PUB / "sources.json", json.dumps(sources))
    print(f"translations: {OUT / 'translations.json'}; preview for {len(sources)} recordings: {PUB}")


# ------------------------------------------------------------------------------------------------ a video of your own
V_SIZES, V_HOP = (1.0, 2.0, 5.0, 10.0), 0.25


def video_embed(a):
    """Audio of a video file -> OpenWhistle embeddings of sliding windows (every 0.25 s; sizes that fit the clip)."""
    import subprocess

    import torch
    from hackatum.embed_audio import resample
    from hackatum.encoders import audio as encoders
    d = BIG / "videos" / a.id
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.file, "-vn", "-ac", "1", "-ar", "48000", str(d / "audio.wav")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.file, "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-vf",
                    "scale='min(1280,iw)':-2", "-c:a", "aac", "-movflags", "+faststart", str(d / "video.mp4")], check=True)
    wave48, _ = sf.read(d / "audio.wav", dtype="float32")
    enc = encoders.load(MODEL, "cuda" if torch.cuda.is_available() else "cpu")
    layer = int(json.loads((bridge_plan.RUNS / RUN / "projection.json").read_text())["best_layer"])
    wave, sr = resample(wave48, 48000, enc.sample_rate), enc.sample_rate
    dur, out = len(wave) / sr, {}
    for size in [x for x in V_SIZES if x <= dur]:
        st, n = np.arange(0, dur - size + 1e-9, V_HOP), int(round(size * sr))
        clips = [wave[int(round(t * sr)):int(round(t * sr)) + n] for t in st]
        out[f"w{size:g}"] = np.concatenate([np.asarray(enc.embed(clips[i:i + 32])[layer], np.float32) for i in range(0, len(clips), 32)])
        out[f"rms{size:g}"] = np.array([10 * np.log10(np.mean(c ** 2) + 1e-12) for c in clips], np.float32)
    np.savez(d / "windows.npz", layer=layer, duration=dur, sizes=np.array([x for x in V_SIZES if x <= dur]), **out)
    (d / "meta.json").write_text(json.dumps({"id": a.id, "title": a.title or Path(a.file).name, "source_file": a.file, "duration": round(dur, 3)}))
    print(f"{a.id}: {dur:.1f} s, windows per size {{{', '.join(f'{k[1:]} s: {len(v)}' for k, v in out.items() if k.startswith('w'))}}} -> {d}")


def video_build(a):
    """Translate an embedded video with both maps and every size of the vocabulary; write the page's files."""
    import torch
    db = _load("dog_bridge")
    from dog_bridge import projection, selection, store
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r = next(x for x in bridge_plan.plan() if x["name"] == RUN)
    rep_ = json.loads((bridge_plan.RUNS / RUN / "projection.json").read_text())
    layer, dst_layer, lam = int(rep_["best_layer"]), int(rep_["dst_layer"]), float(rep_["layer_sweep"][str(rep_["best_layer"])]["lam"])
    w = store.windows(r["fit"], r["window"])
    X, C = store.audio(r["fit"], r["window"], r["src"], layer), store.audio(r["fit"], r["window"], r["dst"], dst_layer)
    groups = w.caller_id.where(w.caller_id.notna(), w.key).to_numpy()
    tr, va, _ = db.split_groups(groups, 0)
    maps = {"res_nce_only": projection.mlp2(X[tr], C[tr], X[va], C[va], hidden=(4096,), ridge_lam=lam, lr=3e-4, dropout=0.5, nce=0.5,
                                            loss="", epochs=60, batch=1024, seed=0, device=dev),
            "ridge": projection.ridge(X[tr], C[tr], lam)}
    T, words = store.vocab(r["vocab"], "sound", r["dst"])
    mean_t = T[store.filter_words(words, **store.CANDIDATE_SETS["wn_freq"])].mean(0)
    Tv, vw = store.vocab(VOCAB, "sound", r["dst"])
    vocab_words, sizes_v = vw.word.tolist(), sorted(int(x) for x in vw.tier.unique())
    Tc = selection.prepare(Tv, mean_t, dev)
    quality = json.loads((OUT / "map_quality.json").read_text()) if (OUT / "map_quality.json").exists() else {}
    for vid in [a.id] if a.id else [p.name for p in sorted((BIG / "videos").iterdir())]:
        src = BIG / "videos" / vid
        meta, e = json.loads((src / "meta.json").read_text()), np.load(src / "windows.npz")
        sizes = [float(x) for x in e["sizes"]]
        d = PUB / vid
        d.mkdir(parents=True, exist_ok=True)
        (d / "video.mp4").write_bytes((src / "video.mp4").read_bytes())
        vocabs = [{"id": f"handmade/{VOCAB}/{nv}", "cands": "handmade", "method": VOCAB, "size": str(nv), "words": vocab_words[:nv]} for nv in sizes_v]
        for key, m in maps.items():
            wins = {}
            for size in sizes:
                Y = m.apply(e[f"w{size:g}"])
                # centred with the clip's own mean over its windows of this size: no other recording of its kind exists
                S = selection.prepare(Y, Y.mean(0), dev) @ Tc.T
                pred, sim = {}, {}
                for nv in sizes_v:
                    v, i = S[:, :nv].max(1)
                    pred[f"handmade/{VOCAB}/{nv}"], sim[f"handmade/{VOCAB}/{nv}"] = i.tolist(), [int(round(1000 * x)) for x in v.tolist()]
                wins[f"{size:g}"] = {"pred": pred, "sim": sim}
            bridge_plan.write_atomic(d / f"map_{key}.json", json.dumps({"map": key, "title": MAPS[key], "vocabs": vocabs, "windows": wins}))
        index = {"id": vid, "title": meta["title"], "kind": "video", "video": f"dolphin/{vid}/video.mp4", "serve_audio": False, "segments": [],
                 "note": "your video; the map was fitted on OpenWhistle audio and has never seen this recording", "duration": meta["duration"],
                 "sizes": sizes, "hop": V_HOP, "strides": [0.25, 0.5, 1, 2], "run": RUN,
                 "maps": [{"key": k, "title": MAPS[k], "kind": "non-linear" if k != "ridge" else "linear",
                           "top1": quality.get(k, {}).get("dolphinfree_10s", {}).get("top1")} for k in maps],
                 "n_windows": {f"{s_:g}": int(len(e[f"w{s_:g}"])) for s_ in sizes},
                 "rms_db": {f"{s_:g}": [round(float(x), 1) for x in e[f"rms{s_:g}"]] for s_ in sizes},
                 "audio": None, "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        bridge_plan.write_atomic(d / "index.json", json.dumps(index))
        listed = json.loads((PUB / "sources.json").read_text()) if (PUB / "sources.json").exists() else []
        listed = [{"id": vid, "title": meta["title"], "kind": "video", "duration": meta["duration"]}] + [x for x in listed if x["id"] != vid]
        bridge_plan.write_atomic(PUB / "sources.json", json.dumps(listed))
        print(f"{vid}: {meta['duration']} s, sizes {sizes} -> {d}")


# ------------------------------------------------------------------------------------------------ 3. judge
def prompt_for(text: str, order: list[str]) -> list[dict]:
    states = "\n".join(f"- {s}: {STATES[s]}" for s in order)
    return [{"role": "system", "content": "You judge an experimental system that turns underwater recordings of a group of common "
             "dolphins into a sequence of words. Each word stands for a few seconds of sound, in the order they occurred. The words "
             "come from a small general vocabulary. You see only the word sequence. Decide how well it fits each of five "
             "behavioural states of the group. Answer with JSON only."},
            {"role": "user", "content": f"Word sequence:\n{text}\n\nBehavioural states:\n{states}\n\nFor every state give an integer "
             "score from 0 (does not fit at all) to 10 (fits very well), judging only by the words. Then name the single best-fitting "
             'state. JSON format: {"scores": {"<state>": <0-10>, ...}, "best": "<state>"}'}]


def ask(messages: list[dict], key: str) -> dict:
    body = json.dumps({"model": JUDGE, "messages": messages, "response_format": {"type": "json_object"}, "max_completion_tokens": 2000}).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=body,
                                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                out = json.load(resp)
            ans = json.loads(out["choices"][0]["message"]["content"])
            assert set(ans["scores"]) == set(STATES) and ans["best"] in STATES, ans
            return {"scores": {k: int(v) for k, v in ans["scores"].items()}, "best": ans["best"], "tokens": out["usage"]["total_tokens"]}
        except Exception as e:  # rate limits, timeouts, malformed answers: wait and ask again
            err = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(3 * (attempt + 1))
    return {"error": err}


def judge(a):
    key = KEY_FILE.read_text().strip()
    t = pd.read_json(OUT / "translations.json")
    t = t[t["map"].isin(a.maps.split(","))]
    items = [dict(kind="translation", map=r.map, window=r.window, stride=r.stride, key=r.key, text=r.sentence) for r in t.itertuples()]
    # control: sentences of random words from the same vocabulary, as long as the real ones (main setting only)
    from dog_bridge import store
    vocab_words = store.vocab(VOCAB, "sound", "larger_clap_general")[1].word.tolist()
    main = t[(t["map"] == a.maps.split(",")[0]) & (t.window == a.control_window) & (t.stride == a.control_stride)]
    rnd = random.Random(0)
    for r in main.itertuples():
        n = r.sentence.count(" · ") + 1
        items.append(dict(kind="random_words", map=r.map, window=r.window, stride=r.stride, key=r.key, text=" · ".join(rnd.choices(vocab_words, k=n))))
    cache_file = OUT / "judge_cache.jsonl"
    cache = {}
    if cache_file.exists():
        for line in cache_file.read_text().splitlines():
            x = json.loads(line)
            cache[x["id"]] = x
    todo = []
    for it in items:
        order = list(STATES)
        random.Random(hashlib.sha256((it["kind"] + it["key"] + it["text"]).encode()).hexdigest()).shuffle(order)
        it["order"] = order
        it["id"] = hashlib.sha256(json.dumps([JUDGE, it["text"], order]).encode()).hexdigest()[:24]
        if it["id"] not in cache:
            todo.append(it)
    print(f"{len(items)} items, {len(items) - len(todo)} already judged, asking {JUDGE} for {len(todo)}", flush=True)

    def work(it):
        ans = ask(prompt_for(it["text"], it["order"]), key)
        return {"id": it["id"], "text": it["text"], "order": it["order"], **ans}

    with ThreadPoolExecutor(a.threads) as pool, open(cache_file, "a") as f:
        for n, x in enumerate(pool.map(work, todo), 1):
            if "error" not in x:
                cache[x["id"]] = x
                f.write(json.dumps(x) + "\n")
                f.flush()
            if n % 100 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)
    rows = []
    for it in items:
        x = cache.get(it["id"])
        if x:
            rows.append({k: it[k] for k in ("kind", "map", "window", "stride", "key", "text")} | {"best": x["best"], "tokens": x.get("tokens"),
                                                                                                    **{f"score:{s}": x["scores"][s] for s in STATES}})
    pd.DataFrame(rows).to_csv(OUT / "judgements.csv", index=False)
    print(f"judged {len(rows)} of {len(items)}; tokens used in new calls: {sum(x.get('tokens') or 0 for x in rows)}")


# ------------------------------------------------------------------------------------------------ 4. report
def report(a):
    j = pd.read_csv(OUT / "judgements.csv")
    lab = recordings().set_index("key").behavior_label
    j["label"] = j.key.map(lab)
    states = list(STATES)
    S = j[[f"score:{s}" for s in states]].to_numpy()
    j["true_score"] = [S[i, states.index(l)] for i, l in enumerate(j.label)]
    j["other_score"] = [(S[i].sum() - S[i, states.index(l)]) / (len(states) - 1) for i, l in enumerate(j.label)]
    j["correct"] = j.best == j.label
    rng = np.random.default_rng(0)
    out = []
    for (kind, mp, W, st), g in j.groupby(["kind", "map", "window", "stride"]):
        y = g.label.to_numpy()
        Sg = g[[f"score:{s}" for s in states]].to_numpy()
        best = g.best.to_numpy()
        acc = float((best == y).mean())
        recall = [float((best[y == s] == s).mean()) for s in states if (y == s).any()]
        gap = float((g.true_score - g.other_score).mean())
        col = {s: i for i, s in enumerate(states)}
        null_acc, null_gap = [], []
        for _ in range(a.permutations):                       # what the same answers score against shuffled labels
            yp = rng.permutation(y)
            null_acc.append((best == yp).mean())
            ts = Sg[np.arange(len(yp)), [col[s] for s in yp]]
            null_gap.append((ts - (Sg.sum(1) - ts) / (len(states) - 1)).mean())
        out.append({"kind": kind, "map": mp, "window": W, "stride": st, "n": len(g), "accuracy": acc, "balanced_accuracy": float(np.mean(recall)),
                    "chance": 1 / len(states), "majority": float(pd.Series(y).value_counts(normalize=True).iloc[0]),
                    "accuracy_shuffled_labels": float(np.mean(null_acc)), "p_accuracy": float((np.array(null_acc) >= acc).mean()),
                    "score_true_state": float(g.true_score.mean()), "score_other_states": float(g.other_score.mean()), "score_gap": gap,
                    "p_score_gap": float((np.array(null_gap) >= gap).mean()),
                    "answers": {s: int((best == s).sum()) for s in states}, "truth": {s: int((y == s).sum()) for s in states},
                    "mean_words": float(g.text.str.count(" · ").add(1).mean())})
    res = {"name": NAME, "judge": JUDGE, "audio_model": MODEL, "fit": "openwhistle (10 s windows)", "vocabulary": f"{VOCAB}, 200 words",
           "states": STATES, "rows": out, "map_quality": json.loads((OUT / "map_quality.json").read_text()),
           "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    ex = j[(j.kind == "translation") & (j["map"] == "res_nce_only") & (j.window == a.example_window) & (j.stride == a.example_stride)]
    res["examples"] = [{"key": x["key"], "label": x["label"], "text": x["text"], "best": x["best"],
                        "scores": {st: int(x[f"score:{st}"]) for st in states}}
                       for x in ex.groupby("label").head(3).to_dict("records")]
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    PUB.mkdir(parents=True, exist_ok=True)
    bridge_plan.write_atomic(PUB / "benchmark.json", json.dumps(res))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(out).drop(columns=["answers", "truth", "chance"]).round(3).to_string())
    for r in out:
        if r["kind"] == "translation" and r["map"] == "res_nce_only":
            print(f"window {r['window']:g} stride {r['stride']:g}: answers {r['answers']}")
    print("truth", out[0]["truth"])


def main(argv=None):
    os.umask(0o002)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("embed")
    p = sub.add_parser("translate")
    p.add_argument("--per-state", type=int, default=3, help="recordings per behavioural state on the preview page")
    p = sub.add_parser("video-embed", help="a video of your own: audio -> window embeddings (run in the hk-audio env)")
    p.add_argument("--file", required=True)
    p.add_argument("--id", required=True, help="short name used in file paths")
    p.add_argument("--title")
    p = sub.add_parser("video-build", help="translate embedded videos and put them on the preview page (hk-text env)")
    p.add_argument("--id")
    p = sub.add_parser("judge")
    p.add_argument("--maps", default="res_nce_only,ridge")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--control-window", type=float, default=5.0)
    p.add_argument("--control-stride", type=float, default=5.0)
    p = sub.add_parser("report")
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--example-window", type=float, default=5.0)
    p.add_argument("--example-stride", type=float, default=5.0)
    a = ap.parse_args(argv)
    {"embed": embed, "translate": translate, "judge": judge, "report": report, "video-embed": video_embed, "video-build": video_build}[a.cmd](a)


if __name__ == "__main__":
    main()
