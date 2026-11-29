"""Tiny synthetic manifest + audio + text cache + results, for developing and testing the viewer.

Everything is written below explicit directories (never the shared storage), using the same relative layout as
`hackatum.paths` / `hackatum.cache` / `hackatum.results`:

    <work>/manifests/<dataset>.parquet
    <work>/audio_cache/<dataset>/<clip_id>.wav            synthetic tones, one pitch pattern per class
    <work>/emb/text/<dataset>/<text_encoder>/<text_set>/{emb.npy,texts.parquet,info.json}
    <results>/<run_id>.json
    <results>/per_clip/<run_id>.parquet                     clip_id, text_ids (top-3), scores (top-3)
    <results>/per_clip/<run_id>_mapped.npz                  optional: mapped audio + text points for the scatter
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from hackatum import manifest

CLASSES = {  # label -> (base frequency Hz, descriptions)
    "song": (660.0, ["a long melodic song with repeated syllables", "a structured warbling song",
                     "a bird singing a complex tune"]),
    "alarm": (1800.0, ["a sharp, repeated alarm call", "a loud harsh warning call", "short urgent chirps"]),
    "contact": (440.0, ["a soft contact call between group members", "a quiet short call to stay in touch",
                        "a gentle repeated peep"]),
    "begging": (1200.0, ["a nestling begging for food", "noisy high begging calls", "rapid begging squeaks"]),
}


def _tone(freq: float, sr: int, dur: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    vib = 1 + 0.05 * np.sin(2 * np.pi * rng.uniform(3, 8) * t)
    phase = 2 * np.pi * np.cumsum(freq * rng.uniform(0.9, 1.1) * vib) / sr
    env = np.clip(np.sin(np.pi * t / dur), 0, 1) ** 0.5
    pulses = (np.sin(2 * np.pi * rng.uniform(2, 6) * t) > -0.3).astype(float)
    x = 0.4 * env * pulses * (np.sin(phase) + 0.3 * np.sin(2 * phase)) + 0.01 * rng.standard_normal(t.size)
    return x.astype(np.float32)


def make_fake(work: Path, results: Path, n_clips: int = 40, dataset: str = "fake_birds",
              audio_encoder: str = "fakeenc", text_encoder: str = "faketext", text_set: str = "desc_v1",
              method: str = "geowarp", seed: int = 0, sr: int = 22050, dur: float = 2.0,
              n_unlabelled: int = 8, run_id: str | None = None, acc: float = 0.55) -> str:
    """Write a complete fake run and return its run_id."""
    rng = np.random.default_rng(seed)
    work, results = Path(work), Path(results)
    labels = list(CLASSES)
    audio_dir = work / "audio_cache" / dataset
    audio_dir.mkdir(parents=True, exist_ok=True)

    # --- manifest + audio
    rows = []
    for i in range(n_clips):
        lab = labels[i % len(labels)]
        unl = i >= n_clips - n_unlabelled
        clip_id = f"{dataset}_{i:04d}"
        path = audio_dir / f"{clip_id}.wav"
        sf.write(path, _tone(CLASSES[lab][0], sr, dur, rng), sr, subtype="PCM_16")
        rows.append(dict(clip_id=clip_id, dataset=dataset, audio_path=str(path), sample_rate=sr, duration_s=dur,
                         source="synthetic", species="zebra finch" if not unl else "",
                         call_type="" if unl else lab, caller_id="", split="unlabelled" if unl else "fit",
                         _true=lab))
    df = pd.DataFrame(rows)
    true = df.pop("_true").to_numpy()
    (work / "manifests").mkdir(parents=True, exist_ok=True)
    manifest.validate(df).to_parquet(work / "manifests" / f"{dataset}.parquet", index=False)

    # --- text cache
    texts = pd.DataFrame([dict(text_id=f"{lab}_{j}", text=t, label_level="call_type", label=lab, template="")
                          for lab in labels for j, t in enumerate(CLASSES[lab][1])])
    d = 16
    centers = {lab: rng.standard_normal(d) * 3 for lab in labels}
    temb = np.stack([centers[lab] + rng.standard_normal(d) for lab in texts["label"]])
    tdir = work / "emb" / "text" / dataset / text_encoder / text_set
    tdir.mkdir(parents=True, exist_ok=True)
    np.save(tdir / "emb.npy", temb.astype(np.float16))
    texts.to_parquet(tdir / "texts.parquet", index=False)
    (tdir / "info.json").write_text(json.dumps({"model": text_encoder, "fake": True}))

    # --- "mapped" audio points: near their class centre with probability ~acc, else near a random one
    aemb = []
    for lab in true:
        c = lab if rng.random() < acc else labels[rng.integers(len(labels))]
        aemb.append(centers[c] + 1.5 * rng.standard_normal(d))
    aemb = np.stack(aemb)

    def _norm(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    sim = _norm(aemb) @ _norm(temb).T
    top = np.argsort(-sim, axis=1)[:, :3]
    per_clip = pd.DataFrame({
        "clip_id": df["clip_id"],
        "text_ids": [list(texts["text_id"].to_numpy()[t]) for t in top],
        "scores": [list(sim[i, t].astype(float)) for i, t in enumerate(top)],
    })

    run_id = run_id or f"2026-11-28T12-00_{dataset}_{audio_encoder}_{text_encoder}_{method}_s{seed}"
    (results / "per_clip").mkdir(parents=True, exist_ok=True)
    per_clip.to_parquet(results / "per_clip" / f"{run_id}.parquet", index=False)
    np.savez_compressed(results / "per_clip" / f"{run_id}_mapped.npz", audio=aemb.astype(np.float32),
                        audio_ids=df["clip_id"].to_numpy(str), text=temb.astype(np.float32),
                        text_ids=texts["text_id"].to_numpy(str))

    lab_mask = df["split"] != "unlabelled"
    top1_lab = texts["label"].to_numpy()[top[:, 0]]
    got = float(np.mean(top1_lab[lab_mask] == true[lab_mask]))
    chance = 1 / len(labels)
    result = {
        "run_id": run_id, "dataset": dataset, "audio_encoder": audio_encoder, "audio_variant": "resample",
        "layer": 12, "text_encoder": text_encoder, "text_set": text_set, "method": method, "seed": seed,
        "params": {"C": 4, "n_iter": 100, "fake": True},
        "metrics": {"call_type": {"acc": got, "chance": chance, "p_value": 0.02 if got > 0.4 else 0.4,
                                  "n_null": 50}},
        "baselines": {
            "shuffled_text": {"call_type": {"acc": float(chance + rng.normal(0, 0.03)), "chance": chance}},
            "random_rotation": {"call_type": {"acc": float(chance + rng.normal(0, 0.03)), "chance": chance}},
        },
        "per_clip": f"per_clip/{run_id}.parquet",
        "mapped": f"per_clip/{run_id}_mapped.npz",
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{run_id}.json").write_text(json.dumps(result, indent=2))
    return run_id
