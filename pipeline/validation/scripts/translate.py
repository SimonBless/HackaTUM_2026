#!/usr/bin/env python
"""Translate the recordings of a benchmark into words with a stored projection (AGENTS.md V2). CPU, seconds.

    $PY -I pipeline/validation/scripts/translate.py --projection <name> --benchmark <name> [--window 10s]

Every window of every benchmark recording is projected into the text space and gets the nearest words of the
vocabulary (default: the words the projection was fitted on). A recording's translation is the nearest word of each
of its windows in time order. Written for every seed of the projection and for ``--controls`` random maps of the
same shape (the null a judge's verdict is compared with), in two decodings: ``nearest`` and ``centred``
(``validation_pipeline/translation.py``). No label is used; the label column is carried along for the scoring later.

    <HK_VALIDATION>/<projection>/_translation/<benchmark>.<window>/
        windows.parquet        one row per map, decoding and window: key, t0, t1, word_1..k, sim_1..k
        translations.parquet   one row per map, decoding and recording: key, label, n_windows, sentence
        translation.json       what was used, and how often each word was chosen
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_DIR))

from validation_pipeline import metrics, scoring, store, translation  # noqa: E402
from validation_pipeline.benchmark import load_benchmark  # noqa: E402
from validation_pipeline.projection import Projection, finished_seeds, model_pair  # noqa: E402

DECODINGS = {"nearest": lambda sims: sims, "centred": translation.centre}


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(STAGE_DIR), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--projection", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--window", help="window of the benchmark audio (default: the window the projection was fitted on)")
    parser.add_argument("--top-k", type=int, default=3, help="nearest words kept per window (the sentence uses the first)")
    parser.add_argument("--controls", type=int, default=5, help="random maps of the same shape, translated the same way")
    parser.add_argument("--rng-seed", type=int, default=0)
    args = parser.parse_args(argv)
    os.umask(0o002)

    pair = model_pair(args.projection)
    benchmark = load_benchmark(args.benchmark)
    windows = [w for w in pair.fit_windows if w != scoring.WHOLE]
    window = args.window or (windows[0] if len(windows) == 1 else None)
    if window is None:
        raise SystemExit(f"{pair.name} was fitted on {pair.fit_windows}: say which --window to translate in")
    entry = store.Entry("audio", benchmark.dataset, window, pair.audio_model, pair.audio_layer)
    if store.state(entry) != store.READY:
        raise SystemExit(f"{entry.label()} is {store.state(entry)}: the audio stage has to embed {benchmark.dataset} in "
                         f"{window} windows with {pair.audio_model} first (AGENTS.md V1, step 3)")
    if window in pair.fit_windows:
        scoring.check_window_rule(pair, entry)   # same length and stride as the fit
    rule = store.window_rule(entry)

    rec = scoring.benchmark_recordings(benchmark)
    label_of = {k: (rec.classes[y] if y >= 0 else None) for k, y in zip(rec.keys, rec.y)}
    x, rows = store.load(entry, lambda r: r["key"].astype(str).isin(label_of).to_numpy())
    order = np.lexsort((rows["t0"].to_numpy(), rows["key"].astype(str).to_numpy()))   # by recording, then by time
    x, rows = x[order], rows.iloc[order].reset_index(drop=True)
    keys = rows["key"].astype(str).to_numpy()
    missing = sorted(set(label_of) - set(keys))

    words, vocab_raw, vocab_source = translation.fit_vocabulary(args.projection)
    names = np.array(words, dtype=object)
    k = min(args.top_k, len(words))
    seeds = finished_seeds(args.projection)
    rng = np.random.default_rng(args.rng_seed)

    maps = []   # (name, kind, sims [n_windows, n_words])
    for seed in seeds:
        p = Projection.load(args.projection, seed)
        maps.append((f"seed_{seed}", "seed", p.project_audio(x) @ p.project_text(vocab_raw).T))
    p = Projection.load(args.projection, seeds[0])   # the controls keep its preprocessing and replace only the weight
    before, text = p.before_weight(x), p.project_text(vocab_raw)
    for i, score_map in enumerate(metrics.random_score_maps(p.weight.shape[0], text, args.controls, rng)):
        maps.append((f"control_{i}", "control", before @ score_map))

    window_frames, record_frames, usage = [], [], {}
    for name, kind, sims in maps:
        for decoding, fn in DECODINGS.items():
            s = fn(sims)
            top = translation.top_words(s, k)
            frame = pd.DataFrame({"map": name, "kind": kind, "decoding": decoding, "key": keys,
                                  "t0": rows["t0"].to_numpy(), "t1": rows["t1"].to_numpy()})
            for j in range(k):
                frame[f"word_{j + 1}"] = names[top[:, j]]
                frame[f"sim_{j + 1}"] = np.take_along_axis(sims, top[:, j:j + 1], axis=1)[:, 0].astype(np.float32)
            window_frames.append(frame)
            grouped = frame.groupby("key", sort=False)["word_1"].agg(list)
            record_frames.append(pd.DataFrame({
                "map": name, "kind": kind, "decoding": decoding, "key": grouped.index,
                "label": [label_of[key] for key in grouped.index], "n_windows": grouped.map(len).to_numpy(),
                "sentence": grouped.map(translation.sentence).to_numpy()}))
            counts = frame["word_1"].value_counts()
            usage[f"{name}/{decoding}"] = {"distinct_words": int(len(counts)), "top": counts.head(5).to_dict(),
                                           "share_of_most_frequent": float(counts.iloc[0] / len(frame)),
                                           "distinct_sentences": int(record_frames[-1]["sentence"].nunique())}

    out = translation.output_dir(pair.name, benchmark.name, window)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(window_frames, ignore_index=True).to_parquet(out / ".windows.parquet.tmp", index=False)
    pd.concat(record_frames, ignore_index=True).to_parquet(out / ".translations.parquet.tmp", index=False)
    (out / ".windows.parquet.tmp").rename(out / "windows.parquet")
    (out / ".translations.parquet.tmp").rename(out / "translations.parquet")
    meta = {"projection": pair.name, "benchmark": benchmark.name, "benchmark_sha256": benchmark.sha256,
            "dataset": benchmark.dataset, "audio": entry.label(), "window": window, "window_rule": rule,
            "classes": rec.classes, "n_recordings": int(len(set(keys))), "n_windows": int(len(keys)),
            "recordings_without_audio": missing, "vocabulary": {**vocab_source, "n_words": len(words)},
            "seeds": seeds, "controls": args.controls, "rng_seed": args.rng_seed, "top_k": k,
            "decodings": {"nearest": "the word with the highest cosine", "centred": "the word whose cosine is "
                          "highest after subtracting its mean and dividing by its spread over all windows"},
            "word_usage": usage, "command": " ".join(sys.argv), "git_commit": git_commit(),
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    (out / "translation.json").write_text(json.dumps(meta, indent=1))

    print(f"{pair.name} on {benchmark.name}: {meta['n_recordings']} recordings, {meta['n_windows']} windows of {window}, "
          f"{len(words)} words -> {out}")
    for key in (f"seed_{seeds[0]}/nearest", f"seed_{seeds[0]}/centred", "control_0/nearest", "control_0/centred"):
        u = usage.get(key)
        if u:
            print(f"  {key:28s} {u['distinct_words']:3d} distinct words, most frequent {u['share_of_most_frequent']:.0%} "
                  f"of windows, {u['distinct_sentences']} distinct sentences; top {list(u['top'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
