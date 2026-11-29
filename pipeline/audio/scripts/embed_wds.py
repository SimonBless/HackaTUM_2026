"""Embed a unified webdataset (datasets/wbs/<dataset>) per window with one or more audio encoders.

    python -I scripts/embed_wds.py zebra_finch --models birdmae_large aves_bio --windows whole 1s 5s 10s

Writes STORE/<dataset>/<window>/<model>/ (see src/hackatum/emb_store.py), skipping finished ones unless
--overwrite. Run each encoder in its own env (perch_v2: hk-perch, animal2vec: hk-a2v, CLAP: hk-text, else hk-audio).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/audio (audio_pipeline)

import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone

import numpy as np

from audio_pipeline import emb_store as es
from hackatum.embed_audio import resample, resampler_name
from hackatum.paths import REPO_ROOT


def _meta(enc, dataset, window, n_windows, arrays_dims: dict, seconds: float) -> dict:
    commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    last = int(enc.info.get("last_layer", enc.num_layers))
    layers = sorted(arrays_dims)
    default = int(enc.info.get("default_layer", last))
    return {**enc.info, "provenance": enc.info.get("provenance", "unspecified"),
            "pooling": enc.info.get("pooling", "unspecified"), "framework": enc.info.get("framework", "pytorch"),
            "model": enc.name, "dataset": dataset, "window": window, "n_windows": n_windows,
            "layers": layers, "last_layer": last, "default_layer": default if default in layers else max(layers),
            "dims": {str(k): int(d) for k, d in sorted(arrays_dims.items())}, "dtype": "float16",
            "normalised": False, "sample_rate": enc.sample_rate, "resampler": resampler_name(),
            "channel_rule": json.loads((es.window_dir(dataset, window) / "window.json").read_text())["channel"],
            "embed_seconds": round(seconds, 1), "git_commit": commit,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def _embed_into(dataset, window, enc, windows, target, layers_opt, batch_size, chunk, label) -> dict:
    """Embed the rows of `windows` (a subset of windows.parquet, ascending rows) into target/layer_XX.npy, whose
    row i is windows.row[i]. Returns {layer: dim}."""
    pos = windows.row.to_numpy()
    arrays, keep, t_start, done = {}, None, time.time(), 0
    for rows, waves in es.iter_audio(dataset, windows, enc.sample_rate, resample, chunk=chunk):
        local = np.searchsorted(pos, rows)
        order = np.argsort([len(w) for w in waves], kind="stable")
        for j in range(0, len(order), batch_size):
            idx = order[j:j + batch_size]
            res = enc.embed([waves[i] for i in idx])
            if keep is None:
                last = int(enc.info.get("last_layer", enc.num_layers))
                keep = sorted(res) if layers_opt == "all" else [last] if layers_opt == "last" else \
                    [int(x) for x in layers_opt.split(",")]
            for k in keep:
                x = np.asarray(res[k])
                if not np.isfinite(x).all():
                    raise ValueError(f"{enc.name} layer {k}: non-finite values")
                if k not in arrays:
                    arrays[k] = np.lib.format.open_memmap(target / f"layer_{k:02d}.npy", mode="w+",
                                                          dtype=np.float16, shape=(len(windows), x.shape[1]))
                arrays[k][local[idx]] = x.astype(np.float16)
        done += len(rows)
        print(f"{label}: {done}/{len(windows)} windows, {time.time() - t_start:.0f} s", flush=True)
    for a in arrays.values():
        a.flush()
    return {k: a.shape[1] for k, a in arrays.items()}


def embed_one(dataset, window, enc, layers_opt, batch_size, overwrite, chunk, part=None, nparts=1):
    out = es.model_dir(dataset, window, enc.name)
    if (out / "meta.json").exists() and not overwrite:
        print(f"skip {out} (exists)", flush=True)
        return
    windows = es.make_windows(dataset, window)
    t_start = time.time()
    if nparts > 1:  # one slice of the shards; `--finalize` joins the parts
        target = out.with_name(out.name + ".parts") / f"part_{part:03d}"
        if (target / "done.json").exists() and not overwrite:
            print(f"skip {target} (done)", flush=True)
            return
        shards = sorted(windows.shard.unique())
        sub = windows[windows.shard.isin(shards[part::nparts])]
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        dims = _embed_into(dataset, window, enc, sub, target, layers_opt, batch_size, chunk,
                           f"{dataset}/{window}/{enc.name} part {part}/{nparts}")
        np.save(target / "rows.npy", sub.row.to_numpy())
        meta = _meta(enc, dataset, window, len(windows), dims, time.time() - t_start)
        (target / "done.json").write_text(json.dumps(dict(meta, part=part, nparts=nparts, n_rows=len(sub)),
                                                     indent=1, default=str) + "\n")
        print(f"done part {part}/{nparts} of {out}: {len(sub)} windows", flush=True)
        return
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    dims = _embed_into(dataset, window, enc, windows, tmp, layers_opt, batch_size, chunk,
                       f"{dataset}/{window}/{enc.name}")
    meta = _meta(enc, dataset, window, len(windows), dims, time.time() - t_start)
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    print(f"done {out}: {len(windows)} windows, layers {meta['layers'][0]}..{meta['layers'][-1]}, "
          f"{meta['embed_seconds']} s", flush=True)


def finalize(dataset, window, model, nparts):
    """Join <model>.parts/part_*/ into <model>/ (same files as a single run), then delete the parts."""
    out = es.model_dir(dataset, window, model)
    pdir = out.with_name(out.name + ".parts")
    parts = [pdir / f"part_{i:03d}" for i in range(nparts)]
    missing = [p.name for p in parts if not (p / "done.json").exists()]
    if missing:
        raise SystemExit(f"parts not done: {missing}")
    metas = [json.loads((p / "done.json").read_text()) for p in parts]
    n = metas[0]["n_windows"]
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    seen = np.zeros(n, bool)
    for k in metas[0]["layers"]:
        full = np.lib.format.open_memmap(tmp / f"layer_{k:02d}.npy", mode="w+", dtype=np.float16,
                                         shape=(n, metas[0]["dims"][str(k)]))
        for p in parts:
            rows = np.load(p / "rows.npy")
            full[rows] = np.load(p / f"layer_{k:02d}.npy", mmap_mode="r")
            seen[rows] = True
        full.flush()
        del full
    if not seen.all():
        raise SystemExit(f"{(~seen).sum()} rows not covered by the parts")
    meta = {k: v for k, v in metas[0].items() if k not in ("part", "nparts", "n_rows")}
    meta.update(embed_seconds=round(sum(m["embed_seconds"] for m in metas), 1), n_parts=nparts,
                created=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    shutil.rmtree(pdir)
    problems = es.validate(dataset, window, model)
    print(f"finalized {out} from {nparts} parts; format: {problems or 'ok'}", flush=True)


def main() -> None:
    from hackatum.encoders import audio as audio_encoders

    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--windows", nargs="+", default=list(es.STANDARD_WINDOWS))
    ap.add_argument("--layers", default="all", help="all (default, the standard) | last | comma-separated indices; "
                    "anything but all is for quick tests only")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=512, help="windows decoded per step")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--part", type=int, help="with --nparts: embed only shards part, part+nparts, ... (one window)")
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--finalize", action="store_true", help="join the --nparts parts of one window and model")
    ap.add_argument("--no-catalog", action="store_true", help="skip rewriting catalog.parquet (parallel jobs)")
    a = ap.parse_args()
    os.umask(0o002)
    if a.finalize:
        for name in a.models:
            for w in a.windows:
                finalize(a.dataset, w, name, a.nparts)
        return
    if a.nparts > 1 and (a.part is None or len(a.windows) != 1):
        raise SystemExit("--nparts > 1 needs --part and exactly one window")
    for name in a.models:
        todo = [w for w in a.windows if a.overwrite or not (es.model_dir(a.dataset, w, name) / "meta.json").exists()]
        if not todo:
            print(f"skip {name}: all windows exist", flush=True)
            continue
        enc = audio_encoders.load(name, device=a.device)
        for w in todo:
            embed_one(a.dataset, w, enc, a.layers, a.batch_size, a.overwrite, a.chunk, a.part, a.nparts)
        del enc
    if not a.no_catalog:
        es.catalog()


if __name__ == "__main__":
    main()
