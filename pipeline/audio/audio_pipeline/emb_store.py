"""Embedding store for the unified WebDatasets (datasets/wbs): audio/<dataset>/<window>/<model>/.

Layout under STORE (default ~/embeddings/audio):

    <dataset>/<window>/windows.parquet            one row per window, row i <-> row i of every embedding file
    <dataset>/<window>/window.json                window rule, channel rule, source webdataset build
    <dataset>/<window>/annotations/<name>.parquet model-independent per-window annotations (e.g. is_silent),
                                                  columns: row + one or more value columns
    <dataset>/<window>/<model>/layer_<kk>.npy     float16 [n_windows, dim], raw (not normalised), pooled per window;
                                                  EVERY layer of the encoder is stored (kk = 00 pre-transformer
                                                  input if exposed, 01..L blocks); meta.json["layers"] lists them
    <dataset>/<window>/<model>/meta.json          encoder info, layers, default_layer, resampler, timing
    <dataset>/<window>/<model>/annotations/<name>.parquet   model-specific annotations (same format)
    catalog.parquet                               every (dataset, window, model) with sizes; `catalog()` rebuilds

Windows ("whole", "1s", "5s", "10s", any "<x>s"):
  whole   one window per webdataset sample (the full file)
  <x>s    consecutive non-overlapping windows of x seconds from t=0. The last, shorter window is kept if it is at
          least x/2 long or if it is the only window (clips shorter than x give one window = the whole clip). Nothing
          is zero-padded here; encoders with a fixed input length pad internally (see the model's meta.json).
Multichannel audio is mixed to mono by averaging, except datasets in CHANNEL (e.g. zebra finch: channel 0, the
louder of two different microphones, as in the experiment manifests).

windows.parquet columns: row, key, win_idx, t0, t1, duration_s, shard, split, species, behavior_label,
behavior_label_kind, caller_id, sample_rate (native), channels, event_labels (labels of `events` overlapping the
window), experiment_clip_ids (this repo's manifest clips overlapping the window).

Usage:
    from audio_pipeline import emb_store as es
    X, df = es.load("zebra_finch", "whole", "birdmae_large")              # default layer, float32
    X, ks, df = es.load_layers("zebra_finch", "whole", "birdmae_large")     # [n_layers, n_windows, dim]
    X, df = es.load("zebra_finch", "1s", "aves_bio", layer=6, annotations=["is_silent"],
                    where=lambda d: ~d.is_silent)
    es.add_annotation("zebra_finch", "1s", "is_silent", df[["row"]].assign(is_silent=...))
    es.catalog()
"""

import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from hackatum.paths import WORK
from audio_pipeline.wds import WEBDATASETS

STORE = Path(os.environ.get("HK_EMB_STORE", WORK / "audio"))
CHANNEL = {"zebra_finch": 0}  # dataset -> channel index; others: mean over channels
STANDARD_WINDOWS = ("whole", "1s", "5s", "10s")


# ------------------------------------------------------------------ paths and window rule
def window_dir(dataset: str, window: str) -> Path:
    return STORE / dataset / window


def model_dir(dataset: str, window: str, model: str) -> Path:
    return STORE / dataset / window / model


def window_length(window: str) -> float | None:
    if window == "whole":
        return None
    if window.endswith("s"):
        return float(window[:-1])
    raise ValueError(f"window must be 'whole' or '<seconds>s', got {window!r}")


def spans(duration: float, length: float | None) -> list[tuple[float, float]]:
    """(t0, t1) windows of one file, see module docstring."""
    if length is None or duration <= length:
        return [(0.0, duration)]
    out, t = [], 0.0
    while t < duration - 1e-9:
        t1 = min(t + length, duration)
        if t1 - t >= length / 2 or not out:
            out.append((t, t1))
        t += length
    return out


# ------------------------------------------------------------------ reading the webdataset
def _tar_samples(path: Path, with_audio: bool = True):
    """Yield (key, meta, flac bytes or None) in tar order."""
    with tarfile.open(path) as tar:
        pending = {}
        for m in tar:
            key, ext = m.name.split(".", 1)
            if ext == "flac" and not with_audio:
                continue
            pending.setdefault(key, {})[ext] = tar.extractfile(m).read()
            d = pending[key]
            if "json" in d and ("flac" in d or not with_audio):
                del pending[key]
                yield key, json.loads(d["json"]), d.get("flac")


def wds_dir(dataset: str) -> Path:
    return WEBDATASETS / dataset


def make_windows(dataset: str, window: str, overwrite: bool = False) -> pd.DataFrame:
    """Build (or load) windows.parquet for one dataset and window. Reads only the JSONs of the webdataset."""
    d = window_dir(dataset, window)
    p = d / "windows.parquet"
    src = wds_dir(dataset)
    info = json.loads((src / "info.json").read_text())
    if p.exists() and not overwrite:
        spec = json.loads((d / "window.json").read_text())
        if spec["wds_built"] != info["built"]:
            raise RuntimeError(f"{d}: webdataset was rebuilt since the windows were made; rebuild windows and "
                               f"embeddings (overwrite=True)")
        return pd.read_parquet(p)
    index = pd.read_parquet(src / "index.parquet")
    length = window_length(window)
    rows = []
    for shard in sorted(index.shard.unique()):
        for key, m, _ in _tar_samples(src / shard, with_audio=False):
            a = m["audio"]
            for i, (t0, t1) in enumerate(spans(a["duration_s"], length)):
                ev = [e.get("label") for e in m["events"] if e["t0"] < t1 and e["t1"] > t0]
                ex = [c["clip_id"] for c in m["experiment_clips"] if c["t0"] < t1 and c["t1"] > t0]
                rows.append(dict(key=key, win_idx=i, t0=round(t0, 6), t1=round(t1, 6), duration_s=round(t1 - t0, 6),
                                 shard=shard, split=m["split"], species=m["species"],
                                 behavior_label=m["behavior_label"], behavior_label_kind=m["behavior_label_kind"],
                                 caller_id=m["caller_id"], sample_rate=a["sample_rate"], channels=a["channels"],
                                 event_labels=ev, experiment_clip_ids=ex))
    df = pd.DataFrame(rows)
    df.insert(0, "row", np.arange(len(df)))
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    spec = dict(dataset=dataset, window=window, length_s=length, hop_s=length,
                rule="whole file" if length is None else "non-overlapping from t=0; last window kept if >= half "
                "length or the only one; no padding",
                channel=f"channel {CHANNEL[dataset]}" if dataset in CHANNEL else "mean over channels",
                n_windows=len(df), wds=str(src), wds_built=info["built"], wds_git_commit=info.get("git_commit"))
    (d / "window.json").write_text(json.dumps(spec, indent=1) + "\n")
    return df


def iter_audio(dataset: str, windows: pd.DataFrame, target_sr: int, resample, chunk: int = 256):
    """Yield (rows [array], waveforms [list of mono float32 at target_sr]) in windows.parquet order.

    Each file is decoded once, mixed to mono (channel rule), resampled once, then cut into its windows."""
    import soundfile as sf

    by_key = {k: g for k, g in windows.groupby("key", sort=False)}
    rows, waves = [], []
    for shard in windows.shard.unique():
        for key, _, flac in _tar_samples(wds_dir(dataset) / shard):
            g = by_key.get(key)
            if g is None:
                continue
            x, sr = sf.read(io.BytesIO(flac), dtype="float32", always_2d=True)
            x = x[:, CHANNEL[dataset]] if dataset in CHANNEL else x.mean(axis=1)
            x = resample(x, sr, target_sr)
            for r, t0, t1 in zip(g.row, g.t0, g.t1):
                rows.append(r)
                waves.append(np.ascontiguousarray(x[int(round(t0 * target_sr)):int(round(t1 * target_sr))]))
            if len(rows) >= chunk:
                yield np.array(rows), waves
                rows, waves = [], []
    if rows:
        yield np.array(rows), waves


# ------------------------------------------------------------------ loading
def info(dataset: str, window: str, model: str) -> dict:
    return json.loads((model_dir(dataset, window, model) / "meta.json").read_text())


def load(dataset: str, window: str, model: str, layer: int | str = "default", annotations: list[str] = (),
         where=None, dtype=np.float32) -> tuple[np.ndarray, pd.DataFrame]:
    """Embeddings + window table (row-aligned). layer: int, "default" or "last". annotations: names looked up in
    the model's annotations/ first, then the window's. where: callable(df) -> bool mask applied to both."""
    md = model_dir(dataset, window, model)
    meta = info(dataset, window, model)
    k = {"default": meta["default_layer"], "last": meta["last_layer"]}.get(layer, layer)
    X = np.load(md / f"layer_{int(k):02d}.npy", mmap_mode="r")
    df = pd.read_parquet(window_dir(dataset, window) / "windows.parquet")
    for name in annotations:
        p = md / "annotations" / f"{name}.parquet"
        if not p.exists():
            p = window_dir(dataset, window) / "annotations" / f"{name}.parquet"
        a = pd.read_parquet(p)
        df = df.merge(a, on="row", how="left", validate="one_to_one")
    if where is not None:
        mask = np.asarray(where(df), dtype=bool)
        return np.asarray(X[mask], dtype=dtype), df[mask].reset_index(drop=True)
    return np.asarray(X, dtype=dtype), df


def layers(dataset: str, window: str, model: str) -> list[int]:
    """Stored layer indices (0 = pre-transformer input when the encoder exposes it, 1..L = blocks)."""
    return info(dataset, window, model)["layers"]


def load_layers(dataset: str, window: str, model: str, which="all", where=None,
                dtype=np.float32) -> tuple[np.ndarray, list[int], pd.DataFrame]:
    """All (or selected) layers stacked: X [n_layers, n_windows, dim], the layer indices, and the window table.
    Layers are memory-mapped and only the selected rows are read, so a layer sweep stays cheap."""
    md = model_dir(dataset, window, model)
    ks = layers(dataset, window, model) if which == "all" else [int(k) for k in which]
    df = pd.read_parquet(window_dir(dataset, window) / "windows.parquet")
    mask = np.ones(len(df), bool) if where is None else np.asarray(where(df), dtype=bool)
    X = np.stack([np.asarray(np.load(md / f"layer_{k:02d}.npy", mmap_mode="r")[mask], dtype=dtype) for k in ks])
    return X, ks, df[mask].reset_index(drop=True)


REQUIRED_META = ("model", "dataset", "window", "n_windows", "layers", "last_layer", "default_layer", "dims", "dtype",
                 "normalised", "sample_rate", "resampler", "channel_rule", "provenance", "pooling", "created")


def validate(dataset: str, window: str, model: str, check_values: bool = True) -> list[str]:
    """Format check, identical for every encoder (PyTorch or TensorFlow). Returns a list of problems ([] = ok):
    meta.json has REQUIRED_META, one float16 [n_windows, dim] file per listed layer and nothing else, rows match
    windows.parquet, values finite, default/last layer stored."""
    md = model_dir(dataset, window, model)
    problems = []
    try:
        m = info(dataset, window, model)
    except FileNotFoundError:
        return ["meta.json missing"]
    problems += [f"meta.json lacks {k}" for k in REQUIRED_META if k not in m]
    n = len(pd.read_parquet(window_dir(dataset, window) / "windows.parquet", columns=["row"]))
    if m.get("n_windows") != n:
        problems.append(f"n_windows {m.get('n_windows')} != windows.parquet rows {n}")
    files = sorted(int(p.stem.split("_")[1]) for p in md.glob("layer_*.npy"))
    if files != sorted(m.get("layers", [])):
        problems.append(f"layer files {files} != meta layers {m.get('layers')}")
    for k in (m.get("default_layer"), m.get("last_layer")):
        if k not in files:
            problems.append(f"layer {k} (default/last) not stored")
    for k in files:
        x = np.load(md / f"layer_{k:02d}.npy", mmap_mode="r")
        if x.dtype != np.float16 or x.ndim != 2 or x.shape[0] != n or x.shape[1] != m["dims"].get(str(k)):
            problems.append(f"layer {k}: {x.dtype} {x.shape}, expected float16 ({n}, {m['dims'].get(str(k))})")
        elif check_values and not np.isfinite(np.asarray(x[:: max(1, n // 1000)], dtype=np.float32)).all():
            problems.append(f"layer {k}: non-finite values")
    return problems


def add_annotation(dataset: str, window: str, name: str, values: pd.DataFrame, model: str | None = None,
                   overwrite: bool = False) -> Path:
    """Store a per-window annotation: `values` has a `row` column (windows.parquet rows) plus value columns.
    model=None -> shared by all models (property of the audio window); else model-specific."""
    if "row" not in values:
        raise ValueError("annotation needs a `row` column")
    n = len(pd.read_parquet(window_dir(dataset, window) / "windows.parquet", columns=["row"]))
    if values.row.duplicated().any() or values.row.min() < 0 or values.row.max() >= n:
        raise ValueError(f"rows must be unique and in [0, {n})")
    base = window_dir(dataset, window) if model is None else model_dir(dataset, window, model)
    p = base / "annotations" / f"{name}.parquet"
    if p.exists() and not overwrite:
        raise FileExistsError(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    values.sort_values("row").to_parquet(p, index=False)
    return p


def catalog(write: bool = True) -> pd.DataFrame:
    """One row per (dataset, window, model) with n_windows, layers, dim, default layer, annotations, size."""
    rows = []
    for meta_p in sorted(STORE.glob("*/*/*/meta.json")):
        md = meta_p.parent
        m = json.loads(meta_p.read_text())
        ann = sorted(p.stem for p in (md.parent / "annotations").glob("*.parquet")) + \
            sorted(f"{md.name}:{p.stem}" for p in (md / "annotations").glob("*.parquet"))
        rows.append(dict(dataset=md.parent.parent.name, window=md.parent.name, model=md.name,
                         n_windows=m["n_windows"], layers=m["layers"], default_layer=m["default_layer"],
                         dim=m["dims"][str(m["default_layer"])], annotations=ann,
                         gb=round(sum(p.stat().st_size for p in md.glob("layer_*.npy")) / 1e9, 3),
                         created=m["created"]))
    df = pd.DataFrame(rows)
    if write and len(df):  # atomic: several jobs may rebuild it at once
        tmp = STORE / f".catalog.{os.getpid()}.parquet"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, STORE / "catalog.parquet")
    return df
