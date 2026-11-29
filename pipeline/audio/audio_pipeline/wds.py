"""Unified WebDataset shards: one tar per ~512 MB, each sample = `<key>.flac` + `<key>.json`.

Layout under WEBDATASETS/<dataset>/:
  <dataset>-000000.tar ...   samples (FLAC at the source's native sample rate, channel count and bit depth)
  index.parquet             one row per sample: flat copy of the common JSON fields + shard name
  info.json                 counts, label kinds, build provenance, dataset-specific notes

Every sample JSON has the same top-level fields, so datasets are interchangeable downstream:

  key, dataset, source        sample id (unique in the dataset), dataset name, original file / zip member / parquet row
  split                       the dataset's OWN published split (train/valid/test/...) or null; experiment splits of
                              this repo are in `experiment_clips`
  species                     species (common or scientific name as published) or null
  behavior_label              the label describing behaviour / emission context, renamed from whatever the dataset
                              called it (null if the dataset has none for this sample)
  behavior_label_kind         what that label is: "context" (situation the call was given in), "activity" (what
                              the animal was doing), "behavioural_state" (group state), "call_type" (a vocal
                              category; does NOT by itself establish observed behaviour) or null
  behavior_label_raw          the label exactly as published (code or string)
  caller_id                   individual id or null
  audio                       sample_rate, channels, frames, duration_s, flac_subtype, source_format, source_subtype,
                              lossless (false only when the source was float / 32-bit / lossy and had to be quantised)
  events                      list of time-stamped annotations inside the sample ({t0, t1, label, ...}); [] if none
  experiment_clips            clips of this repo's manifests cut from this sample ({clip_id, split, t0, t1})
  original                    all other published metadata of the sample, verbatim

Audio is never resampled, mixed down or trimmed unless the source defines segments (stated in info.json notes).
"""

import io
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import tarfile
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from hackatum.paths import DATASETS, REPO_ROOT

WEBDATASETS = Path(os.environ.get("HK_WEBDATASETS", DATASETS / "wbs"))
SHARD_BYTES = 512 * 2**20
SHARD_SAMPLES = 10_000
KINDS = ("context", "activity", "behavioural_state", "call_type", None)
EXACT = {"PCM_S8": "PCM_S8", "PCM_U8": "PCM_S8", "PCM_16": "PCM_16", "PCM_24": "PCM_24", "ULAW": "PCM_16",
         "ALAW": "PCM_16"}


def safe_key(s: str) -> str:
    """WebDataset keys must not contain '.', '/' or spaces (the extension starts at the first dot)."""
    out = "".join(c if c.isalnum() or c in "-_" else "_" for c in s)
    return out.strip("_") or "x"


def encode(raw: bytes, t0: float | None = None, t1: float | None = None) -> tuple[bytes, dict]:
    """Source audio bytes (any libsndfile format) -> FLAC bytes + audio info. Optional [t0, t1) cut in seconds."""
    info = sf.info(io.BytesIO(raw))
    cut = t0 is not None or t1 is not None
    meta = dict(sample_rate=info.samplerate, channels=info.channels, source_format=info.format,
                source_subtype=info.subtype)
    if info.format == "FLAC" and not cut:
        return raw, dict(meta, frames=info.frames, duration_s=info.frames / info.samplerate,
                         flac_subtype=info.subtype, lossless=True)
    exact = info.subtype in EXACT
    x, sr = sf.read(io.BytesIO(raw), dtype="int32" if exact else "float64", always_2d=True)
    if cut:
        a = 0 if t0 is None else max(0, int(round(t0 * sr)))
        b = len(x) if t1 is None else min(len(x), int(round(t1 * sr)))
        x = x[a:b]
    subtype = EXACT.get(info.subtype, "PCM_24")
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="FLAC", subtype=subtype)
    data = buf.getvalue()
    if exact:  # verify the round trip is bit-exact
        y, _ = sf.read(io.BytesIO(data), dtype="int32", always_2d=True)
        if y.shape != x.shape or not np.array_equal(y, x):
            raise ValueError("FLAC round trip is not exact")
    return data, dict(meta, frames=len(x), duration_s=len(x) / sr, flac_subtype=subtype, lossless=exact)


_ZIPS: dict = {}


def load_raw(item: dict) -> bytes:
    """Item audio source: {"raw": bytes} | {"file": path} | {"zip": (zip path, member)} (zip opened once per
    worker process, so decompression runs in parallel)."""
    if "raw" in item:
        return item["raw"]
    if "file" in item:
        return Path(item["file"]).read_bytes()
    zpath, member = item["zip"]
    if zpath not in _ZIPS:
        _ZIPS[zpath] = zipfile.ZipFile(zpath)
    return _ZIPS[zpath].read(member)


def _work(item: dict) -> tuple[str, bytes, dict] | tuple[str, None, str]:
    try:
        data, audio = encode(load_raw(item), item.get("t0"), item.get("t1"))
    except Exception as e:  # reported and skipped, never silently
        return item["meta"]["key"], None, f"{type(e).__name__}: {e}"
    meta = item["meta"]
    meta["audio"] = audio
    return meta["key"], data, meta


def sample_meta(key: str, dataset: str, source: str, *, split=None, species=None, behavior_label=None,
                behavior_label_kind=None, behavior_label_raw=None, caller_id=None, events=None, original=None,
                experiment_clips=None) -> dict:
    assert behavior_label_kind in KINDS, behavior_label_kind
    if behavior_label is None:
        behavior_label_kind = behavior_label_kind if events else None

    def clean(v):
        if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
            return None
        return v

    return dict(key=key, dataset=dataset, source=source, split=clean(split), species=clean(species),
                behavior_label=clean(behavior_label), behavior_label_kind=behavior_label_kind,
                behavior_label_raw=clean(behavior_label_raw), caller_id=clean(caller_id), audio=None,
                events=events or [], experiment_clips=experiment_clips or [], original=_jsonable(original or {}))


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.floating,)):
            v = None if np.isnan(v) else float(v)
        elif isinstance(v, float) and math.isnan(v):
            v = None
        elif isinstance(v, (pd.Timestamp,)):
            v = v.isoformat()
        elif isinstance(v, (np.bool_,)):
            v = bool(v)
        elif isinstance(v, np.ndarray):
            v = v.tolist()
        out[str(k)] = v
    return out


class ShardWriter:
    def __init__(self, folder: Path, dataset: str):
        self.folder, self.dataset = folder, dataset
        self.n_shard, self.tar, self.bytes, self.count = -1, None, 0, 0
        self.shard_name = None

    def _next(self):
        if self.tar:
            self.tar.close()
        self.n_shard += 1
        self.shard_name = f"{self.dataset}-{self.n_shard:06d}.tar"
        self.tar = tarfile.open(self.folder / self.shard_name, "w")
        self.bytes, self.count = 0, 0

    def write(self, key: str, flac: bytes, meta: dict) -> str:
        js = json.dumps(meta, ensure_ascii=False, sort_keys=False).encode()
        if self.tar is None or self.bytes + len(flac) > SHARD_BYTES or self.count >= SHARD_SAMPLES:
            self._next()
        for name, data in ((f"{key}.flac", flac), (f"{key}.json", js)):
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o664
            self.tar.addfile(ti, io.BytesIO(data))
        self.bytes += len(flac) + len(js)
        self.count += 1
        return self.shard_name

    def close(self):
        if self.tar:
            self.tar.close()


def build(dataset: str, items, notes: dict, workers: int = 8, out_root: Path = WEBDATASETS,
          overwrite: bool = False) -> dict:
    """Write all items ({raw | file | zip, t0?, t1?, meta}) of one dataset. Builds in <dataset>.partial, renames at the end."""
    final = out_root / dataset
    if final.exists() and not overwrite:
        raise FileExistsError(f"{final} exists (pass overwrite)")
    tmp = out_root / f"{dataset}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    os.chmod(tmp, 0o2775)
    writer, rows, errors, keys = ShardWriter(tmp, dataset), [], [], set()
    t_start = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for i, (key, flac, meta) in enumerate(pool.imap(_work, items, chunksize=4)):
            if flac is None:
                errors.append((key, meta))
                continue
            if key in keys:
                raise ValueError(f"duplicate key {key}")
            keys.add(key)
            shard = writer.write(key, flac, meta)
            a = meta["audio"]
            rows.append(dict(key=key, shard=shard, split=meta["split"], species=meta["species"],
                             behavior_label=meta["behavior_label"], behavior_label_kind=meta["behavior_label_kind"],
                             caller_id=meta["caller_id"], sample_rate=a["sample_rate"], channels=a["channels"],
                             duration_s=a["duration_s"], lossless=a["lossless"], n_events=len(meta["events"]),
                             experiment_clip_ids=[c["clip_id"] for c in meta["experiment_clips"]],
                             source=meta["source"], flac_bytes=len(flac)))
            if (i + 1) % 2000 == 0:
                print(f"{dataset}: {i + 1} samples, {time.time() - t_start:.0f} s", flush=True)
    writer.close()
    index = pd.DataFrame(rows)
    index.to_parquet(tmp / "index.parquet", index=False)
    try:
        commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = ""
    info = dict(
        dataset=dataset, n_samples=len(index), n_shards=writer.n_shard + 1,
        total_flac_gb=round(index.flac_bytes.sum() / 1e9, 3) if len(index) else 0,
        total_hours=round(index.duration_s.sum() / 3600, 2) if len(index) else 0,
        sample_rates=dict(Counter(index.sample_rate.astype(int))) if len(index) else {},
        channels=dict(Counter(index.channels.astype(int))) if len(index) else {},
        n_lossy_quantised=int((~index.lossless).sum()) if len(index) else 0,
        splits=dict(Counter(index.split.fillna("<none>"))) if len(index) else {},
        behavior_label_kind=dict(Counter(index.behavior_label_kind.fillna("<none>"))) if len(index) else {},
        behavior_labels=dict(Counter(index.behavior_label.dropna())) if len(index) else {},
        n_errors=len(errors), errors=errors[:50], notes=notes,
        built=time.strftime("%Y-%m-%d %H:%M"), git_commit=commit, builder="scripts/build_webdataset.py",
    )
    info = json.loads(json.dumps(info, default=str))
    (tmp / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
    for p in tmp.iterdir():
        os.chmod(p, 0o664)
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return info
