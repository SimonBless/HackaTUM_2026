"""Assemble the audio cache of a derived (pooled) dataset from the caches of its origin datasets.

A pooled manifest (e.g. `animal_mix`) has the columns `origin_dataset` and `origin_clip_id`. Every clip is the
very same WAV as in its origin dataset, so its embedding is copied from the origin cache instead of being
recomputed. Nothing here needs a GPU.
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from hackatum import cache

SAME_KEYS = ("checkpoint", "sample_rate", "num_layers", "last_layer", "resampler", "time_expansion", "pooling")


def missing_origins(df: pd.DataFrame, encoder: str, variant: str = "resample") -> list[str]:
    """Origin datasets of `df` that have no audio cache for this encoder / variant."""
    return [o for o in sorted(df["origin_dataset"].unique())
            if not (cache.audio_dir(o, encoder, variant) / "info.json").exists()]


def pool_audio(df: pd.DataFrame, dataset: str, encoder: str, variant: str = "resample") -> dict:
    """Copy the rows of `df` (a pooled manifest) out of the origin caches and save them as `dataset`'s cache."""
    miss = missing_origins(df, encoder, variant)
    if miss:
        raise FileNotFoundError(f"{encoder}/{variant}: no audio cache for origin datasets {miss}; embed them first")
    layers: dict[int, np.ndarray] = {}
    infos: dict[str, dict] = {}
    for origin, g in df.groupby("origin_dataset", sort=True):
        d = cache.audio_dir(origin, encoder, variant)
        _, ids, info = cache.load_audio(origin, encoder, variant)
        infos[origin] = info
        pos = {c: i for i, c in enumerate(ids)}
        absent = [c for c in g["origin_clip_id"] if c not in pos]
        if absent:
            raise KeyError(f"{origin}/{encoder}: {len(absent)} clips not in the cache, e.g. {absent[:3]}")
        src = np.array([pos[c] for c in g["origin_clip_id"]])
        dst = df.index.get_indexer(g.index)
        for k in info["layers"]:
            x = np.load(d / f"layer_{k}.npy", mmap_mode="r")
            if k not in layers:
                layers[k] = np.zeros((len(df), x.shape[1]), np.float16)
            layers[k][dst] = x[src]
    first = next(iter(infos.values()))
    for origin, info in infos.items():
        diff = [k for k in SAME_KEYS if info.get(k) != first.get(k)]
        if diff or info["layers"] != first["layers"]:
            raise ValueError(f"{encoder}: origin caches disagree ({origin}: {diff or 'layers'})")
    info = {
        **{k: v for k, v in first.items() if k not in ("embed_seconds", "peak_gpu_gb", "created", "n_clips")},
        "dataset": dataset, "n_clips": len(df), "pooled": True,
        "pooled_from": {o: {"n_clips": int((df["origin_dataset"] == o).sum()), "created": i.get("created")}
                        for o, i in infos.items()},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    d = cache.save_audio(dataset, encoder, variant, layers, df["clip_id"].tolist(), info)
    return {"dir": str(d), "n_clips": len(df), "layers": sorted(layers), "origins": sorted(infos)}
