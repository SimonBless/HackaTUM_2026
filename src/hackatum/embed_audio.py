"""Embed every clip of a dataset manifest with one audio encoder and write the pooled per-layer cache.

Used by `scripts/embed_audio.py`. Works with any encoder from `hackatum.encoders.audio` (duck-typed protocol).
Vectors are stored raw (not L2-normalised); normalisation belongs to the alignment code.

Variants (how clips get to the encoder's sample rate):
  resample      resample from the clip's rate to the encoder rate
  timeexp<k>    time expansion by k: treat the clip as recorded at rate/k (k x slower, pitch / k), then resample
"""

import os
import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from hackatum import cache, manifest


def parse_variant(variant: str) -> float:
    if variant == "resample":
        return 1.0
    m = re.fullmatch(r"timeexp(\d+(?:\.\d+)?)", variant)
    if not m:
        raise ValueError(f"unknown variant {variant!r} (use 'resample' or 'timeexp<k>')")
    return float(m.group(1))


def read_audio(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x.mean(1), sr


def resampler_name() -> str:
    """soxr (HQ) is the reference resampler; scipy polyphase only as a fallback. Recorded in info.json, because
    encoders run in different envs and should all see identically resampled audio."""
    try:
        import soxr  # noqa: F401

        return "soxr-HQ"
    except ImportError:
        try:
            import scipy.signal  # noqa: F401

            return "scipy-resample_poly"
        except ImportError:
            raise ImportError("resampling needs `pip install soxr` (preferred) or scipy in this env") from None


def resample(w: np.ndarray, sr_in: float, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return w.astype(np.float32)
    if resampler_name() == "soxr-HQ":
        import soxr

        return soxr.resample(w, sr_in, sr_out, quality="HQ").astype(np.float32)
    from fractions import Fraction

    from scipy.signal import resample_poly

    f = Fraction(sr_out / sr_in).limit_denominator(1000)
    return resample_poly(w, f.numerator, f.denominator).astype(np.float32)


def load_clip(path: str, target_sr: int, expansion: float = 1.0) -> np.ndarray:
    w, sr = read_audio(path)
    return resample(w, sr / expansion, target_sr)


def embed_dataset(
    df: pd.DataFrame,
    encoder,
    expansion: float = 1.0,
    batch_size: int = 16,
    log_every: int = 0,
) -> dict[int, np.ndarray]:
    """Embed all rows of a manifest DataFrame; returns {layer: float16 [len(df), d]} in df row order.

    Clips are processed sorted by duration so batches hold similar (often equal) lengths."""
    order = np.argsort(df["duration_s"].to_numpy(), kind="stable")
    paths = df["audio_path"].to_numpy()
    out: dict[int, np.ndarray] = {}
    t0 = time.time()
    for b, j in enumerate(range(0, len(order), batch_size)):
        rows = order[j : j + batch_size]
        waves = [load_clip(paths[r], encoder.sample_rate, expansion) for r in rows]
        layers = encoder.embed(waves)
        for k, x in layers.items():
            x = np.asarray(x)
            if x.shape[0] != len(rows):
                raise ValueError(f"{encoder.name} layer {k}: {x.shape[0]} rows for {len(rows)} clips")
            if not np.isfinite(x).all():
                raise ValueError(f"{encoder.name} layer {k}: non-finite values")
            if k not in out:
                out[k] = np.zeros((len(df), x.shape[1]), np.float16)
            out[k][rows] = x.astype(np.float16)
        if log_every and (b + 1) % log_every == 0:
            print(f"  {j + len(rows)}/{len(df)} clips, {time.time() - t0:.1f} s", flush=True)
    return out


def run(
    dataset: str,
    encoder_name: str,
    variant: str = "resample",
    limit: int | None = None,
    batch_size: int = 16,
    device: str = "cuda",
    encoder=None,
) -> dict:
    """Load the manifest, embed, write the cache. Returns a small summary dict."""
    from hackatum.encoders import audio as audio_encoders

    os.umask(0o002)  # group-writable for `<group>`
    expansion = parse_variant(variant)
    df = manifest.load(dataset)
    if limit:
        df = df.head(limit)
    enc = encoder if encoder is not None else audio_encoders.load(encoder_name, device=device)
    torch = _maybe_torch(device)
    if torch is not None:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    layers = embed_dataset(df, enc, expansion, batch_size, log_every=20)
    seconds = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if torch is not None else None
    missing = set(range(1, enc.num_layers + 1)) - set(layers)
    if missing:
        raise ValueError(f"{enc.name}: expected every layer 1..{enc.num_layers}, missing {sorted(missing)}")
    info = {
        **enc.info,
        "encoder": enc.name,
        "dataset": dataset,
        "variant": variant,
        "time_expansion": expansion,
        "resampler": resampler_name(),
        "sample_rate": enc.sample_rate,
        "num_layers": enc.num_layers,
        # an encoder may add keys beyond its blocks (CLAP: num_layers + 1 = projected embedding) and name the last
        "last_layer": int(enc.info.get("last_layer", enc.num_layers)),
        "dims": {str(k): int(v.shape[1]) for k, v in sorted(layers.items())},
        "n_clips": len(df),
        "normalised": False,
        "embed_seconds": round(seconds, 2),
        "peak_gpu_gb": None if peak_gb is None else round(peak_gb, 3),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    d = cache.save_audio(dataset, enc.name, variant, layers, df["clip_id"].tolist(), info)
    return {"dir": str(d), "n_clips": len(df), "layers": sorted(layers), "dims": info["dims"],
            "seconds": seconds, "peak_gpu_gb": info["peak_gpu_gb"]}


def _maybe_torch(device: str):
    if not str(device).startswith("cuda"):
        return None
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.cuda.is_available() else None
