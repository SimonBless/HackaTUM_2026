"""Parity check and timing for the WhAM audio encoder (env hk-wham, GPU).

    PYTHONPATH=src ~/miniconda3/envs/hk-wham/bin/python pipeline/preprocessing/scripts/verify_wham.py \
        [--device cuda] [--n 8] [--out report.json] [--skip-timing]

Checks, on real clips (sperm-whale codas from datasets/dswp and dog barks from datasets/dogspeak):
  1. recipe      the wrapper's key k+1 equals the time-mean of the authors' `VampNetWrapper.vampnet_embed(sig, layer=k)`
                 for every k (key 11 = the authors' layer 10). The authors' function is compiled from its source in
                 the pinned checkout ($HK_MODELS/wham/code/wham/embedding/models.py) and gets the same 44.1 kHz audio.
  2. 16 kHz      the authors' full route (16 kHz audio, resampled inside `interface.preprocess` with julius) against
                 the wrapper fed by the pipeline's resampler (soxr 16 -> 44.1 kHz). Not expected to be exact.
  3. batching    one embed() call over clips of mixed and repeated lengths equals one call per clip.
  4. long clips  a clip longer than 10 s equals the length-weighted mean of its chunks embedded alone; for
                 information, its cosine to the authors' recipe on the whole clip without chunking.
  5. edge cases  empty, one sample, 0.1 s, digital silence: finite vectors.
  6. timing      clips per second and peak GPU memory for 1 s and 10 s clips at several batch sizes, a 120 s clip,
                 and real DSWP codas as they are (all lengths differ, so they run one by one).
"""

import argparse
import ast
import json
import time
import types
from pathlib import Path

import numpy as np
import torch

from hackatum.embed_audio import read_audio, resample
from hackatum.encoders.audio import wham
from hackatum.paths import DATASETS


def authors_vampnet_embed():
    """`VampNetWrapper.vampnet_embed` compiled from the authors' file (the module itself is not importable: it loads
    a Hugging Face processor and wandb at import)."""
    from audiotools import AudioSignal

    path = wham.CODE_CHECKOUT / "wham" / "embedding" / "models.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VampNetWrapper")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "vampnet_embed")
    scope = {"torch": torch, "AudioSignal": AudioSignal}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    return scope["vampnet_embed"], AudioSignal


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def load_clips(n: int) -> list[tuple[str, np.ndarray, float]]:
    """(name, mono waveform, native rate) of n DSWP codas and n DogSpeak barks."""
    files = sorted((DATASETS / "dswp").glob("*.wav"), key=lambda p: int(p.stem))[:: max(1, 1500 // n)][:n]
    files += sorted((DATASETS / "dogspeak" / "dogspeak_released" / "dog_1").glob("*.wav"))[:n]
    return [(f"{p.parent.name}/{p.name}", *read_audio(str(p))) for p in files]


def timed(enc, waves: list[np.ndarray], batch: int | None, defaults: tuple[int, int]) -> dict:
    """Clips per second and peak GPU memory with at most `batch` clips per transformer pass and no token limit, or
    with the encoder's default limits (batch None)."""
    enc.max_batch, enc.max_tokens = (batch, 10**9) if batch else defaults
    cuda = enc.device.startswith("cuda")
    enc.embed(waves[: min(len(waves), enc.max_batch)])  # warm-up (allocator, cuDNN)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    enc.embed(waves)
    if cuda:
        torch.cuda.synchronize()
    dt = time.time() - t
    seconds = sum(len(w) for w in waves) / enc.sample_rate
    return {"clips": len(waves), "batch": batch or "default", "clips_per_s": round(len(waves) / dt, 2),
            "audio_s_per_s": round(seconds / dt, 1),
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=8, help="clips per dataset")
    ap.add_argument("--out")
    ap.add_argument("--skip-timing", action="store_true")
    a = ap.parse_args()

    enc = wham.load(a.device)
    defaults = (enc.max_batch, enc.max_tokens)
    sr, last = enc.sample_rate, enc.num_layers
    report = {"device": torch.cuda.get_device_name() if a.device.startswith("cuda") else a.device,
              "torch": torch.__version__, "info": enc.info}
    embed_fn, AudioSignal = authors_vampnet_embed()  # noqa: N806
    authors = types.SimpleNamespace(interface=enc.interface)
    clips = load_clips(a.n)
    at_model_rate = [resample(w, r, sr) for _, w, r in clips]
    report["clips"] = [{"name": n, "native_rate": int(r), "seconds": round(len(w) / r, 3)} for n, w, r in clips]

    # 1. the authors' recipe on the same 44.1 kHz audio, every layer
    enc.max_batch = 1
    mine = enc.embed(at_model_rate)
    assert sorted(mine) == list(range(last + 1)) and all(v.shape == (len(clips), 1280) for v in mine.values())
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in mine.values())
    refs = np.zeros((len(clips), last, 1280), np.float32)  # authors' layer index k, time-mean
    for i, w in enumerate(at_model_rate):
        sig = AudioSignal(torch.from_numpy(w)[None], sample_rate=sr, device=a.device)
        for k in range(last):
            refs[i, k] = embed_fn(authors, sig, layer=k).mean(1)[0].float().cpu().numpy()
    per_layer = np.array([[rel(mine[k + 1][i], refs[i, k]) for k in range(last)] for i in range(len(clips))])
    report["recipe"] = {
        "what": "relative error ||wrapper - authors|| / ||authors|| of the time-mean, same 44.1 kHz input, per clip",
        "authors_layer_10_vs_key_11": {"max": float(per_layer[:, 10].max()), "per_clip": per_layer[:, 10].tolist()},
        "all_layers_max": float(per_layer.max()),
        "wrong_key_10_vs_authors_layer_10_min": min(rel(mine[10][i], refs[i, 10]) for i in range(len(clips))),
    }
    print("recipe:", json.dumps(report["recipe"]), flush=True)

    # 2. the authors' route from 16 kHz audio (julius inside) against the pipeline's soxr resampling
    rows = []
    for i, (name, w, r) in enumerate(clips):
        w16 = resample(w, r, 16000)
        sig = AudioSignal(torch.from_numpy(w16)[None], sample_rate=16000, device=a.device)
        ref = embed_fn(authors, sig, layer=10).mean(1)[0].float().cpu().numpy()
        soxr16 = enc.embed([resample(w16, 16000, sr)])[11][0]
        rows.append({"name": name, "rel_err_same_16k_audio": rel(soxr16, ref), "cos_same_16k_audio": cos(soxr16, ref),
                     "cos_native_rate_audio": cos(mine[11][i], ref)})
    report["from_16k"] = {
        "what": "authors: 16 kHz clip -> vampnet_embed (julius 16 -> 44.1 kHz). same_16k_audio: wrapper on that "
                "16 kHz clip resampled with soxr. native_rate_audio: wrapper on the clip resampled once from its "
                "native rate (band above 8 kHz kept when the recording has it)",
        "rel_err_same_16k_audio_max": max(x["rel_err_same_16k_audio"] for x in rows),
        "cos_same_16k_audio_min": min(x["cos_same_16k_audio"] for x in rows),
        "cos_native_rate_audio_min": min(x["cos_native_rate_audio"] for x in rows),
        "per_clip": rows}
    print("from_16k:", json.dumps({k: v for k, v in report["from_16k"].items() if k != "per_clip"}), flush=True)

    # 3. batching: repeated lengths (real batches) and unique lengths in one call
    n_cut = min(len(w) for w in at_model_rate)
    mixed = at_model_rate + [w[:n_cut] for w in at_model_rate] + [w[: n_cut // 2] for w in at_model_rate]
    enc.max_batch, enc.max_tokens = 16, 10**9
    together = enc.embed(mixed)
    enc.max_batch = 1
    alone = {k: np.concatenate([enc.embed([w])[k] for w in mixed]) for k in (0, 11, last)}
    errs = {k: [rel(together[k][i], alone[k][i]) for i in range(len(mixed))] for k in alone}
    report["batching"] = {"what": "relative error, one embed() call (batches of up to 16 equal-length clips) vs "
                                  "one call per clip", "clips": len(mixed),
                          "max_by_layer": {str(k): max(v) for k, v in errs.items()},
                          "median_layer_11": float(np.median(errs[11]))}
    print("batching:", json.dumps(report["batching"]), flush=True)

    # 4. long clip: chunks (batched with the default limits) against each chunk embedded alone
    enc.max_batch, enc.max_tokens = defaults
    long = np.concatenate(at_model_rate * 8)[: int(27.3 * sr)]
    assert len(long) > 2 * wham.CHUNK
    parts = [long[s : s + wham.CHUNK] for s in range(0, len(long), wham.CHUNK)]
    weights = np.array([len(p) for p in parts], np.float64)
    whole = enc.embed([long])
    alone = [enc.embed([p]) for p in parts]
    manual = {k: (np.concatenate([x[k] for x in alone]) * weights[:, None]).sum(0) / weights.sum()
              for k in (0, 11, last)}
    sig = AudioSignal(torch.from_numpy(long)[None], sample_rate=sr, device=a.device)
    unchunked = embed_fn(authors, sig, layer=10).mean(1)[0].float().cpu().numpy()
    tail = np.concatenate([long[: wham.CHUNK], long[: sr // 2]])  # remainder of 0.5 s: dropped
    report["long_clip"] = {
        "seconds": round(len(long) / sr, 2), "chunks": [round(len(p) / sr, 3) for p in parts],
        "rel_err_vs_weighted_chunk_mean": {str(k): rel(whole[k][0], manual[k]) for k in manual},
        "cos_layer_11_vs_authors_unchunked": cos(whole[11][0], unchunked),
        "rel_err_layer_11_vs_authors_unchunked": rel(whole[11][0], unchunked),
        "short_tail_dropped_rel_err": rel(enc.embed([tail])[11][0], enc.embed([long[: wham.CHUNK]])[11][0])}
    print("long_clip:", json.dumps(report["long_clip"]), flush=True)

    # 5. edge cases
    rng = np.random.default_rng(0)
    edge = {"empty": np.zeros(0, np.float32), "one_sample": np.full(1, 0.3, np.float32),
            "0.1s_noise": (0.1 * rng.normal(size=sr // 10)).astype(np.float32), "1s_silence": np.zeros(sr, np.float32),
            "0.1s_clip": at_model_rate[0][: sr // 10]}
    out = enc.embed(list(edge.values()))
    report["edge_cases"] = {name: {"finite": bool(all(np.isfinite(v[i]).all() for v in out.values())),
                                   "norm_layer_11": float(np.linalg.norm(out[11][i]))}
                            for i, name in enumerate(edge)}
    print("edge_cases:", json.dumps(report["edge_cases"]), flush=True)

    # 6. timing on real audio cut or tiled to the wanted length
    if not a.skip_timing:
        pool = np.concatenate(at_model_rate * 40)

        def cut(seconds: float, n: int) -> list[np.ndarray]:
            size = int(seconds * sr)
            return [pool[s : s + size] for s in rng.integers(0, len(pool) - size, n)]

        dswp = [resample(*read_audio(str(p)), sr) for p in sorted((DATASETS / "dswp").glob("*.wav"))[:200]]
        sets = {"1s": (cut(1.0, 256), (1, 16, 64)), "5s": (cut(5.0, 64), (1, 16)), "10s": (cut(10.0, 48), (1, 16)),
                "120s": (cut(120.0, 4), ()), "dswp_whole_as_is": (dswp, ())}
        timing = {name: [timed(enc, waves, b, defaults) for b in (None, *batches)]
                  for name, (waves, batches) in sets.items()}
        enc.max_batch, enc.max_tokens = defaults
        report["timing"] = dict(timing, default_limits={"max_batch": defaults[0], "max_tokens": defaults[1]})
        for name, rows in timing.items():
            for row in rows:
                print("timing", name, json.dumps(row), flush=True)

    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
