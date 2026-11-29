"""Smoke test / parity check for the animal2vec loader (env hk-a2v, GPU).

    conda run -n hk-a2v python -I scripts/verify_animal2vec.py [--dataset meerkat] [--n 100] [--device cuda]

Checks: 25 layers of shape [B, 1024]; hooked block-24 residual == a2v2's own forward output `x` (time-mean);
hooked block-8 output fed through a2v2's main stack reproduces `x`; determinism; batch independence; timing and
peak GPU memory per 100 clips. Uses clips from MANIFESTS/<dataset>.parquet if it exists, else synthetic audio.
"""

import argparse
import time

import numpy as np


def load_clips(dataset: str, n: int, seed: int = 0) -> tuple[list[np.ndarray], str]:
    from hackatum.paths import MANIFESTS

    path = MANIFESTS / f"{dataset}.parquet"
    if not path.exists():
        rng = np.random.default_rng(seed)
        t = np.arange(8000) / 8000
        clips = []
        for i in range(n):
            dur = [1.0, 2.5, 1.0, 4.0][i % 4]
            tt = np.arange(int(dur * 8000)) / 8000
            f0 = 300 + 50 * (i % 20)
            w = 0.3 * np.sin(2 * np.pi * (f0 + 400 * tt) * tt) * (np.sin(np.pi * tt / dur) ** 2)
            clips.append((w + 0.02 * rng.normal(size=tt.size)).astype(np.float32))
        del t
        return clips, f"synthetic ({n} chirps+noise, 1-4 s)"
    import pandas as pd
    import soundfile as sf
    import torch
    from a2v2.data import resample_waveform

    df = pd.read_parquet(path, columns=["clip_id", "audio_path", "sample_rate"])
    df = df.sample(n=min(n, len(df)), random_state=seed)
    clips = []
    for p in df["audio_path"]:
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        x = torch.from_numpy(x.mean(1))
        if sr != 8000:
            x = resample_waveform(x, sr, 8000)
        clips.append(x.numpy().astype(np.float32))
    return clips, f"{dataset} manifest ({len(clips)} clips, resampled to 8 kHz)"


def main(argv=None) -> int:
    import torch
    from a2v2.data import normalize_waveform

    from hackatum.encoders.audio import animal2vec

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="meerkat")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    t0 = time.time()
    enc = animal2vec.load(a.device)
    print(f"load: {time.time() - t0:.1f}s  info: {enc.info}")
    clips, desc = load_clips(a.dataset, a.n)
    lens = [c.size / 8000 for c in clips]
    print(f"clips: {desc}; duration min/median/max = {min(lens):.2f}/{np.median(lens):.2f}/{max(lens):.2f} s")

    # 1) timing + memory on all clips
    torch.cuda.reset_peak_memory_stats() if a.device.startswith("cuda") else None
    torch.cuda.synchronize() if a.device.startswith("cuda") else None
    t0 = time.time()
    out = enc.embed(clips)
    torch.cuda.synchronize() if a.device.startswith("cuda") else None
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if a.device.startswith("cuda") else float("nan")
    assert sorted(out) == list(range(25)), sorted(out)
    assert all(v.shape == (len(clips), 1024) and np.isfinite(v).all() for v in out.values())
    print(f"embed {len(clips)} clips: {dt:.2f}s ({dt / len(clips) * 100:.2f}s per 100 clips), peak GPU {peak:.2f} GiB")
    print("per-layer mean norm:", {k: round(float(np.linalg.norm(v, axis=1).mean()), 2) for k, v in out.items()})

    # 2) determinism
    out2 = enc.embed(clips[:8])
    det = max(float(np.abs(out2[k] - out[k][:8]).max()) for k in out)
    print(f"determinism / batch-independence (first 8 re-embedded in another batch): max |diff| = {det:.3g}")

    # 3) single-clip vs batch
    single = enc.embed([clips[3]])
    sb = max(float(np.abs(single[k][0] - out[k][3]).max()) for k in out)
    print(f"single vs batched: max |diff| = {sb:.3g}")

    # 4) parity with a2v2's own forward on a few clips, with unpooled hooks
    model = enc.model
    raw = {}
    h8 = model.prenet.blocks[-1].register_forward_hook(lambda m, i, o: raw.__setitem__(8, o[0]))
    h24 = model.transformer.blocks[-1].register_forward_hook(lambda m, i, o: raw.__setitem__(24, o[0]))
    worst = 0.0
    try:
        for i in range(4):
            x = normalize_waveform(torch.from_numpy(clips[i])[None].to(enc.device))
            mine = enc.embed([clips[i]])
            # same numerics as embed(): fp32 without TF32 convs
            flags = torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False)
            with flags, torch.inference_mode():
                ref = model(x)  # a2v2's own forward -> EncoderOutput; hooks capture the same pass
                # same hook vs a2v2 output
                d_x = float((raw[24] - ref.x).abs().max())
                # main stack rerun from the hooked prenet output
                rerun, _ = model.transformer(raw[8], None, ref.alibi)
                d_stack = float((rerun - ref.x).abs().max())
                d_pool = float(np.abs(mine[24][0] - ref.x[0].float().mean(0).cpu().numpy()).max())
                # layer_results are NOT the residual stream (sanity: they differ)
                d_ffn = float((ref.layer_outputs[-1] - ref.x).abs().mean())
            worst = max(worst, d_x, d_stack, d_pool)
            print(f"clip {i}: T={ref.x.shape[1]} |hook24-x|={d_x:.3g} |rerun-x|={d_stack:.3g} "
                  f"|pooled24-mean(x)|={d_pool:.3g} (mean |ffn_target-x|={d_ffn:.3g}, expected >0)")
    finally:
        h8.remove()
        h24.remove()
    ok = worst < 1e-4 and det < 1e-4 and sb < 1e-3
    print("PARITY OK" if ok else "PARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
