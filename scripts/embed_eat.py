"""Embed a dataset manifest with an EAT checkpoint (env hk-eat) into ~/embeddings/<name>/<dataset>/.

    conda activate hk-eat
    python -I scripts/embed_eat.py --encoder eat_all --dataset meerkat
    python -I scripts/embed_eat.py --encoder eat_all_ft_meerkat --dataset meerkat
    python -I scripts/embed_eat.py --encoder eat_all --dataset meerkat --limit 50 --out-root /tmp/x   # smoke

Files are the same as in the shared cache (hackatum.cache): layer_<k>.npy (float16 [n_clips, 768], raw pooled
vectors, layer 0..12), ids.txt (clip_id per line, manifest order), info.json. Only the root differs:
  eat_all             -> ~/embeddings/eat-all/<dataset>/
  eat_all_ft_meerkat  -> ~/embeddings/eat-all-ft-meerkat/<dataset>/
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from hackatum import manifest
from hackatum.embed_audio import embed_dataset, parse_variant, resampler_name
from hackatum.paths import WORK

OUT_DIRS = {"eat_all": WORK / "eat-all", "eat_all_ft_meerkat": WORK / "eat-all-ft-meerkat"}


def main(argv=None):
    from hackatum.encoders.audio.eat import make

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", required=True, choices=sorted(OUT_DIRS))
    p.add_argument("--dataset", default="meerkat")
    p.add_argument("--checkpoint", default=None, help="override the encoder's default checkpoint")
    p.add_argument("--variant", default="resample")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out-root", type=Path, default=None)
    a = p.parse_args(argv)
    os.umask(0o002)
    import torch

    df = manifest.load(a.dataset)
    if a.limit:
        df = df.head(a.limit)
    enc = make(a.encoder, checkpoint=a.checkpoint)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    layers = embed_dataset(df, enc, parse_variant(a.variant), a.batch_size, log_every=20)
    seconds = time.time() - t0
    missing = set(range(1, enc.num_layers + 1)) - set(layers)
    if missing:
        raise ValueError(f"missing layers {sorted(missing)}")
    out = (a.out_root or OUT_DIRS[a.encoder]) / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    for k, x in layers.items():
        np.save(out / f"layer_{k}.npy", x.astype(np.float16))
    (out / "ids.txt").write_text("\n".join(df["clip_id"]) + "\n")
    info = {**enc.info, "dataset": a.dataset, "variant": a.variant, "time_expansion": parse_variant(a.variant),
            "resampler": resampler_name(), "layers": sorted(layers), "last_layer": enc.num_layers,
            "dims": {str(k): int(v.shape[1]) for k, v in sorted(layers.items())}, "n_clips": len(df),
            "normalised": False, "embed_seconds": round(seconds, 2),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({"dir": str(out), "n_clips": len(df), "layers": sorted(layers), "seconds": round(seconds, 1),
                      "peak_gpu_gb": info["peak_gpu_gb"]}, indent=2))


if __name__ == "__main__":
    main()
