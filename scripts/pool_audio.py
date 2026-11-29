"""Build the audio cache of a pooled dataset (e.g. animal_mix) by copying rows from its origin datasets' caches.

    python -I scripts/pool_audio.py --dataset animal_mix --encoder beats,birdmae_large
    python -I scripts/pool_audio.py --dataset animal_mix --encoder all     # every encoder all origins have

CPU only. An encoder that is missing for one of the origin datasets is reported and skipped.
"""

import argparse
import json
import os

from hackatum import cache, manifest, pool


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="animal_mix")
    p.add_argument("--encoder", required=True, help="comma list, or 'all'")
    p.add_argument("--variant", default="resample")
    a = p.parse_args(argv)
    os.umask(0o002)
    df = manifest.load(a.dataset)
    if a.encoder == "all":
        first = cache.EMBEDDINGS / "audio" / df["origin_dataset"].iloc[0]
        encoders = sorted(d.name for d in first.iterdir() if d.is_dir())
    else:
        encoders = [e.strip() for e in a.encoder.split(",") if e.strip()]
    for enc in encoders:
        miss = pool.missing_origins(df, enc, a.variant)
        if miss:
            print(f"SKIP {enc}: no cache for {miss}")
            continue
        print(json.dumps(pool.pool_audio(df, a.dataset, enc, a.variant)))


if __name__ == "__main__":
    main()
