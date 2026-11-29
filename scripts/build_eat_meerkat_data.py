"""Build the EAT training data (FLAC in stored zip shards + train.tsv) from the MeerKAT release zip.

    conda activate hk-eat
    python -I scripts/build_eat_meerkat_data.py --out ~/embeddings/eat_data/meerkat_smoke --limit 2000 --shards 4
    python -I scripts/build_eat_meerkat_data.py --out ~/embeddings/eat_data/meerkat --shards 32 --workers 24

Excludes every source clip of the evaluation manifest (fit, heldout, unlabelled demo). Uses no labels.
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from hackatum import manifest
from hackatum.datasets.meerkat import INDEX_DIR, ZIP, zip_prefix
from hackatum.finetune.eat_data import build


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--zip", type=Path, default=ZIP)
    p.add_argument("--shards", type=int, default=32)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="random subset of N clips (smoke tests)")
    a = p.parse_args(argv)
    os.umask(0o002)
    all_sources = pd.read_parquet(INDEX_DIR / "meerkat_clips.parquet")["src"].tolist()
    m = manifest.load("meerkat")
    excluded = set(m["source_clip"][m["source_clip"].str.len() > 0])
    print(f"{len(all_sources)} clips in the release, {len(excluded)} excluded (evaluation manifest sources)", flush=True)
    info = build(a.zip, a.out, excluded, all_sources, a.shards, a.workers, a.limit, zip_prefix(a.zip))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
