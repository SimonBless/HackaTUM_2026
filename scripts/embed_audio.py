"""Embed a dataset manifest with one audio encoder into the shared cache (hackatum.cache layout).

    conda activate hk-audio
    python -I scripts/embed_audio.py --dataset esc50 --encoder beats --limit 100
    python -I scripts/embed_audio.py --dataset meerkat --encoder birdmae_large --variant resample

Encoders: see hackatum.encoders.audio.available(). Stores raw pooled vectors for every layer (float16).
"""

import argparse
import json

from hackatum.embed_audio import run
from hackatum.encoders.audio import available


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--encoder", required=True, help=f"one of {available()}")
    p.add_argument("--variant", default="resample", help="'resample' (default) or 'timeexp<k>'")
    p.add_argument("--limit", type=int, default=None, help="only the first N manifest rows (smoke tests)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    summary = run(a.dataset, a.encoder, a.variant, a.limit, a.batch_size, a.device)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
