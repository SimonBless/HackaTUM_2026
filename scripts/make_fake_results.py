"""Write a fake manifest, synthetic-tone audio, text cache, per-clip parquet and results JSON for viewer work.

    python scripts/make_fake_results.py --root <scratch dir> [--runs 4]
    python scripts/make_viewer.py --all --pages --work <root>/work --results <root>/results

Never writes to the shared storage: everything goes below --root (<root>/work and <root>/results).
"""

import argparse
from pathlib import Path

from hackatum.fake_data import make_fake

COMBOS = [("fakeenc", "faketext", "geowarp", 0.6), ("fakeenc", "faketext", "random_rotation", 0.25),
          ("otherenc", "faketext", "geowarp", 0.4), ("otherenc", "clap-text", "geowarp", 0.5)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="scratch directory (not /tmp on the shared machine)")
    ap.add_argument("--n-clips", type=int, default=40)
    ap.add_argument("--runs", type=int, default=4, help="number of fake runs (varying encoder/method/seed)")
    a = ap.parse_args(argv)
    work, results = a.root / "work", a.root / "results"
    for i in range(a.runs):
        enc, txt, method, acc = COMBOS[i % len(COMBOS)]
        rid = make_fake(work, results, n_clips=a.n_clips, audio_encoder=enc, text_encoder=txt, method=method,
                        seed=i // len(COMBOS), acc=acc)
        print(rid)
    print(f"\npython scripts/make_viewer.py --all --pages --work {work} --results {results}")


if __name__ == "__main__":
    main()
