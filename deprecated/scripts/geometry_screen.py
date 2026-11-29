"""Geometry screen (ORACLE diagnostic, uses labels): rank audio encoder x layer x preprocessing x text columns.

    python -I deprecated/scripts/geometry_screen.py --workers 6                 # everything cached, resumable
    python -I deprecated/scripts/geometry_screen.py --dataset zebra_finch --audio-encoder beats --layers 6,last
    python -I deprecated/scripts/geometry_screen.py --summary --top 10          # top combinations per dataset by class-level z

Rows are appended to results/screen/<dataset>.csv; combinations already present are skipped. One process per
worker, one BLAS thread each (set before numpy is imported). See hackatum.deprecated.screen for the metric definitions.
"""

import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works with `python -I` without install

import pandas as pd  # noqa: E402

from hackatum.deprecated import screen  # noqa: E402
from hackatum.paths import RESULTS  # noqa: E402


def _list(s):
    return [v for v in s.split(",") if v] if s else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", help="comma list (default: every dataset with audio + text cache + manifest)")
    ap.add_argument("--audio-encoder", help="comma list")
    ap.add_argument("--text-encoder", help="comma list")
    ap.add_argument("--text-set", help="comma list")
    ap.add_argument("--layers", help="comma list of layer indices and/or 'last' (default: all cached layers)")
    ap.add_argument("--preps", default=",".join(screen.AUDIO_PREPS), help="audio preprocessing variants")
    ap.add_argument("--text-preps", default=",".join(screen.TEXT_PREPS), help="text preprocessing variants")
    ap.add_argument("--level", help="label column (default: species for esc50, call_type otherwise)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-perm", type=int, default=2000, help="sampled permutations when C > 8")
    ap.add_argument("--n-restarts", type=int, default=64, help="2-opt restarts when C > 8")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=RESULTS / "screen")
    ap.add_argument("--summary", action="store_true", help="print the top combinations per dataset and exit")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--distinct", action="store_true",
                    help="summary: best row per (audio encoder, text encoder, text set) only")
    args = ap.parse_args()

    if args.summary:
        pd.set_option("display.width", 250)
        for ds, df in screen.summary(args.out, _list(args.dataset), args.top, args.distinct).items():
            print(f"\n== {ds}: top {len(df)} by class-level z (ORACLE diagnostic, labels used) ==")
            print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        return

    layers = [v if v == "last" else int(v) for v in _list(args.layers) or []] or None
    total = 0
    for ds in _list(args.dataset) or screen.discover_datasets():
        total += screen.run_dataset(
            ds, args.out, _list(args.audio_encoder), _list(args.text_encoder), _list(args.text_set), layers,
            _list(args.preps), _list(args.text_preps), args.workers, args.n_perm, args.n_restarts, args.seed,
            args.level, log=lambda m: print(m, flush=True))
    print(f"done: {total} new rows in {args.out}")


if __name__ == "__main__":
    main()
