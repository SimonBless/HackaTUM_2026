"""Build the manifest + clipped mono WAVs for one dataset.

    python -I scripts/build_manifest.py --dataset {esc50,zebra_finch,meerkat,watkins,animal_sounds,animal_mix,inat_mini} [--overwrite]

Writes AUDIO_CACHE/<dataset>/*.wav and MANIFESTS/<dataset>.parquet (see hackatum.paths / hackatum.manifest).
"""

import argparse
import os
import stat

from hackatum import manifest
from hackatum.datasets.common import summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["esc50", "zebra_finch", "meerkat", "watkins", "animal_sounds", "animal_mix", "inat_mini"])
    ap.add_argument("--overwrite", action="store_true", help="re-write WAVs that already exist")
    ap.add_argument("--workers", type=int, default=12, help="meerkat only: worker processes")
    args = ap.parse_args()

    if args.dataset == "esc50":
        from hackatum.datasets import esc50

        df = esc50.build(overwrite=args.overwrite)
        level = "species"
    elif args.dataset == "zebra_finch":
        from hackatum.datasets import zebra_finch

        df, report = zebra_finch.build(overwrite=args.overwrite)
        level = "call_type"
        print(f"unparsed names ({len(report['unparsed'])}):", *report["unparsed"], sep="\n  ")
        print(f"dropped duplicates ({len(report['dropped_duplicates'])}):", *report["dropped_duplicates"], sep="\n  ")
    elif args.dataset == "watkins":
        from hackatum.datasets import watkins

        df, report = watkins.build(overwrite=args.overwrite)
        level = "species"
        print(f"dropped, conflicting labels ({len(report['conflicting_labels'])}):", *report["conflicting_labels"])
    elif args.dataset == "animal_sounds":
        from hackatum.datasets import animal_sounds

        df = animal_sounds.build(overwrite=args.overwrite)
        level = "label"
    elif args.dataset == "inat_mini":
        from hackatum.datasets import inat_mini

        df = inat_mini.build(overwrite=args.overwrite)
        level = "species"
    elif args.dataset == "animal_mix":
        from hackatum.datasets import animal_mix

        df = animal_mix.build()  # derived from the other manifests, writes no audio
        level = "species"
    else:
        from hackatum.datasets import meerkat

        df = meerkat.build(overwrite=args.overwrite, workers=args.workers)
        level = "call_type"

    manifest.save(df, args.dataset)
    out = manifest.MANIFESTS / f"{args.dataset}.parquet"
    try:
        os.chmod(out, os.stat(out).st_mode | stat.S_IRGRP | stat.S_IWGRP)
    except OSError:
        pass
    print(f"\n{args.dataset}: {len(df)} clips -> {manifest.MANIFESTS / (args.dataset + '.parquet')}")
    print(summarize(df, level))
    print(df.groupby("split").duration_s.describe().round(3).to_string())


if __name__ == "__main__":
    main()
