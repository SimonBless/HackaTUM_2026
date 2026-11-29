"""Build unified WebDataset shards (FLAC + JSON per sample) for one or more datasets.

    python -I scripts/build_webdataset.py esc50 zebra_finch --workers 8
    python -I scripts/build_webdataset.py catmeows --limit 20 --out /some/test/dir   # quick check

Output: WEBDATASETS/<dataset>/ (default ~/embeddings/webdataset). Format and the common JSON
schema: src/hackatum/wds.py; per-dataset label mapping: src/hackatum/wds_sources.py (also copied into info.json).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/audio (audio_pipeline)

import argparse
import os
import itertools
import json

from audio_pipeline import wds
from audio_pipeline.wds_sources import NOTES, SOURCES


def main() -> None:
    os.umask(0o002)  # everything we write is shared with the shared group
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", choices=sorted(SOURCES))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples (testing)")
    ap.add_argument("--out", type=Path, default=wds.WEBDATASETS)
    a = ap.parse_args()
    for name in a.datasets:
        items = SOURCES[name]()
        if a.limit:
            items = itertools.islice(items, a.limit)
        info = wds.build(name, items, NOTES[name], workers=a.workers, out_root=a.out, overwrite=a.overwrite)
        print(json.dumps({k: info[k] for k in ("dataset", "n_samples", "n_shards", "total_flac_gb", "total_hours",
                                               "n_lossy_quantised", "n_errors", "behavior_label_kind")}), flush=True)


if __name__ == "__main__":
    main()
