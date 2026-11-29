"""Compute md5 of every clip's encoded audio bytes (read-only) to detect exact
duplicates within/between splits. Usage: python -I hash_audio.py <dataset_dir> <audio_col> <out_csv>
Rows are emitted in the same order as scan.py (sorted shards, row groups in order)."""
import glob
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pyarrow.parquet as pq


def job(a):
    path, rg, col = a
    t = pq.ParquetFile(path).read_row_group(rg, columns=[col]).column(0).to_pylist()
    return [(os.path.basename(path), rg, i, hashlib.md5(x["bytes"]).hexdigest()) for i, x in enumerate(t)]


if __name__ == "__main__":
    d, col, out = sys.argv[1:4]
    jobs = [(s, rg, col) for s in sorted(glob.glob(os.path.join(d, "data", "*.parquet")))
            for rg in range(pq.ParquetFile(s).num_row_groups)]
    with ProcessPoolExecutor(24) as ex:
        rows = [r for part in ex.map(job, jobs) for r in part]
    pd.DataFrame(rows, columns=["shard", "row_group", "idx_in_rg", "md5"]).to_csv(out, index=False)
    print(out, len(rows))
