"""Scan HF parquet audio shards (read-only) and write one row per clip with
metadata + decoded audio header info (duration, sr, channels, format, subtype).

Usage: python -I scan.py <dataset_dir> <audio_col> <out_csv> [--workers N]
Split name is taken from the shard filename prefix (e.g. train-00000-of-00007).
"""
import io
import os
import sys
import glob
import argparse
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq
import pandas as pd
import soundfile as sf


def header_info(b):
    try:
        i = sf.info(io.BytesIO(b))
        return dict(duration_s=i.frames / i.samplerate if i.samplerate else None,
                    sr=i.samplerate, channels=i.channels, frames=i.frames,
                    fmt=i.format, subtype=i.subtype, decode_err=None)
    except Exception as e:  # fall back: just record the error and magic bytes
        return dict(duration_s=None, sr=None, channels=None, frames=None,
                    fmt=None, subtype=None, decode_err=f"{type(e).__name__}: {e}"[:200],
                    magic=b[:12].hex())


def scan_rowgroup(args):
    path, rg, audio_col = args
    f = pq.ParquetFile(path)
    names = f.schema_arrow.names
    t = f.read_row_group(rg)
    meta = t.drop([audio_col]).to_pandas()
    audio = t.column(audio_col).to_pylist()
    rows = []
    for a in audio:
        b = a.get("bytes") if a else None
        d = dict(audio_path=(a or {}).get("path"), nbytes=len(b) if b else 0)
        if b:
            d.update(header_info(b))
        else:
            d.update(decode_err="no bytes")
        rows.append(d)
    out = pd.concat([meta.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    shard = os.path.basename(path)
    out.insert(0, "shard", shard)
    out.insert(0, "split", shard.split("-")[0])
    out.insert(2, "row_group", rg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dir")
    ap.add_argument("audio_col")
    ap.add_argument("out_csv")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    shards = sorted(glob.glob(os.path.join(a.dataset_dir, "data", "*.parquet")))
    jobs = []
    for s in shards:
        n = pq.ParquetFile(s).num_row_groups
        jobs += [(s, rg, a.audio_col) for rg in range(n)]
    print(f"{len(shards)} shards, {len(jobs)} row groups", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(scan_rowgroup, jobs))
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(a.out_csv, index=False)
    print(f"wrote {len(df)} rows to {a.out_csv}; decode errors: {df['decode_err'].notna().sum()}")


if __name__ == "__main__":
    main()
