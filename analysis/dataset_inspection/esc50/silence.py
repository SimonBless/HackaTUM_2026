"""Measure digital-silence padding in ESC-50 clips (read-only): for each clip, the
span between first and last sample with |x| > 1e-4 (float scale) and the fraction of
exactly-zero samples. Writes silence.csv; prints summary."""
import glob
import io
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for s in sorted(glob.glob(os.path.expanduser("~/datasets/esc50/data/*.parquet"))):
    f = pq.ParquetFile(s)
    for rg in range(f.num_row_groups):
        t = f.read_row_group(rg, columns=["filename", "category", "audio"]).to_pylist()
        for r in t:
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            nz = np.flatnonzero(np.abs(x) > 1e-4)
            span = (nz[-1] - nz[0] + 1) / sr if len(nz) else 0.0
            rows.append(dict(filename=r["filename"], category=r["category"], active_span_s=span,
                             zero_frac=float((x == 0).mean())))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "silence.csv"), index=False)
print(df.active_span_s.describe(percentiles=[.05, .25, .5, .75, .95]))
print("clips with active span < 4.5 s:", int((df.active_span_s < 4.5).sum()), "of", len(df))
print("clips with >20% exact zeros:", int((df.zero_frac > .2).sum()))
print(df.groupby("category").active_span_s.median().sort_values().head(10))
