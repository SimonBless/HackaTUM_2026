"""Watkins Marine Mammal Sound Database, BEANS version (HF `DBD-research-group/beans_watkins` parquet snapshot).

1898 rows in the BEANS splits train / train_low / valid / test, 31 species, one file = one "best of" cut.

- species = raw BEANS `label` (e.g. "Grampus,_Rissos_Dolphin"); call_type / caller_id empty.
- Duplicates: the BEANS splits overlap (train_low is a subset of train, a few files recur elsewhere). Files are
  de-duplicated by file name (file name <-> audio md5 is one-to-one, checked in analysis/dataset_inspection).
  The 25 files that carry two different species labels are dropped entirely. Result: 1645 clips.
- Audio: files are kept whole up to MAX_S = 10 s (median 1.7 s). Longer files (164, up to 21 min; mostly fin and
  humpback whale) are cut to the 10 s window with the highest energy, so every encoder sees the same audio
  (CLAP would otherwise silently keep only the first 10 s). Native sample rate is kept (600 Hz - 166.6 kHz, see
  `sample_rate`); resampling to the encoder rate happens at embedding time.
  CAUTION: the sample rate alone predicts the species with 43% accuracy (summary.md), so band-limiting after
  resampling is a recording shortcut that audio encoders can pick up.
- clip_id = file stem (e.g. "8300604C"). `recording` = first 5 characters (year + recording number),
  `beans_split` = the BEANS splits the file occurs in.
- split (frozen, seed 0): 80/20 fit/heldout, stratified by species, per clip. NOT grouped by recording: many
  species have only 1-3 source recordings (leopard seal, melon-headed whale: 1), so a recording-disjoint split
  would leave classes without heldout clips. Cuts from one recording therefore occur in both splits.
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

from hackatum.datasets.common import grouped_stratified_split, make_dir, to_mono, write_wav
from hackatum.paths import AUDIO_CACHE, DATASETS

NAME = "watkins"
SOURCE_DIR = DATASETS / "beans_watkins" / "data"
MAX_S = 10.0


def loudest_window(x: np.ndarray, sr: int, length_s: float = MAX_S) -> tuple[int, int]:
    """(start, stop) sample indices of the `length_s` window with the highest energy (hop = length / 20)."""
    n = int(round(length_s * sr))
    if len(x) <= n:
        return 0, len(x)
    e = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = np.arange(0, len(x) - n + 1, max(1, n // 20))
    a = int(starts[np.argmax(e[starts + n] - e[starts])])
    return a, a + n


def scan(source_dir: Path) -> pd.DataFrame:
    """One row per distinct file name: label set and the BEANS splits it occurs in (no audio decoded)."""
    files = sorted(Path(source_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet shards in {source_dir}")
    rows = []
    for f in files:
        beans_split = f.name.rsplit("-", 3)[0]
        t = pq.ParquetFile(f).read(columns=["label", "path.path"]).to_pandas()
        names = t["path"].map(lambda d: d["path"])
        rows.append(pd.DataFrame(dict(name=names, label=t["label"], beans_split=beans_split, shard=f.name)))
    d = pd.concat(rows, ignore_index=True)
    g = d.groupby("name", sort=True)
    return pd.DataFrame(dict(
        n_labels=g.label.nunique(), label=g.label.first(), shard=g.shard.first(),
        beans_split=g.beans_split.agg(lambda s: "+".join(sorted(set(s)))),
    )).reset_index()


def build(source_dir: Path = SOURCE_DIR, audio_dir: Path = AUDIO_CACHE / NAME, overwrite: bool = False):
    """Returns (manifest DataFrame, report dict with the dropped conflicting-label files)."""
    audio_dir = make_dir(audio_dir)
    index = scan(source_dir)
    conflicts = index[index.n_labels > 1].name.tolist()
    keep = index[index.n_labels == 1].set_index("name")
    rows, done = [], set()
    for f in sorted(Path(source_dir).glob("*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=20):
            for r in batch.to_pylist():
                name = r["path"]["path"]
                if name not in keep.index or name in done:
                    continue
                done.add(name)
                stem = Path(name).stem
                out = audio_dir / f"{stem}.wav"
                raw = r["path"]["bytes"]
                info = sf.info(io.BytesIO(raw))
                sr, src_dur = info.samplerate, info.frames / info.samplerate
                a, b = (0, info.frames) if src_dur <= MAX_S else (None, None)
                if overwrite or not out.exists() or a is None:
                    x, sr = sf.read(io.BytesIO(raw), dtype="float32")
                    x = to_mono(x)
                    a, b = loudest_window(x, sr)
                    if overwrite or not out.exists():
                        write_wav(out, x[a:b], sr)
                rows.append(dict(
                    clip_id=stem, dataset=NAME, audio_path=str(out.resolve()), sample_rate=int(sr),
                    duration_s=(b - a) / sr, source=f"{f.name}:{name}", species=r["label"], call_type="",
                    caller_id="", recording=stem[:5], beans_split=keep.loc[name, "beans_split"],
                    source_duration_s=float(src_dur), win_t0=a / sr, source_subtype=info.subtype,
                ))
    df = pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)
    df["split"] = grouped_stratified_split(df["species"]).to_numpy()
    return df, dict(conflicting_labels=conflicts)
