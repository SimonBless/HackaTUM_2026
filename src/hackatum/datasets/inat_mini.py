"""iNatSoundsMini (HF `mteb/INatSoundsMini` parquet snapshot): a many-species subset.

The snapshot has 2048 distinct recordings of 1212 species (the `test-*` shards are byte-identical copies of the
`train-*` shards and are not read). Labels are weak: one species per recording (median 14 s), no call types.
Most species have a single recording, the maximum is 11.

- Species subset: species with at least MIN_RECORDINGS = 3 recordings, ranked by (number of recordings
  descending, scientific name ascending); the first N_SPECIES = 120 are kept (all 70 species with >= 4
  recordings plus the alphabetically first 50 with exactly 3). The subset is listed in configs/class_names.yaml.
- species = raw `label` (scientific binomial, e.g. "Catharus ustulatus"); call_type / caller_id empty.
- Clips: each recording is cut into consecutive non-overlapping CLIP_S = 5 s chunks (a shorter final chunk is
  kept only if the whole recording is shorter than 5 s). Per recording the PER_RECORDING = 5 chunks with the
  highest energy are kept; per species at most PER_SPECIES = 30 clips (loudest chunk of every recording first,
  then the second loudest, ...). Chunks of one recording are near-duplicates in recording conditions.
  The weak label means the named species need not be audible in every chunk.
- clip_id = "<recording uuid>_<chunk start in ms>"; `recording` = the uuid. Native 22.05 kHz mono.
- split (frozen, seed 0): ~80/20 fit/heldout, stratified by species and RECORDING-DISJOINT. With 3 recordings
  per species this means 2 recordings in fit and 1 in heldout (heldout share is then about a third).
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

from hackatum.datasets.common import grouped_stratified_split, make_dir, to_mono, write_wav
from hackatum.paths import AUDIO_CACHE, DATASETS

NAME = "inat_mini"
SOURCE_DIR = DATASETS / "INatSoundsMini" / "data"
MIN_RECORDINGS, N_SPECIES = 3, 120
CLIP_S, PER_RECORDING, PER_SPECIES = 5.0, 5, 30


def select_species(labels: pd.Series, n_species: int = N_SPECIES, min_recordings: int = MIN_RECORDINGS) -> list[str]:
    c = labels.value_counts().rename_axis("label").reset_index(name="n")
    c = c[c.n >= min_recordings].sort_values(["n", "label"], ascending=[False, True])
    return c.label.head(n_species).tolist()


def chunks(x: np.ndarray, sr: int, clip_s: float = CLIP_S, per_recording: int = PER_RECORDING) -> list[tuple[int, int, int]]:
    """[(energy rank, start, stop)] of the loudest non-overlapping chunks, loudest first."""
    n = int(round(clip_s * sr))
    if len(x) <= n:
        return [(0, 0, len(x))]
    starts = np.arange(0, len(x) - n + 1, n)
    energy = np.array([float(np.square(x[a:a + n], dtype=np.float64).sum()) for a in starts])
    order = np.argsort(-energy, kind="stable")[:per_recording]
    return [(rank, int(starts[i]), int(starts[i]) + n) for rank, i in enumerate(order)]


def build(source_dir: Path = SOURCE_DIR, audio_dir: Path = AUDIO_CACHE / NAME, overwrite: bool = False,
          n_species: int = N_SPECIES, min_recordings: int = MIN_RECORDINGS) -> pd.DataFrame:
    audio_dir = make_dir(audio_dir)
    files = sorted(Path(source_dir).glob("train-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no train-*.parquet shards in {source_dir}")
    labels = pd.concat([pq.ParquetFile(f).read(columns=["label"]).to_pandas() for f in files])["label"]
    keep = set(select_species(labels, n_species, min_recordings))
    rows = []
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=20):
            for r in batch.to_pylist():
                if r["label"] not in keep:
                    continue
                rec = Path(r["audio"]["path"]).stem
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                x = to_mono(x)
                for rank, a, b in chunks(x, sr):
                    clip_id = f"{rec}_{int(round(a / sr * 1000)):07d}"
                    out = audio_dir / f"{clip_id}.wav"
                    if overwrite or not out.exists():
                        write_wav(out, x[a:b], sr)
                    rows.append(dict(
                        clip_id=clip_id, dataset=NAME, audio_path=str(out.resolve()), sample_rate=int(sr),
                        duration_s=(b - a) / sr, source=f"{f.name}:{r['audio']['path']}", species=r["label"],
                        call_type="", caller_id="", recording=rec, energy_rank=rank, win_t0=a / sr,
                        source_duration_s=len(x) / sr,
                    ))
    df = pd.DataFrame(rows).sort_values(["species", "energy_rank", "recording"])
    df = df.groupby("species", sort=False).head(PER_SPECIES)
    df = df.sort_values("clip_id").reset_index(drop=True)
    df["split"] = grouped_stratified_split(df["species"], df["recording"]).to_numpy()
    return df
