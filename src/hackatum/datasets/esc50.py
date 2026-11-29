"""ESC-50 (HF `ashraq/esc50` parquet snapshot): all 2000 clips, 5 s, 44.1 kHz mono.

- species  = raw ESC-50 `category` (e.g. "dog", "chirping_birds", "chainsaw"); call_type/caller_id empty.
- is_animal = category is one of ESC-50's animal sources (10 vocal + insects/crickets, see
  analysis/dataset_inspection/esc50/summary.md); is_animal_vocal = vocal subset only.
- split (frozen, seed 0): 80/20 fit/heldout, stratified by category, grouped by Freesound `src_file` so clips cut from the same
  source recording never straddle the split (seed 0). ESC-50's own `fold` is kept as an extra column.
"""

import io
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

from hackatum.datasets.common import grouped_stratified_split, make_dir, to_mono, write_wav
from hackatum.paths import AUDIO_CACHE, DATASETS

NAME = "esc50"
SOURCE_DIR = DATASETS / "esc50" / "data"
ANIMAL_VOCAL = {"dog", "rooster", "pig", "cow", "frog", "cat", "hen", "sheep", "crow", "chirping_birds"}
ANIMAL_NONVOCAL = {"insects", "crickets"}


def build(source_dir: Path = SOURCE_DIR, audio_dir: Path = AUDIO_CACHE / NAME, overwrite: bool = False) -> pd.DataFrame:
    audio_dir = make_dir(audio_dir)
    files = sorted(Path(source_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet shards in {source_dir}")
    rows = []
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=200):
            for r in batch.to_pylist():
                stem = Path(r["filename"]).stem
                out = audio_dir / f"{stem}.wav"
                info = sf.info(io.BytesIO(r["audio"]["bytes"]))
                if overwrite or not out.exists():
                    x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                    write_wav(out, to_mono(x), sr)
                    dur = len(x) / sr
                else:
                    sr, dur = info.samplerate, info.frames / info.samplerate
                rows.append(
                    dict(
                        clip_id=stem,
                        dataset=NAME,
                        audio_path=str(out.resolve()),
                        sample_rate=int(sr),
                        duration_s=float(dur),
                        source=f"{f.name}:{r['filename']}",
                        species=r["category"],
                        call_type="",
                        caller_id="",
                        fold=int(r["fold"]),
                        target=int(r["target"]),
                        esc10=bool(r["esc10"]),
                        src_file=str(r["src_file"]),
                        is_animal=r["category"] in ANIMAL_VOCAL | ANIMAL_NONVOCAL,
                        is_animal_vocal=r["category"] in ANIMAL_VOCAL,
                    )
                )
    df = pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)
    df["split"] = grouped_stratified_split(df["species"], df["src_file"]).to_numpy()
    return df
