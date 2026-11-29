# Dataset inspection

Read-only scripts that measured every dataset in `~/datasets` for
`docs/dataset-deep-research-report.md` (Part A): clip counts and durations from audio headers, label vocabularies, duplicates, spectra.

- Environment: `conda env create -f environments/datainfo.yml` (numpy, pandas, pyarrow, h5py, soundfile, scipy).
- Run with `conda run -n datainfo python -I <script>`; every script reads `~/datasets/...` and writes its outputs
  **next to itself** (`summary.json`, `summary.md`, plus tables).
- Committed: scripts, `summary.json` / `summary.md`, and small label tables. Large per-clip intermediates
  (`*.parquet`, `clips.csv`, `hashes.csv`, `zip_index.json`, …) are git-ignored and can be regenerated.
- Nothing is ever extracted into `~/datasets`; zip and parquet members are read in-stream.

| Folder | Scripts (run in this order) |
|---|---|
| `zebra_finch/` | `inspect_zf.py` → `inspect_zf2.py` → `summarize_zf.py` |
| `meerkat/` | `scan_labels.py` (full pass, 32 procs) → `check_wavs.py` → `summarize_meerkat.py` |
| `egyptian_fruit_bat/` | `01_check_zips.py` → `02_tables.py` → `03_wav_psd.py` (`Metadata.txt` = text of the dataset's Metadata.pdf) |
| `animal-sounds/` | `inspect_animal_sounds.py` → `extra_checks.py` |
| `AnimalSpeak/` | `inspect_animalspeak.py` |
| `beans_humbugdb/`, `beans_watkins/`, `esc50/`, `INatSoundsMini/`, `urbansound8K/` | `python -I common/scan.py ~/datasets/<ds> <audio_col> <ds>/clips.csv` and `python -I common/hash_audio.py ~/datasets/<ds> <audio_col> <ds>/hashes.csv`, then `<ds>/summarize.py`; extras `esc50/silence.py`, `INatSoundsMini/taxonomy_lookup.py` (queries GBIF/iNaturalist with species names) |

`animal-sounds/` and `AnimalSpeak/` have no `summary.md`; see `docs/dataset-deep-research-report.md` Part A §2.4 and §3.
