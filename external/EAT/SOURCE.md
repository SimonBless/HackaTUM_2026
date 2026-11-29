# Vendored: EAT (Efficient Audio Transformer)

- Upstream: https://github.com/cwx-worst-one/EAT
- Commit: `06c1c34e2afd8dc35297e6d3815d31dbeec9d372` (2025-11-30, "Update README.md")
- Vendored on 2026-11-28 by `git clone` + removing `.git` (no submodule). Licence: MIT (`LICENSE`).
- Used as a fairseq `user_dir` for continued self-supervised pretraining (see `docs/FINETUNE_EAT.md`).

## Local changes (all marked `[HackaTUM patch]`)

The fbank normalisation was hard-coded to EAT's AudioSet constants. It is now a task option, with the same
defaults, so unpatched behaviour is unchanged unless `task.norm_mean` / `task.norm_std` are set:

- `tasks/pretraining_AS2M.py`: new `MaeImagePretrainingConfig.norm_mean` (-4.268) and `norm_std` (4.569), passed
  to `MaeImageDataset`.
- `data/mae_image_dataset.py`: accepts `norm_mean` / `norm_std` and passes them to `FileAudioDataset`.
- `data/raw_audio_dataset.py`: `FileAudioDataset` stores them and uses them instead of the hard-coded constants
  (the ESC-50 / SPC-2 overrides are untouched).

No other file was changed.
