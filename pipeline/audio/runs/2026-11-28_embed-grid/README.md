# 2026-11-28_embed-grid

Fill the embedding grid (every dataset × window × model of `configs/embedding_plan.yaml`, all layers) on atcremers.

- Command (per Slurm user, from the repo root): `pipeline/audio/scripts/feed_slurm.sh 2026-11-28_embed-grid [model ...]`
  (see `docs/RUN_ON_SLURM.md`). a teammate also runs `run_plan.py --models birdmae_base --skip-cluster-only` on the
  workstation GPU and starts the feeder with `birdmae_base`.
- Who runs what, heartbeats, notes: `~/embeddings/coordination/`.
- Outputs: `~/embeddings/audio/<dataset>/<window>/<model>/`; progress on the status dashboard
  (`scripts/status.py`).
- Each user's feeder writes `sbatch/`, `logs/` and `jobs.tsv` (Slurm job ids) here in their own checkout; they are
  git-ignored.
