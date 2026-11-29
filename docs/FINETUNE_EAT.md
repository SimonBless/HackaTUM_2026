# Fine-tuning track: EAT continued pretraining of eat-all on unlabelled MeerKAT

*2026-11-28. Plan context: `docs/PLAN.md` Phase 5b and decision 9. Evaluation is not part of this track; the
alignment pipeline consumes the embeddings listed at the end.*

## What and why (one run)

| | Choice | Why |
|---|---|---|
| Model | **ESP `esp-aves2-eat-all`**: EAT ViT-B (92.6 M parameters incl. decoder), 16 kHz, 12 × 768 | Self-supervised only (model card: "self-supervised pretraining checkpoint"), broadest relevant corpus: AudioSet 5.7k h + Xeno-canto 10.4k h + iNaturalist 1.5k h + Animal Sound Archive 78 h + Watkins 27 h. AVEX (ICLR 2026) found the bio + general mix generalises best. |
| Objective | **EAT's own** (data2vec 2.0 family): EMA teacher, inverse block masking 80 %, 16 masked clones per clip, frame regression on the average of all 12 teacher layers + utterance (CLS) loss | Continues the objective the weights were trained with; official code, unmodified apart from a configurable normalisation. No labels, no text. |
| Data | **MeerKAT**, all 380,669 ten-second 8 kHz clips (1,057 h) **except** the 3,923 source clips used by the evaluation manifest (fit, heldout, unlabelled demo) | Largest unlabelled in-domain set; 8 kHz loses nothing at 16 kHz; clips are exactly EAT's 10 s window; it is the round-1 dataset. No annotation is used for selection. |
| Budget | One seed (1), one learning rate (5e-5), 3.0 M clips = 62,500 updates at global batch 48 (≈ 7.9 epochs) | As agreed: one seed, one lr, one model, one dataset. |

## Files

| Path | What |
|---|---|
| `external/EAT/` | Vendored official EAT code (commit `06c1c34`, MIT); `SOURCE.md` lists the one patch (configurable fbank normalisation) |
| `environments/hk-eat.yml`, `environments/install_hk_eat.sh` | Env: Python 3.10, torch 2.1.2 + cu121 (sm_80/89/90), fairseq @ `3d262bb`, hydra 1.0.7, omegaconf 2.0.6 |
| `configs/eat/continue_meerkat.yaml` | Training config = `external/EAT/config/pretraining_AS2M.yaml`, every deviation marked `# CHANGED` |
| `src/hackatum/finetune/eat_data.py`, `scripts/build_eat_meerkat_data.py` | Training data: FLAC in 32 uncompressed zip shards + `train.tsv` (read by EAT's loader through byte offsets) |
| `src/hackatum/finetune/eat_fairseq.py`, `scripts/convert_eat_checkpoint.py` | Config composition (as `hydra_train`), ESP safetensors → fairseq checkpoint (teacher = copy of student) |
| `scripts/eat_norm_check.py` | Label-free check of the fbank normalisation constants |
| `scripts/run_eat_continue.sh` | Launcher (local and Slurm); resumes from `checkpoint_last.pt` automatically |
| `slurm/eat_continue_meerkat.sbatch` | LRZ job, 4 × H100 |
| `scripts/sync_eat_lrz.sh` | `push` code/data/checkpoint to LRZ, `pull` the trained checkpoint back |
| `src/hackatum/encoders/audio/eat.py`, `scripts/embed_eat.py` | Embedding extraction (registry names `eat_all`, `eat_all_ft_meerkat`) |
| `tests/test_eat_data.py` | Shard builder round trip (no GPU, no shared storage) |

Storage (outside the repo): weights `~/models/eat/esp-aves2-eat-all/` (ESP safetensors @ `1c082a9c`, sha256
`56159edf…`, plus `eat-all.fairseq.pt`); training data `~/embeddings/eat_data/meerkat/` (19 GB) and
`…/meerkat_smoke/` (2,000 clips); runs `~/embeddings/eat_runs/`.

## Changes to the official recipe (and why)

| Setting | EAT AS-2M | Here | Reason |
|---|---|---|---|
| Init | random | ESP eat-all student + decoder; **teacher = copy of student** | ESP did not release the EMA teacher; at the end of pretraining (decay 0.99999) teacher ≈ student |
| Peak lr / warmup | 5e-4 / 53,333 | **5e-5 / 2,000** | continued pretraining; warmup ≈ 3 % of the run |
| EMA decay | 0.9998 → 0.99999 over 100k | **0.9999 → 0.99999 over the run** | teacher already converged |
| fbank normalisation | −4.268 / 4.569 (AudioSet) | **−5.553 / 4.606** | ESP's eat-all value; confirmed by the loss check below |
| Checkpoints | every 10k updates | every 5k + on time stop | saves take ~40 s; job limit 6 h |
| Everything else | — | unchanged | masking, clones, targets, losses, optimizer, batch 12/GPU, fp16, clip 4 |

## Verified on this machine (RTX 4500 Ada, 2026-11-28)

- **Data**: 380,669 clips, 1,057.4 h, 19 GB; decoding the shards is bit-identical to the original WAVs; one CPU
  worker prepares 159 clips/s (read + FLAC + resample + fbank + masks), so 10 workers/GPU are ample.
- **Conversion**: strict key match (164 student tensors, 150 teacher tensors, 14 decoder tensors), teacher = student
  exactly.
- **Normalisation check** (EAT loss, 96 clips, identical masks; lower is better):

  | Candidate | MeerKAT | ESC-50 |
  |---|---|---|
  | eat-all −5.553 / 4.606 | 13.598 | **12.995** |
  | eat-bio −7.343 / 4.412 | 13.590 | 13.276 |
  | AudioSet −4.268 / 4.569 | 13.742 | 13.288 |
  | random-init model (sanity) | 3,624 | 3,617 |

- **Smoke training** (1 GPU, 2,000 clips, 200 + 50 updates): loss 13.5 → 10.4, target variance stable at 0.978,
  prediction variance 0.70 → 0.76 (no collapse); 12 skipped steps at the start while fp16 dynamic loss scaling
  settles (expected: EAT's loss is summed over ~79k tokens; that is why the recipe sets `min_loss_scale 1e-6`);
  **24 clips/s** (2.0 updates/s at batch 12); epoch boundary, checkpoint save and **resume** from
  `checkpoint_last.pt` work.
- **Batch file**: run locally end to end with an `srun` shim (staging, tsv root rewrite, training, cleanup).
- **Embeddings**: both encoders give finite 13-layer vectors; batch 1 vs 32 differ by ≤ 1e-4 (relative).
  `~/embeddings/eat-all/meerkat/` is written (4,100 clips, 22 s).

## Cluster run (LRZ)

**GPUs: one full `mcml-hgx-h100-94x4` node (4 × H100).** Expected 260–430 clips/s (assumes an H100 is 3–5× the
RTX 4500 Ada for this model; not measured) → 3.0 M clips in **≈ 2–3.2 h**. Two GPUs would need 4–6.5 h, too close
to the limit. Fallback partition `mcml-hgx-a100-80x4` (4 × A100): ≈ 3.5–5.5 h. `STOP_HOURS=5.6` makes fairseq
stop and save before Slurm's 6 h limit in any case; resubmitting resumes.

```bash
# on this machine (needs `ssh mcml` to work)
scripts/sync_eat_lrz.sh push
# on the LRZ login node
cd ~/HackaTUM2026 && bash environments/install_hk_eat.sh      # once (CONDA_BASE if conda is not ~/miniconda3)
mkdir -p logs && sbatch --mail-user=<your address> slurm/eat_continue_meerkat.sbatch
tail -f logs/eat_ft_meerkat-<jobid>.out                        # what to watch: see below
# afterwards, on this machine
scripts/sync_eat_lrz.sh pull                                   # -> ~/models/eat/eat-all-ft-meerkat/checkpoint_last.pt
conda activate hk-eat && python -I scripts/embed_eat.py --encoder eat_all_ft_meerkat --dataset meerkat
```

**What to watch in the log** (one `train_inner` line every 50 updates): `loss` falling then flattening around
≤ 10; `target_var` ≈ 0.98 and `pred_var` ≈ 0.7–0.8 (a drop towards 0 = collapse); `ups` (updates/s at global batch 48)
≈ 5–9 expected; **≥ 3.5 is needed** to finish 62,500 updates within 5 h; `loss_scale` settles after the first ~12 updates (persistent `gradient overflow` messages
later on are a problem); `gb_free` stays positive.

## Embeddings (input to the evaluation pipeline)

| Folder | Encoder | Status |
|---|---|---|
| `~/embeddings/eat-all/meerkat/` | eat-all, not fine-tuned | **done** |
| `~/embeddings/eat-all-ft-meerkat/meerkat/` | after the run | after the cluster job |

Same files as the shared cache (`layer_0..12.npy` float16 `[4100, 768]` raw pooled vectors, `ids.txt` in manifest
order, `info.json`), only under these roots instead of `~/embeddings/emb/audio/meerkat/<encoder>/resample/`.
Pooling: mean over the signal patch tokens of each block (CLS excluded); the primary layer is the last (12).

## Open questions and uncertainties

1. **Cluster access**: `~/.ssh/config` points `mcml` at `~/.ssh/mcml`, which does not exist on this machine, so
   Claude cannot submit or read logs on LRZ. Either add the key here or paste the log tail.
2. **H100 speed is extrapolated**, not measured (RTX 4500: 24 clips/s). If `ups` in the first minutes implies more
   than ~5 h, lower `MAX_UPDATE` and resubmit (cosine schedule follows `MAX_UPDATE`).
3. **LRZ specifics unverified**: QoS `mcml` on the H100 partition, `--cpus-per-task=48` / `--mem=256G` availability,
   node-local `$TMPDIR` size, conda location (`CONDA_BASE`). The script falls back to reading shards from the
   network filesystem if `$TMPDIR` has < 30 GB.
4. **Teacher initialisation**: the teacher starts as a copy of the student, not ESP's real EMA teacher (not released).
5. **EMA schedule and lr are our choice** (continued-pretraining heuristics), single values, no sweep. With one run,
   too little change (lr too low) or forgetting (too high) can only be seen afterwards.
6. **Normalisation**: eat-all's constants win clearly on ESC-50 and tie with eat-bio's on MeerKAT; whether ESP's own
   pretraining used exactly these is not documented.
7. **Leakage**: MeerKAT has no session IDs, so training clips can come from the same sessions as evaluation clips
   (label-free, but transductive). All evaluation source clips themselves are excluded.
8. **Defaults taken without explicit confirmation**: no energy filter on training clips (all clips, as animal2vec);
   the 2,000 unlabelled demo clips are excluded from training.
9. **Train/eval length mismatch**: training sees 10 s windows; evaluation clips are 0.5–2 s (padded only to the next
   16 frames, pooled over signal patches).
10. **Embedding location**: the requested folders differ from the shared cache path that `hackatum.cache.load_audio`
    reads; the evaluation pipeline needs to read these roots (or symlink).
11. **Licences**: eat-all weights CC-BY-NC-SA-4.0 → the fine-tuned weights inherit it; MeerKAT data CC BY-NC.
    Do not publish the fine-tuned weights without these terms.
12. **fp16 numerics**: the recipe's fp16 with dynamic loss scaling works here (as in EAT); bf16 was not tried.
