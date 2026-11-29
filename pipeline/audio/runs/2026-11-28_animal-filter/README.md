# 2026-11-28 animal-filter: CLAP2-L animal-sound score (`animal_clap2l`) and its sanity check

What: `clap2_large` embeddings (all layers) computed on the workstation GPU into the shared store for the `whole`
window of zebra_finch, catmeows, esc50, urbansound8k, humbugdb; annotation `animal_clap2l` (captions v2, hash
`6c8a58e3c104`) computed for those five; sanity check against known content.

Commands (repo root, `umask 002`, `PYTHONPATH=src:pipeline/audio`, `PY=$HK_ENV_ROOT/hk-text/bin/python`):

```bash
$PY -s pipeline/audio/scripts/embed_wds.py <dataset> --models clap2_large --windows whole --batch-size 8 --no-catalog
$PY -s pipeline/audio/scripts/annotate_animal.py
$PY -s pipeline/audio/scripts/check_animal_filter.py --meerkat-sample 2000 --meerkat-cache <scratch>/meerkat_sample.npz \
    --out pipeline/audio/runs/2026-11-28_animal-filter
```

Outputs: `embeddings/audio/<dataset>/whole/clap2_large/`, `embeddings/audio/<dataset>/whole/annotations/animal_clap2l.{parquet,json}`,
text-embedding cache `embeddings/audio/_text_cache/`. Metrics: `metrics.json`, printout `check_output.txt`.
A Slurm CPU test job (`ann_animal_clap2l_catmeows`, job 2053607, node2) rebuilt catmeows' annotation in 3 s.

MeerKAT: no clap2_large in the store yet, so 2000 1 s windows with a vocal call event and 2000 without any event
(both from annotated clips, first 3 shards) were embedded in memory only (not stored).

## Results (captions v2)

| set | positives vs negatives | AUC p_animal | median p (pos / neg) |
|---|---|---:|---|
| ESC-50 whole | 12 animal classes vs 38 others | 0.966 | 0.99 / 0.07 |
| UrbanSound8K whole | dog_bark vs 9 others | 0.965 | 1.00 / 0.08 |
| MeerKAT 1 s (sample) | call event vs no event | 0.814 | 0.23 / 0.01 |
| HumBugDB whole | mosquito vs `non-mosquito` | 0.648 | 0.97 / 0.67 |
| zebra finch whole | all calls | - | 0.90 (88 % > 0.3) |
| catmeows whole | all meows | - | 0.99 (100 % > 0.3) |

Caveats: v2 added five non-animal captions (crying baby, laughing/coughing, snoring, siren, power tool) after v1
scored those ESC-50 classes as animal (ESC-50 AUC 0.943 -> 0.966, UrbanSound8K was not looked at before; MeerKAT
unchanged at 0.814), so ESC-50 is not a clean held-out number. HumBugDB `non-mosquito` clips are phone recordings
of hum and handling noise that CLAP2 often calls "a mosquito is buzzing" (top caption for 54 % of them); dropping
that caption makes it worse (AUC 0.595). MeerKAT is 8 kHz (nothing above 4 kHz) and its calls are faint, so
p_animal is low even for call windows: rank within the dataset or use a low threshold there.

Thresholds (tpr = share of animal windows kept, tnr = share of non-animal windows dropped):

| t | ESC-50 | UrbanSound8K | MeerKAT 1 s | zebra finch kept |
|---|---|---|---|---|
| 0.1 | 0.99 / 0.56 | 0.98 / 0.53 | 0.62 / 0.86 | 0.97 |
| 0.3 | 0.97 / 0.73 | 0.97 / 0.72 | 0.45 / 0.96 | 0.88 |
| 0.5 | 0.96 / 0.82 | 0.96 / 0.83 | 0.35 / 0.98 | 0.80 |
| 0.62 (best mean balanced acc.) | 0.94 / 0.86 | 0.94 / 0.87 | 0.31 / 0.98 | 0.75 |

Suggested default for dropping empty / noise windows: `p_animal > 0.3` (keeps ~97 % of animal clips in the clean
sets and 88 % of zebra finch calls). For faint, low-sample-rate data like MeerKAT use 0.05-0.1 or a per-dataset
quantile.
