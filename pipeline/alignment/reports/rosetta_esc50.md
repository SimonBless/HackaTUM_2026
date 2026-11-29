# GeoWarP on audio: esc50

Generated 2026-11-29T01:25:29+00:00 by `pipeline/alignment/scripts/rosetta_audio.py report` from `results.jsonl` (mean ± std over seeds).

Training corpus 1600 items (two disjoint halves of 800), validation 400 paired items. Zero-shot sets: `esc50_zs` (400 clips, 50 classes, chance top-1 2.0%, top-5 10.0%). Audio X: `beats`.

Reference levels: FOSCTTM chance 0.5, class-oracle 0.009 (right class, random within class); label transfer chance 2.0%.

## Geometry (paired validation set, centred)

Paper scores on the clip pairs; the last two columns are our extra diagnostic on the class means (uses labels).

| X | Y | n | CKA | mutual k-NN | TSI | QSI | class-mean CKA | class-mean mutual k-NN |
|---|---|---|---|---|---|---|---|---|
| beats | qwen3_8b_paper_gen__llm_rich_v3 | 400 | 0.041 | 0.096 | 0.518 | 0.510 | 0.257 | 0.268 (k=5) |
| beats | qwen3_8b_paper_mean__llm_rich_v3 | 400 | 0.011 | 0.067 | 0.512 | 0.510 | 0.120 | 0.180 (k=5) |

## Unpaired (Sec. 4.1)

| method | X | Y | pairs | seeds | FOSCTTM ↓ | mean rank ↓ | zs top-1 % | zs top-5 % | label transfer % |
|---|---|---|---|---|---|---|---|---|---|
| mini-vec2vec | beats | qwen3_8b_paper_gen__llm_rich_v3 | 0 | 5 | 0.505 ± 0.020 | 202.648 ± 7.913 | 2.0 ± 2.0 | 10.5 ± 3.8 | 2.5 ± 0.6 |
| mini-vec2vec | beats | qwen3_8b_paper_mean__llm_rich_v3 | 0 | 5 | 0.481 ± 0.018 | 192.769 ± 7.157 | 2.6 ± 0.7 | 10.9 ± 2.1 | 2.4 ± 1.2 |
| ours | beats | qwen3_8b_paper_mean__llm_rich_v3 | 0 | 5 | 0.481 ± 0.010 | 193.066 ± 3.856 | 2.6 ± 1.3 | 10.2 ± 2.1 | 3.1 ± 1.8 |
| ours | beats | qwen3_8b_paper_gen__llm_rich_v3 | 0 | 5 | 0.510 ± 0.031 | 204.623 ± 12.406 | 2.9 ± 2.2 | 10.3 ± 4.7 | 2.2 ± 1.5 |

## Few pairs (Sec. 4.4)

| method | X | Y | pairs | seeds | FOSCTTM ↓ | mean rank ↓ | zs top-1 % | zs top-5 % | label transfer % |
|---|---|---|---|---|---|---|---|---|---|
| ASIF | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1 | 5 | 0.491 ± 0.016 | 196.863 ± 6.341 | 2.8 ± 1.0 | 11.2 ± 2.2 | 2.2 ± 0.2 |
| ASIF | beats | qwen3_8b_paper_gen__llm_rich_v3 | 2 | 5 | 0.475 ± 0.013 | 190.417 ± 5.280 | 2.8 ± 1.2 | 11.2 ± 2.3 | 3.0 ± 0.7 |
| ASIF | beats | qwen3_8b_paper_gen__llm_rich_v3 | 5 | 5 | 0.461 ± 0.035 | 185.004 ± 13.814 | 2.4 ± 1.5 | 15.0 ± 2.4 | 3.0 ± 0.9 |
| ASIF | beats | qwen3_8b_paper_gen__llm_rich_v3 | 10 | 5 | 0.435 ± 0.025 | 174.522 ± 9.852 | 4.0 ± 2.4 | 19.7 ± 1.7 | 5.0 ± 1.6 |
| ASIF | beats | qwen3_8b_paper_gen__llm_rich_v3 | 20 | 5 | 0.408 ± 0.024 | 163.664 ± 9.706 | 6.6 ± 3.9 | 21.6 ± 3.4 | 8.9 ± 1.1 |
| ASIF | beats | qwen3_8b_paper_gen__llm_rich_v3 | 50 | 5 | 0.335 ± 0.012 | 134.819 ± 4.937 | 10.2 ± 2.8 | 31.7 ± 5.0 | 15.3 ± 2.9 |
| ASIF | beats | qwen3_8b_paper_gen__llm_rich_v3 | 100 | 5 | 0.287 ± 0.008 | 115.364 ± 3.322 | 16.0 ± 3.0 | 37.9 ± 3.9 | 20.2 ± 3.4 |
| ASIF | beats | qwen3_8b_paper_gen__llm_rich_v3 | 200 | 5 | 0.233 ± 0.013 | 94.100 ± 5.230 | 23.0 ± 3.1 | 47.6 ± 2.6 | 26.9 ± 4.2 |
| ASIF | beats | qwen3_8b_paper_gen__llm_rich_v3 | 500 | 5 | 0.170 ± 0.011 | 68.835 ± 4.379 | 39.8 ± 3.0 | 67.0 ± 1.9 | 38.4 ± 3.1 |
| ASIF | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1000 | 5 | 0.137 ± 0.002 | 55.658 ± 0.609 | 50.8 ± 1.2 | 77.2 ± 2.9 | 44.7 ± 1.2 |
| LocalCKA | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1 | 5 | 0.503 ± 0.010 | 201.649 ± 4.067 | 1.9 ± 0.7 | 9.4 ± 1.6 | 1.9 ± 0.5 |
| LocalCKA | beats | qwen3_8b_paper_gen__llm_rich_v3 | 2 | 5 | 0.473 ± 0.017 | 189.653 ± 6.790 | 1.5 ± 0.4 | 9.6 ± 1.6 | 2.7 ± 0.9 |
| LocalCKA | beats | qwen3_8b_paper_gen__llm_rich_v3 | 5 | 5 | 0.454 ± 0.032 | 182.231 ± 12.826 | 1.5 ± 0.7 | 11.1 ± 2.2 | 4.0 ± 1.9 |
| LocalCKA | beats | qwen3_8b_paper_gen__llm_rich_v3 | 10 | 5 | 0.435 ± 0.035 | 174.662 ± 14.152 | 2.0 ± 0.5 | 12.9 ± 1.6 | 4.7 ± 1.1 |
| LocalCKA | beats | qwen3_8b_paper_gen__llm_rich_v3 | 20 | 5 | 0.417 ± 0.032 | 167.514 ± 12.683 | 4.5 ± 2.8 | 16.6 ± 5.1 | 5.4 ± 1.5 |
| LocalCKA | beats | qwen3_8b_paper_gen__llm_rich_v3 | 50 | 5 | 0.352 ± 0.019 | 141.261 ± 7.603 | 9.0 ± 3.5 | 28.0 ± 5.1 | 8.4 ± 3.0 |
| LocalCKA | beats | qwen3_8b_paper_gen__llm_rich_v3 | 100 | 5 | 0.323 ± 0.012 | 129.744 ± 4.938 | 11.8 ± 4.0 | 36.2 ± 4.7 | 9.7 ± 3.1 |
| LocalCKA | beats | qwen3_8b_paper_gen__llm_rich_v3 | 200 | 5 | 0.301 ± 0.020 | 121.201 ± 8.096 | 16.7 ± 2.9 | 43.1 ± 3.7 | 11.4 ± 4.3 |
| LocalCKA | beats | qwen3_8b_paper_gen__llm_rich_v3 | 500 | 5 | 0.281 ± 0.006 | 113.202 ± 2.540 | 18.7 ± 2.0 | 49.6 ± 0.4 | 11.4 ± 1.9 |
| LocalCKA | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1000 | 5 | 0.267 ± 0.003 | 107.699 ± 1.143 | 22.1 ± 1.7 | 50.7 ± 1.2 | 11.9 ± 1.4 |
| linear | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1 | 5 | 0.479 ± 0.040 | 191.953 ± 15.878 | 2.1 ± 1.2 | 11.4 ± 3.0 | 2.3 ± 1.0 |
| linear | beats | qwen3_8b_paper_gen__llm_rich_v3 | 2 | 5 | 0.462 ± 0.035 | 185.501 ± 14.101 | 1.9 ± 1.2 | 11.4 ± 3.6 | 2.8 ± 0.8 |
| linear | beats | qwen3_8b_paper_gen__llm_rich_v3 | 5 | 5 | 0.453 ± 0.036 | 181.684 ± 14.319 | 4.4 ± 1.3 | 16.2 ± 4.0 | 3.0 ± 1.0 |
| linear | beats | qwen3_8b_paper_gen__llm_rich_v3 | 10 | 5 | 0.433 ± 0.043 | 173.679 ± 17.033 | 5.2 ± 2.7 | 20.7 ± 6.8 | 6.9 ± 2.8 |
| linear | beats | qwen3_8b_paper_gen__llm_rich_v3 | 20 | 5 | 0.407 ± 0.038 | 163.411 ± 15.290 | 7.1 ± 4.7 | 26.1 ± 9.8 | 10.0 ± 2.6 |
| linear | beats | qwen3_8b_paper_gen__llm_rich_v3 | 50 | 5 | 0.355 ± 0.015 | 142.558 ± 6.102 | 13.2 ± 3.0 | 36.5 ± 4.2 | 12.4 ± 2.2 |
| linear | beats | qwen3_8b_paper_gen__llm_rich_v3 | 100 | 5 | 0.348 ± 0.007 | 139.868 ± 2.801 | 17.8 ± 4.6 | 41.8 ± 6.0 | 13.4 ± 2.6 |
| linear | beats | qwen3_8b_paper_gen__llm_rich_v3 | 200 | 5 | 0.347 ± 0.008 | 139.403 ± 3.202 | 15.6 ± 1.2 | 40.6 ± 0.9 | 11.4 ± 1.8 |
| linear | beats | qwen3_8b_paper_gen__llm_rich_v3 | 500 | 5 | 0.379 ± 0.009 | 152.375 ± 3.591 | 14.2 ± 1.4 | 37.6 ± 1.5 | 9.7 ± 1.3 |
| linear | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1000 | 5 | 0.376 ± 0.006 | 151.038 ± 2.236 | 13.0 ± 1.9 | 34.7 ± 2.0 | 9.7 ± 1.7 |
| orthogonal | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1 | 5 | 0.473 ± 0.024 | 189.764 ± 9.400 | 2.3 ± 0.6 | 12.7 ± 3.1 | 2.4 ± 0.5 |
| orthogonal | beats | qwen3_8b_paper_gen__llm_rich_v3 | 2 | 5 | 0.460 ± 0.031 | 184.646 ± 12.415 | 1.8 ± 0.6 | 11.3 ± 2.7 | 2.9 ± 1.6 |
| orthogonal | beats | qwen3_8b_paper_gen__llm_rich_v3 | 5 | 5 | 0.451 ± 0.038 | 181.055 ± 15.302 | 3.9 ± 1.6 | 16.6 ± 3.6 | 3.6 ± 1.4 |
| orthogonal | beats | qwen3_8b_paper_gen__llm_rich_v3 | 10 | 5 | 0.424 ± 0.048 | 170.058 ± 19.168 | 4.9 ± 2.7 | 21.3 ± 5.9 | 7.1 ± 1.9 |
| orthogonal | beats | qwen3_8b_paper_gen__llm_rich_v3 | 20 | 5 | 0.390 ± 0.041 | 156.666 ± 16.471 | 8.5 ± 4.0 | 28.3 ± 7.0 | 10.5 ± 1.0 |
| orthogonal | beats | qwen3_8b_paper_gen__llm_rich_v3 | 50 | 5 | 0.319 ± 0.012 | 128.430 ± 4.914 | 15.0 ± 3.8 | 40.9 ± 3.0 | 13.5 ± 0.8 |
| orthogonal | beats | qwen3_8b_paper_gen__llm_rich_v3 | 100 | 5 | 0.281 ± 0.008 | 112.956 ± 3.303 | 21.2 ± 2.9 | 50.7 ± 2.1 | 16.1 ± 1.8 |
| orthogonal | beats | qwen3_8b_paper_gen__llm_rich_v3 | 200 | 5 | 0.248 ± 0.013 | 99.906 ± 5.157 | 27.0 ± 1.9 | 58.7 ± 2.6 | 19.1 ± 1.7 |
| orthogonal | beats | qwen3_8b_paper_gen__llm_rich_v3 | 500 | 5 | 0.211 ± 0.009 | 85.330 ± 3.665 | 38.5 ± 1.9 | 73.7 ± 1.4 | 21.4 ± 1.8 |
| orthogonal | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1000 | 5 | 0.188 ± 0.008 | 76.004 ± 3.308 | 44.9 ± 1.6 | 79.3 ± 2.3 | 24.4 ± 1.7 |
| ours | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1 | 5 | 0.501 ± 0.042 | 200.946 ± 16.596 | 2.0 ± 1.4 | 10.1 ± 5.0 | 2.1 ± 1.1 |
| ours | beats | qwen3_8b_paper_gen__llm_rich_v3 | 2 | 5 | 0.477 ± 0.044 | 191.279 ± 17.488 | 2.2 ± 1.4 | 11.4 ± 4.5 | 3.4 ± 1.7 |
| ours | beats | qwen3_8b_paper_gen__llm_rich_v3 | 5 | 5 | 0.456 ± 0.035 | 183.017 ± 13.869 | 3.6 ± 2.4 | 14.4 ± 4.8 | 2.6 ± 1.8 |
| ours | beats | qwen3_8b_paper_gen__llm_rich_v3 | 10 | 5 | 0.423 ± 0.037 | 169.945 ± 14.623 | 4.8 ± 2.2 | 21.2 ± 3.5 | 4.7 ± 2.5 |
| ours | beats | qwen3_8b_paper_gen__llm_rich_v3 | 20 | 5 | 0.410 ± 0.038 | 164.428 ± 15.071 | 6.9 ± 4.3 | 25.3 ± 7.3 | 6.1 ± 1.6 |
| ours | beats | qwen3_8b_paper_gen__llm_rich_v3 | 50 | 5 | 0.353 ± 0.014 | 141.988 ± 5.586 | 13.4 ± 2.7 | 36.9 ± 6.3 | 9.9 ± 0.7 |
| ours | beats | qwen3_8b_paper_gen__llm_rich_v3 | 100 | 5 | 0.328 ± 0.015 | 131.924 ± 5.884 | 15.9 ± 2.2 | 43.6 ± 4.2 | 11.9 ± 1.5 |
| ours | beats | qwen3_8b_paper_gen__llm_rich_v3 | 200 | 5 | 0.299 ± 0.018 | 120.497 ± 6.998 | 20.0 ± 3.4 | 50.9 ± 4.5 | 12.7 ± 2.6 |
| ours | beats | qwen3_8b_paper_gen__llm_rich_v3 | 500 | 5 | 0.276 ± 0.008 | 111.059 ± 3.319 | 27.1 ± 3.3 | 60.0 ± 3.9 | 16.2 ± 2.8 |
| ours | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1000 | 5 | 0.256 ± 0.009 | 103.314 ± 3.633 | 28.7 ± 1.2 | 63.3 ± 2.4 | 18.1 ± 2.8 |

## Supervised reference (all training pairs)

| method | X | Y | pairs | seeds | FOSCTTM ↓ | mean rank ↓ | zs top-1 % | zs top-5 % | label transfer % |
|---|---|---|---|---|---|---|---|---|---|
| orthogonal | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1600 | 5 | 0.180 ± 0.005 | 72.888 ± 2.011 | 50.4 ± 0.5 | 82.4 ± 0.3 | 25.2 ± 2.1 |
| linear | beats | qwen3_8b_paper_gen__llm_rich_v3 | 1600 | 5 | 0.299 ± 0.002 | 120.414 ± 0.747 | 27.7 ± 0.4 | 56.7 ± 0.5 | 21.6 ± 0.5 |
| orthogonal | beats | qwen3_8b_paper_mean__llm_rich_v3 | 1600 | 5 | 0.260 ± 0.006 | 104.748 ± 2.363 | 30.8 ± 1.6 | 62.8 ± 1.4 | 25.7 ± 0.6 |
| linear | beats | qwen3_8b_paper_mean__llm_rich_v3 | 1600 | 5 | 0.363 ± 0.003 | 145.651 ± 1.147 | 8.7 ± 0.6 | 28.6 ± 0.6 | 13.6 ± 0.6 |

## Geometry vs alignment (Sec. 4.3)

Needs at least 3 encoder pairs with results; have 2.

![few-pair curve](rosetta_esc50_few_pair.png)
