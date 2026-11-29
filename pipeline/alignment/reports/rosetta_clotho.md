# GeoWarP on audio: clotho

Generated 2026-11-29T02:35:36+00:00 by `pipeline/alignment/scripts/rosetta_audio.py report` from `results.jsonl` (mean ± std over seeds).

Training corpus 4884 items (two disjoint halves of 2442), validation 1045 paired items. Zero-shot sets: `clotho_zs_esc50` (2000 clips, 50 classes, chance top-1 2.0%, top-5 10.0%), `clotho_zs_us8k` (8732 clips, 10 classes, chance top-1 10.0%, top-5 50.0%). Audio X: `beats`.

Reference levels: FOSCTTM chance 0.5.

## Geometry (paired validation set, centred)

Paper scores on the clip pairs; the last two columns are our extra diagnostic on the class means (uses labels).

| X | Y | n | CKA | mutual k-NN | TSI | QSI | class-mean CKA | class-mean mutual k-NN |
|---|---|---|---|---|---|---|---|---|
| beats | qwen3_emb_8b_paper__captions | 1045 | 0.382 | 0.121 | 0.575 | 0.549 | nan | nan (k=None) |
| beats | mpnet_paper__captions | 1045 | 0.377 | 0.120 | 0.582 | 0.558 | nan | nan (k=None) |
| beats | qwen3_8b_paper_mean__captions | 1045 | 0.320 | 0.093 | 0.582 | 0.571 | nan | nan (k=None) |

## Unpaired (Sec. 4.1)

| method | X | Y | pairs | seeds | FOSCTTM ↓ | mean rank ↓ | esc50 top-1 % | us8k top-1 % | esc50 top-5 % | us8k top-5 % | label transfer % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mini-vec2vec | beats | mpnet_paper__captions | 0 | 5 | 0.530 ± 0.039 | 554.376 ± 40.515 | 2.3 ± 1.5 | 13.8 ± 5.8 | 9.4 ± 3.4 | 56.8 ± 10.1 | – |
| mini-vec2vec | beats | qwen3_emb_8b_paper__captions | 0 | 5 | 0.531 ± 0.011 | 555.235 ± 11.742 | 2.8 ± 1.7 | 15.7 ± 6.8 | 10.7 ± 3.4 | 56.8 ± 5.4 | – |
| mini-vec2vec | beats | qwen3_8b_paper_mean__captions | 0 | 5 | 0.513 ± 0.030 | 536.506 ± 31.339 | 1.5 ± 0.9 | 7.3 ± 1.3 | 9.5 ± 2.6 | 40.5 ± 2.5 | – |
| ours | beats | qwen3_8b_paper_mean__captions | 0 | 5 | 0.511 ± 0.021 | 533.999 ± 22.283 | 1.9 ± 0.7 | 9.2 ± 2.5 | 11.6 ± 2.7 | 43.9 ± 8.6 | – |
| ours | beats | mpnet_paper__captions | 0 | 5 | 0.525 ± 0.020 | 549.472 ± 21.058 | 2.2 ± 0.8 | 19.9 ± 5.2 | 10.2 ± 1.3 | 63.7 ± 4.6 | – |
| ours | beats | qwen3_emb_8b_paper__captions | 0 | 5 | 0.529 ± 0.011 | 553.609 ± 11.624 | 2.9 ± 0.5 | 20.0 ± 1.9 | 10.9 ± 1.1 | 67.3 ± 2.5 | – |

## Supervised reference (all training pairs)

| method | X | Y | pairs | seeds | FOSCTTM ↓ | mean rank ↓ | esc50 top-1 % | us8k top-1 % | esc50 top-5 % | us8k top-5 % | label transfer % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| orthogonal | beats | qwen3_emb_8b_paper__captions | 4884 | 5 | 0.035 ± 0.000 | 37.480 ± 0.224 | 45.2 ± 0.2 | 53.4 ± 0.1 | 77.1 ± 0.1 | 89.7 ± 0.0 | – |
| linear | beats | qwen3_emb_8b_paper__captions | 4884 | 5 | 0.023 ± 0.000 | 25.526 ± 0.178 | 50.2 ± 0.3 | 59.8 ± 0.2 | 80.4 ± 0.4 | 94.4 ± 0.1 | – |
| orthogonal | beats | mpnet_paper__captions | 4884 | 5 | 0.043 ± 0.000 | 45.815 ± 0.131 | 41.5 ± 0.1 | 49.0 ± 0.1 | 73.7 ± 0.2 | 85.6 ± 0.1 | – |
| linear | beats | mpnet_paper__captions | 4884 | 5 | 0.028 ± 0.000 | 30.250 ± 0.088 | 47.0 ± 0.1 | 52.9 ± 0.1 | 77.3 ± 0.1 | 93.1 ± 0.1 | – |
| orthogonal | beats | qwen3_8b_paper_mean__captions | 4884 | 5 | 0.050 ± 0.000 | 53.026 ± 0.247 | 38.8 ± 0.1 | 45.1 ± 0.1 | 69.7 ± 0.1 | 90.9 ± 0.1 | – |
| linear | beats | qwen3_8b_paper_mean__captions | 4884 | 5 | 0.041 ± 0.000 | 43.661 ± 0.116 | 38.6 ± 0.2 | 44.3 ± 0.1 | 68.2 ± 0.1 | 91.9 ± 0.0 | – |

## Geometry vs alignment (Sec. 4.3)

Spearman ρ between each score and the mean FOSCTTM of GeoWarP over 3 encoder pairs (negative = more shared geometry, better alignment; paper: CKA ρs = −0.90).

| score | ρs | R² (linear) |
|---|---|---|
| cka | 1.00 | 0.98 |
| mutual_knn | 1.00 | 0.97 |
| tsi | -0.50 | 0.44 |
| qsi | -1.00 | 0.95 |

![geometry vs alignment](rosetta_clotho_geometry.png)
