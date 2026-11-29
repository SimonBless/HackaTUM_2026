# MLP sweep: maps from an audio model into the CLAP space

Own clip found among 3000 clips of unseen individuals (top1), per run and map. Details: results.csv.

| map | dog-bridge |
|---|---:|
| ridge | 0.493 |
| mlp2_h1024 | 0.398 |
| mlp2_h2048 | 0.457 |
| mlp2_h4096 | 0.504 |
| mlp2_h2048_drop0.3 | 0.427 |
| mlp2_h2048_wd0.1 | 0.451 |
| mlp2_h2048_mse | 0.567 |
| mlp2_h2048_nce | 0.590 |
| mlp2_h4096_nce | 0.620 |
| mlp2_h4096_nce_drop0.3 | 0.617 |
| mlp3_h2048x2 | 0.534 |
| mlp3_h2048x2_nce | 0.607 |
| res_h2048 | 0.575 |
| res_h2048_nce | 0.647 |
| res_h4096_nce_drop0.3 | 0.666 |
