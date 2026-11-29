# MLP sweep: maps from an audio model into the CLAP space

Own clip found among 3000 clips of unseen individuals (top1), per run and map. Details: results.csv.

| map | meerkat_perch_v2 | meerkat_birdmae_huge |
|---|---:|---:|
| ridge | 0.639 | 0.726 |
| mlp2_h1024 | 0.463 | 0.507 |
| mlp2_h2048 | 0.527 | 0.564 |
| mlp2_h4096 | 0.563 | 0.609 |
| mlp2_h2048_drop0.3 | 0.488 | 0.531 |
| mlp2_h2048_wd0.1 | 0.520 | 0.546 |
| mlp2_h2048_mse | 0.644 | 0.736 |
| mlp2_h2048_nce | 0.700 | 0.748 |
| mlp2_h4096_nce | 0.731 | 0.785 |
| mlp2_h4096_nce_drop0.3 | 0.718 | 0.766 |
| mlp3_h2048x2 | 0.625 | 0.602 |
| mlp3_h2048x2_nce | 0.739 | 0.829 |
| res_h2048 | 0.697 | 0.803 |
| res_h2048_nce | 0.805 | 0.889 |
| res_h4096_nce_drop0.3 | 0.829 | 0.893 |
