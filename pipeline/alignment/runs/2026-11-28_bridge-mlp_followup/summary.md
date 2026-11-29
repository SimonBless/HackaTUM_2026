# MLP sweep: maps from an audio model into the CLAP space

Own clip found among 3000 clips of unseen individuals (top1), per run and map. Details: results.csv.

| map | dog-bridge | meerkat_perch_v2 | meerkat_birdmae_huge |
|---|---:|---:|---:|
| ridge | 0.493 | 0.639 | 0.726 |
| res_h4096_nce_drop0.3 | 0.666 | 0.824 | 0.898 |
| res_h4096_nce_drop0.3_e150 | 0.652 | 0.814 | 0.900 |
| res_h4096_nce_drop0.3_e300 | 0.666 | 0.819 | 0.899 |
| res_h8192_nce_drop0.3_e150 | 0.644 | 0.806 | 0.901 |
| res_h4096_nce1.0_drop0.3_e150 | 0.677 | 0.833 | 0.915 |
| res_h4096_nce_t0.02_drop0.3_e150 | 0.616 | 0.782 | 0.871 |
| res_h4096_nce_t0.1_drop0.3_e150 | 0.683 | 0.821 | 0.902 |
| res_h4096_nce_drop0.5_e150 | 0.676 | 0.833 | 0.892 |
| res_h4096x2_nce_drop0.3_e150 | 0.654 | 0.813 | 0.885 |
| res_h4096_nceonly_drop0.3_e150 | 0.759 | 0.882 | 0.943 |
