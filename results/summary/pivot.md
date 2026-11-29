# Bridge methods: CLAP zero-shot vs pivot vs pseudo_procrustes

ESC-50: larger_clap_general was likely trained on data that includes ESC-50 (LAION-Audio-630K);
its ESC-50 zero-shot is contaminated and is not evidence for the method.
## Tables

## Best variant per encoder (acc / top-3 / max p over both nulls / seeds)

| dataset | text set | chance | CLAP zs (raw) | CLAP zs (centred) | audio | best pivot | best pseudo |
|---|---|---|---|---|---|---|---|
| animal_mix | combined_v1 | 0.012 | 0.161 / 0.265 / p0.020 | 0.145 / 0.254 / p0.020 | animal2vec@L24 | 0.099 / 0.208 / p0.048 / 1s `pivot[c,+qwenT]` | 0.130 / 0.215 / p0.048 / 1s `pseudo->qwen4bT[pca64,c,wx]` |
| animal_mix | combined_v1 | 0.012 | 0.161 / 0.265 / p0.020 | 0.145 / 0.254 / p0.020 | aves_bio@L12 | 0.117 / 0.225 / p0.048 / 1s `pivot[c,+qwenT]` | 0.147 / 0.226 / p0.048 / 1s `pseudo->clapT[pca64,c,wx]` |
| animal_mix | combined_v1 | 0.012 | 0.161 / 0.265 / p0.020 | 0.145 / 0.254 / p0.020 | aves_bio@L3 | 0.139 / 0.247 / p0.048 / 1s `pivot[c,+qwenT]` | 0.141 / 0.222 / p0.048 / 1s `pseudo->qwen4bT[pca64,c,wx]` |
| animal_mix | combined_v1 | 0.012 | 0.161 / 0.265 / p0.020 | 0.145 / 0.254 / p0.020 | beats@L12 | 0.147 / 0.251 / p0.048 / 1s `pivot[c,+qwenT]` | 0.149 / 0.234 / p0.048 / 1s `pseudo->clapT[pca64,c,wx]` |
| animal_mix | combined_v1 | 0.012 | 0.161 / 0.265 / p0.020 | 0.145 / 0.254 / p0.020 | birdmae_large@L24 | 0.153 / 0.267 / p0.048 / 1s `pivot` | 0.154 / 0.230 / p0.048 / 1s `pseudo->qwen4bT[pca64,c,wx]` |
| animal_mix | descriptions_v1 | 0.012 | 0.165 / 0.256 / p0.020 | 0.161 / 0.278 / p0.020 | animal2vec@L24 | 0.104 / 0.225 / p0.048 / 1s `pivot[c,+qwenT]` | 0.152 / 0.233 / p0.048 / 1s `pseudo->qwen4bT[pca64,c,wx]` |
| animal_mix | descriptions_v1 | 0.012 | 0.165 / 0.256 / p0.020 | 0.161 / 0.278 / p0.020 | aves_bio@L12 | 0.123 / 0.240 / p0.048 / 1s `pivot[c]` | 0.176 / 0.263 / p0.020 / 3s `pseudo->clapT[pca64,c,wx]` |
| animal_mix | descriptions_v1 | 0.012 | 0.165 / 0.256 / p0.020 | 0.161 / 0.278 / p0.020 | aves_bio@L3 | 0.140 / 0.264 / p0.048 / 1s `pivot[c]` | 0.186 / 0.284 / p0.020 / 3s `pseudo->qwen4bT[pca64,c,wx]` |
| animal_mix | descriptions_v1 | 0.012 | 0.165 / 0.256 / p0.020 | 0.161 / 0.278 / p0.020 | beats@L12 | 0.149 / 0.267 / p0.048 / 1s `pivot[c,+qwenT]` | 0.192 / 0.299 / p0.020 / 3s `pseudo->qwen4bT` |
| animal_mix | descriptions_v1 | 0.012 | 0.165 / 0.256 / p0.020 | 0.161 / 0.278 / p0.020 | birdmae_large@L24 | 0.158 / 0.259 / p0.048 / 1s `pivot` | 0.187 / 0.297 / p0.020 / 3s `pseudo->clapT[pca64,c,wx]` |
| meerkat | acoustic_v2 | 0.143 | 0.154 / 0.443 / p0.353 | 0.162 / 0.489 / p0.314 | animal2vec@L24 | 0.174 / 0.441 / p0.196 / 3s `pivot` | 0.188 / 0.497 / p0.039 / 3s `pseudo->qwen4bT[pca64,c,wx]` |
| meerkat | acoustic_v2 | 0.143 | 0.154 / 0.443 / p0.353 | 0.162 / 0.489 / p0.314 | aves_bio@L12 | 0.171 / 0.500 / p0.235 / 3s `pivot[c,+qwenT]` | 0.226 / 0.562 / p0.020 / 3s `pseudo->qwen4bT` |
| meerkat | acoustic_v2 | 0.143 | 0.154 / 0.443 / p0.353 | 0.162 / 0.489 / p0.314 | aves_bio@L3 | 0.165 / 0.488 / p0.255 / 3s `pivot[c,+qwenT]` | 0.211 / 0.546 / p0.039 / 3s `pseudo->qwen4bT` |
| meerkat | acoustic_v2 | 0.143 | 0.154 / 0.443 / p0.353 | 0.162 / 0.489 / p0.314 | beats@L12 | 0.169 / 0.492 / p0.176 / 3s `pivot[c,+qwenT]` | 0.216 / 0.537 / p0.059 / 3s `pseudo->qwen4bT` |
| meerkat | acoustic_v2 | 0.143 | 0.154 / 0.443 / p0.353 | 0.162 / 0.489 / p0.314 | birdmae_base@L12 | 0.181 / 0.492 / p0.157 / 3s `pivot[c,+qwenT]` | 0.214 / 0.523 / p0.098 / 3s `pseudo->qwen4bT` |
| meerkat | acoustic_v2 | 0.143 | 0.154 / 0.443 / p0.353 | 0.162 / 0.489 / p0.314 | birdmae_large@L24 | 0.179 / 0.474 / p0.137 / 3s `pivot[c,pca64,wx]` | 0.225 / 0.510 / p0.020 / 3s `pseudo->qwen4bT[c,st2]` |
| meerkat | combined_v1 | 0.143 | 0.187 / 0.495 / p0.098 | 0.176 / 0.486 / p0.176 | animal2vec@L24 | 0.197 / 0.506 / p0.020 / 3s `pivot[c,+qwenT]` | 0.188 / 0.478 / p0.039 / 3s `pseudo->qwen4bT[pca64,c,wx]` |
| meerkat | combined_v1 | 0.143 | 0.187 / 0.495 / p0.098 | 0.176 / 0.486 / p0.176 | aves_bio@L12 | 0.200 / 0.497 / p0.039 / 3s `pivot[c,+qwenT]` | 0.218 / 0.522 / p0.039 / 3s `pseudo->clapT[c]` |
| meerkat | combined_v1 | 0.143 | 0.187 / 0.495 / p0.098 | 0.176 / 0.486 / p0.176 | aves_bio@L3 | 0.202 / 0.499 / p0.020 / 3s `pivot[c,+qwenT]` | 0.209 / 0.519 / p0.020 / 3s `pseudo->clapT[c]` |
| meerkat | combined_v1 | 0.143 | 0.187 / 0.495 / p0.098 | 0.176 / 0.486 / p0.176 | beats@L12 | 0.202 / 0.510 / p0.039 / 3s `pivot[c,+qwenT]` | 0.192 / 0.470 / p0.059 / 3s `pseudo->clapT[c]` |
| meerkat | combined_v1 | 0.143 | 0.187 / 0.495 / p0.098 | 0.176 / 0.486 / p0.176 | birdmae_base@L12 | 0.202 / 0.495 / p0.039 / 3s `pivot[c]` | 0.186 / 0.489 / p0.190 / 1s `pseudo->qwen4bT` |
| meerkat | combined_v1 | 0.143 | 0.187 / 0.495 / p0.098 | 0.176 / 0.486 / p0.176 | birdmae_large@L24 | 0.199 / 0.504 / p0.039 / 3s `pivot[c,pca64,wx]` | 0.189 / 0.473 / p0.059 / 3s `pseudo->qwen4bT[pca64,c,wx]` |
| meerkat | descriptions_v1 | 0.143 | 0.178 / 0.490 / p0.137 | 0.180 / 0.526 / p0.137 | animal2vec@L24 | 0.190 / 0.558 / p0.048 / 1s `pivot[c,pca64,wx]` | 0.217 / 0.557 / p0.020 / 3s `pseudo->qwen4bT[c]` |
| meerkat | descriptions_v1 | 0.143 | 0.178 / 0.490 / p0.137 | 0.180 / 0.526 / p0.137 | aves_bio@L12 | 0.220 / 0.557 / p0.039 / 3s `pivot[c,+qwenT]` | 0.235 / 0.623 / p0.020 / 3s `pseudo->clapT[c]` |
| meerkat | descriptions_v1 | 0.143 | 0.178 / 0.490 / p0.137 | 0.180 / 0.526 / p0.137 | aves_bio@L3 | 0.199 / 0.559 / p0.059 / 3s `pivot[c,+qwenT]` | 0.218 / 0.529 / p0.020 / 3s `pseudo->qwen4bT[pca64,c,wx]` |
| meerkat | descriptions_v1 | 0.143 | 0.178 / 0.490 / p0.137 | 0.180 / 0.526 / p0.137 | beats@L12 | 0.203 / 0.571 / p0.059 / 3s `pivot[c,pca64,wx]` | 0.247 / 0.608 / p0.020 / 3s `pseudo->qwen4bT[c]` |
| meerkat | descriptions_v1 | 0.143 | 0.178 / 0.490 / p0.137 | 0.180 / 0.526 / p0.137 | birdmae_base@L12 | 0.201 / 0.554 / p0.078 / 3s `pivot[c,+qwenT]` | 0.255 / 0.604 / p0.020 / 3s `pseudo->clapT[c]` |
| meerkat | descriptions_v1 | 0.143 | 0.178 / 0.490 / p0.137 | 0.180 / 0.526 / p0.137 | birdmae_large@L24 | 0.208 / 0.551 / p0.059 / 3s `pivot[c,+qwenT]` | 0.248 / 0.597 / p0.020 / 3s `pseudo->qwen4bT[c]` |
| watkins | combined_v1 | 0.032 | 0.126 / 0.240 / p0.020 | 0.127 / 0.263 / p0.020 | animal2vec@L24 | 0.140 / 0.288 / p0.020 / 3s `pivot[c,+qwenT]` | 0.137 / 0.241 / p0.020 / 3s `pseudo->qwen4bT` |
| watkins | combined_v1 | 0.032 | 0.126 / 0.240 / p0.020 | 0.127 / 0.263 / p0.020 | aves_bio@L12 | 0.158 / 0.290 / p0.020 / 3s `pivot[c,+qwenT]` | 0.125 / 0.238 / p0.048 / 1s `pseudo->clapT[pca64,c,wx]` |
| watkins | combined_v1 | 0.032 | 0.126 / 0.240 / p0.020 | 0.127 / 0.263 / p0.020 | aves_bio@L3 | 0.169 / 0.304 / p0.020 / 3s `pivot[c,+qwenT]` | 0.136 / 0.211 / p0.020 / 3s `pseudo->qwen4bT` |
| watkins | combined_v1 | 0.032 | 0.126 / 0.240 / p0.020 | 0.127 / 0.263 / p0.020 | beats@L12 | 0.157 / 0.311 / p0.020 / 3s `pivot[c,+qwenT]` | 0.148 / 0.265 / p0.020 / 3s `pseudo->qwen4bT` |
| watkins | combined_v1 | 0.032 | 0.126 / 0.240 / p0.020 | 0.127 / 0.263 / p0.020 | birdmae_large@L24 | 0.150 / 0.304 / p0.020 / 3s `pivot[c,+qwenT]` | 0.140 / 0.231 / p0.020 / 3s `pseudo->qwen4bT` |
| watkins | descriptions_v1 | 0.032 | 0.112 / 0.237 / p0.020 | 0.121 / 0.282 / p0.020 | animal2vec@L24 | 0.142 / 0.304 / p0.020 / 3s `pivot[c,+qwenT]` | 0.156 / 0.232 / p0.020 / 3s `pseudo->qwen4bT` |
| watkins | descriptions_v1 | 0.032 | 0.112 / 0.237 / p0.020 | 0.121 / 0.282 / p0.020 | aves_bio@L12 | 0.156 / 0.317 / p0.020 / 3s `pivot[c,+qwenT]` | 0.178 / 0.316 / p0.020 / 3s `pseudo->qwen4bT[c]` |
| watkins | descriptions_v1 | 0.032 | 0.112 / 0.237 / p0.020 | 0.121 / 0.282 / p0.020 | aves_bio@L3 | 0.165 / 0.327 / p0.020 / 3s `pivot[c,+qwenT]` | 0.191 / 0.327 / p0.020 / 3s `pseudo->clapT[pca64,c,wx]` |
| watkins | descriptions_v1 | 0.032 | 0.112 / 0.237 / p0.020 | 0.121 / 0.282 / p0.020 | beats@L12 | 0.169 / 0.326 / p0.020 / 3s `pivot[c,+qwenT]` | 0.200 / 0.323 / p0.020 / 3s `pseudo->qwen4bT` |
| watkins | descriptions_v1 | 0.032 | 0.112 / 0.237 / p0.020 | 0.121 / 0.282 / p0.020 | birdmae_large@L24 | 0.165 / 0.320 / p0.020 / 3s `pivot[c,+qwenT]` | 0.173 / 0.284 / p0.020 / 3s `pseudo->qwen4bT` |
| zebra_finch | acoustic_v2 | 0.091 | 0.128 / 0.414 / p0.373 | 0.233 / 0.578 / p0.020 | animal2vec@L24 | 0.379 / 0.710 / p0.020 / 3s `pivot[c,+qwenT]` | 0.271 / 0.592 / p0.020 / 3s `pseudo->clapT[pca64,c,wx]` |
| zebra_finch | acoustic_v2 | 0.091 | 0.128 / 0.414 / p0.373 | 0.233 / 0.578 / p0.020 | aves_bio@L12 | 0.274 / 0.655 / p0.020 / 3s `pivot[c,pca64,wx]` | 0.304 / 0.691 / p0.020 / 3s `pseudo->clapT[c]` |
| zebra_finch | acoustic_v2 | 0.091 | 0.128 / 0.414 / p0.373 | 0.233 / 0.578 / p0.020 | aves_bio@L3 | 0.295 / 0.662 / p0.020 / 3s `pivot[c,pca64,wx]` | 0.346 / 0.757 / p0.020 / 3s `pseudo->clapT[c]` |
| zebra_finch | acoustic_v2 | 0.091 | 0.128 / 0.414 / p0.373 | 0.233 / 0.578 / p0.020 | beats@L12 | 0.325 / 0.659 / p0.020 / 3s `pivot[c,pca64,wx]` | 0.312 / 0.619 / p0.020 / 3s `pseudo->clapT[pca64,c,wx]` |
| zebra_finch | acoustic_v2 | 0.091 | 0.128 / 0.414 / p0.373 | 0.233 / 0.578 / p0.020 | birdmae_base@L12 | 0.283 / 0.637 / p0.020 / 3s `pivot[c,pca64,wx]` | 0.289 / 0.574 / p0.020 / 3s `pseudo->clapT[pca64,c,wx]` |
| zebra_finch | acoustic_v2 | 0.091 | 0.128 / 0.414 / p0.373 | 0.233 / 0.578 / p0.020 | birdmae_large@L24 | 0.288 / 0.651 / p0.020 / 3s `pivot[c,pca64,wx]` | 0.293 / 0.587 / p0.020 / 3s `pseudo->clapT[pca64,c,wx]` |
| zebra_finch | combined_v1 | 0.091 | 0.119 / 0.309 / p0.255 | 0.097 / 0.303 / p0.412 | animal2vec@L24 | 0.155 / 0.372 / p0.078 / 3s `pivot[c,+qwenT]` | 0.143 / 0.385 / p0.098 / 3s `pseudo->qwen4bT` |
| zebra_finch | combined_v1 | 0.091 | 0.119 / 0.309 / p0.255 | 0.097 / 0.303 / p0.412 | aves_bio@L12 | 0.150 / 0.374 / p0.098 / 3s `pivot[c,+qwenT]` | 0.107 / 0.352 / p0.429 / 1s `pseudo->qwen4bT` |
| zebra_finch | combined_v1 | 0.091 | 0.119 / 0.309 / p0.255 | 0.097 / 0.303 / p0.412 | aves_bio@L3 | 0.151 / 0.355 / p0.118 / 3s `pivot[c,pca64,wx]` | 0.123 / 0.449 / p0.275 / 3s `pseudo->qwen4bT` |
| zebra_finch | combined_v1 | 0.091 | 0.119 / 0.309 / p0.255 | 0.097 / 0.303 / p0.412 | beats@L12 | 0.167 / 0.415 / p0.118 / 3s `pivot[c,+qwenT]` | 0.126 / 0.399 / p0.294 / 3s `pseudo->qwen4bT` |
| zebra_finch | combined_v1 | 0.091 | 0.119 / 0.309 / p0.255 | 0.097 / 0.303 / p0.412 | birdmae_base@L12 | 0.156 / 0.355 / p0.098 / 3s `pivot[c,pca64,wx]` | 0.170 / 0.440 / p0.059 / 3s `pseudo->qwen4bT` |
| zebra_finch | combined_v1 | 0.091 | 0.119 / 0.309 / p0.255 | 0.097 / 0.303 / p0.412 | birdmae_large@L24 | 0.144 / 0.332 / p0.137 / 3s `pivot[c,pca64,wx]` | 0.177 / 0.429 / p0.059 / 3s `pseudo->qwen4bT` |
| zebra_finch | descriptions_v1 | 0.091 | 0.119 / 0.305 / p0.333 | 0.176 / 0.441 / p0.039 | animal2vec@L24 | 0.250 / 0.570 / p0.039 / 3s `pivot[c,+qwenT]` | 0.248 / 0.535 / p0.020 / 3s `pseudo->clapT[c]` |
| zebra_finch | descriptions_v1 | 0.091 | 0.119 / 0.305 / p0.333 | 0.176 / 0.441 / p0.039 | aves_bio@L12 | 0.243 / 0.547 / p0.039 / 3s `pivot[c,+qwenT]` | 0.238 / 0.521 / p0.020 / 3s `pseudo->clapT[c]` |
| zebra_finch | descriptions_v1 | 0.091 | 0.119 / 0.305 / p0.333 | 0.176 / 0.441 / p0.039 | aves_bio@L3 | 0.249 / 0.521 / p0.039 / 3s `pivot[c,pca64,wx]` | 0.259 / 0.548 / p0.020 / 3s `pseudo->clapT[c]` |
| zebra_finch | descriptions_v1 | 0.091 | 0.119 / 0.305 / p0.333 | 0.176 / 0.441 / p0.039 | beats@L12 | 0.255 / 0.575 / p0.039 / 3s `pivot[c,+qwenT]` | 0.204 / 0.481 / p0.020 / 3s `pseudo->clapT[pca64,c,wx]` |
| zebra_finch | descriptions_v1 | 0.091 | 0.119 / 0.305 / p0.333 | 0.176 / 0.441 / p0.039 | birdmae_base@L12 | 0.234 / 0.487 / p0.095 / 1s `pivot[c,pca64,wx]` | 0.226 / 0.517 / p0.039 / 3s `pseudo->clapT[c]` |
| zebra_finch | descriptions_v1 | 0.091 | 0.119 / 0.305 / p0.333 | 0.176 / 0.441 / p0.039 | birdmae_large@L24 | 0.233 / 0.493 / p0.039 / 3s `pivot[c,pca64,wx]` | 0.220 / 0.515 / p0.039 / 3s `pseudo->clapT[c]` |

## Label-free selection among bridge variants (seed-0 screen; per dataset x text set)

rho = Spearman(objective oriented so that higher = better, accuracy) over all pivot/pseudo variants x encoders; `pick` = accuracy of the variant the objective ranks first (best / median in brackets).

| dataset | text set | n | best / median acc | mean_nn rho (pick) | mutual_knn rho (pick) | ot_cost rho (pick) | gw_cost rho (pick) | group_entropy rho (pick) |
|---|---|---|---|---|---|---|---|---|
| animal_mix | combined_v1 | 49 | 0.154 / 0.124 | -0.34 (0.124) | +0.32 (0.147) | +0.21 (0.118) | +0.30 (0.153) | +0.19 (0.149) |
| animal_mix | descriptions_v1 | 50 | 0.192 / 0.152 | -0.08 (0.153) | +0.33 (0.175) | +0.13 (0.158) | +0.36 (0.151) | +0.11 (0.145) |
| meerkat | acoustic_v2 | 60 | 0.226 / 0.173 | +0.49 (0.214) | -0.33 (0.163) | +0.55 (0.177) | +0.58 (0.161) | +0.02 (0.170) |
| meerkat | combined_v1 | 60 | 0.218 / 0.189 | +0.08 (0.179) | +0.38 (0.199) | +0.05 (0.179) | -0.57 (0.165) | -0.30 (0.190) |
| meerkat | descriptions_v1 | 60 | 0.255 / 0.199 | -0.07 (0.248) | +0.28 (0.195) | +0.12 (0.209) | +0.32 (0.168) | +0.62 (0.194) |
| watkins | combined_v1 | 50 | 0.169 / 0.125 | -0.54 (0.098) | -0.00 (0.125) | -0.48 (0.125) | -0.49 (0.122) | +0.06 (0.121) |
| watkins | descriptions_v1 | 50 | 0.200 / 0.156 | -0.04 (0.103) | +0.43 (0.166) | +0.06 (0.103) | +0.13 (0.108) | +0.27 (0.140) |
| zebra_finch | acoustic_v2 | 60 | 0.348 / 0.263 | -0.34 (0.207) | +0.63 (0.293) | -0.05 (0.240) | +0.17 (0.293) | +0.55 (0.271) |
| zebra_finch | combined_v1 | 60 | 0.177 / 0.114 | -0.04 (0.062) | +0.14 (0.121) | -0.37 (0.099) | -0.40 (0.134) | -0.51 (0.078) |
| zebra_finch | descriptions_v1 | 62 | 0.266 / 0.205 | -0.25 (0.145) | +0.26 (0.197) | -0.12 (0.198) | -0.33 (0.209) | +0.42 (0.193) |
| mean rho | | | | -0.11 | +0.24 | +0.01 | +0.01 | +0.14 |

## All variants

### animal_mix / combined_v1 (species, chance 0.012, CLAP zero-shot best 0.161)

| audio | variant | acc | top-3 | p_rot | p_shuf | seeds | nulls | pseudo-label acc |
|---|---|---|---|---|---|---|---|---|
| animal2vec@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.130 | 0.215 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| animal2vec@L24 | pseudo->clapT[pca64,c,wx] | 0.122 | 0.196 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| animal2vec@L24 | pseudo->qwen4bT[c] | 0.117 | 0.195 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| animal2vec@L24 | pseudo->clapT[c] | 0.112 | 0.178 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| animal2vec@L24 | pseudo->qwen4bT[c,st2] | 0.108 | 0.180 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| animal2vec@L24 | pseudo->qwen4bT | 0.107 | 0.172 | 0.048 | 0.048 | 1 | 20 | 0.237 |
| animal2vec@L24 | pivot[c,+qwenT] | 0.099 | 0.208 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot | 0.086 | 0.197 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot[c] | 0.084 | 0.200 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot[c,pca64,wx] | 0.070 | 0.151 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pseudo->clapT[pca64,c,wx] | 0.147 | 0.226 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| aves_bio@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.140 | 0.223 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| aves_bio@L12 | pseudo->qwen4bT[c] | 0.120 | 0.201 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| aves_bio@L12 | pseudo->qwen4bT | 0.117 | 0.189 | 0.048 | 0.048 | 1 | 20 | 0.237 |
| aves_bio@L12 | pivot[c,+qwenT] | 0.117 | 0.225 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pseudo->clapT[c] | 0.117 | 0.201 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| aves_bio@L12 | pivot | 0.111 | 0.223 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pseudo->qwen4bT[c,st2] | 0.105 | 0.184 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| aves_bio@L12 | pivot[c] | 0.101 | 0.220 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot[c,pca64,wx] | 0.069 | 0.181 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT[pca64,c,wx] | 0.141 | 0.222 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| aves_bio@L3 | pivot[c,+qwenT] | 0.139 | 0.247 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->clapT[c] | 0.134 | 0.210 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| aves_bio@L3 | pseudo->qwen4bT[c] | 0.130 | 0.217 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| aves_bio@L3 | pivot | 0.128 | 0.247 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT | 0.120 | 0.198 | 0.048 | 0.048 | 1 | 20 | 0.237 |
| aves_bio@L3 | pseudo->qwen4bT[c,st2] | 0.118 | 0.200 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| aves_bio@L3 | pivot[c] | 0.116 | 0.235 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pivot[c,pca64,wx] | 0.071 | 0.183 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->clapT[pca64,c,wx] | 0.149 | 0.234 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| beats@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.149 | 0.233 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| beats@L12 | pivot[c,+qwenT] | 0.147 | 0.251 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->qwen4bT[c] | 0.146 | 0.253 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| beats@L12 | pivot | 0.146 | 0.255 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->clapT[c] | 0.134 | 0.241 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| beats@L12 | pseudo->qwen4bT | 0.128 | 0.209 | 0.048 | 0.048 | 1 | 20 | 0.237 |
| beats@L12 | pivot[c] | 0.126 | 0.249 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->qwen4bT[c,st2] | 0.110 | 0.216 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| beats@L12 | pivot[c,pca64,wx] | 0.080 | 0.195 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.154 | 0.230 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| birdmae_large@L24 | pivot | 0.153 | 0.267 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->clapT[pca64,c,wx] | 0.151 | 0.226 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| birdmae_large@L24 | pivot[c,+qwenT] | 0.149 | 0.255 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT[c] | 0.137 | 0.231 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| birdmae_large@L24 | pseudo->clapT[c] | 0.134 | 0.227 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| birdmae_large@L24 | pseudo->qwen4bT | 0.133 | 0.219 | 0.048 | 0.048 | 1 | 20 | 0.237 |
| birdmae_large@L24 | pivot[c] | 0.129 | 0.253 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT[c,st2] | 0.124 | 0.212 | 0.048 | 0.048 | 1 | 20 | 0.268 |
| birdmae_large@L24 | pivot[c,pca64,wx] | 0.092 | 0.206 | 0.048 | 0.048 | 1 | 20 |  |
| larger_clap_general@L5 | zs | 0.161 | 0.265 | 0.020 | 0.020 | 3 | 50 |  |
| larger_clap_general@L5 | zs[c] | 0.145 | 0.254 | 0.020 | 0.020 | 3 | 50 |  |

### animal_mix / descriptions_v1 (species, chance 0.012, CLAP zero-shot best 0.165)

| audio | variant | acc | top-3 | p_rot | p_shuf | seeds | nulls | pseudo-label acc |
|---|---|---|---|---|---|---|---|---|
| animal2vec@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.152 | 0.233 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| animal2vec@L24 | pseudo->clapT[pca64,c,wx] | 0.145 | 0.230 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| animal2vec@L24 | pseudo->qwen4bT[c] | 0.143 | 0.220 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| animal2vec@L24 | pseudo->qwen4bT | 0.138 | 0.211 | 0.048 | 0.048 | 1 | 20 | 0.273 |
| animal2vec@L24 | pseudo->clapT[c] | 0.129 | 0.215 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| animal2vec@L24 | pseudo->qwen4bT[c,st2] | 0.116 | 0.181 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| animal2vec@L24 | pivot[c,+qwenT] | 0.104 | 0.225 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot[c] | 0.102 | 0.220 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot | 0.094 | 0.195 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot[c,pca64,wx] | 0.068 | 0.171 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pseudo->clapT[pca64,c,wx] | 0.176 * | 0.263 | 0.020 | 0.020 | 3 | 50 | 0.287 |
| aves_bio@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.175 * | 0.276 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| aves_bio@L12 | pseudo->qwen4bT[c] | 0.173 * | 0.274 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| aves_bio@L12 | pseudo->qwen4bT | 0.163 | 0.253 | 0.048 | 0.048 | 1 | 20 | 0.273 |
| aves_bio@L12 | pseudo->clapT[c] | 0.162 | 0.267 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| aves_bio@L12 | pseudo->qwen4bT[c,st2] | 0.151 | 0.244 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| aves_bio@L12 | pivot[c] | 0.123 | 0.240 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot | 0.120 | 0.222 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot[c,+qwenT] | 0.115 | 0.248 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot[c,pca64,wx] | 0.086 | 0.192 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT[pca64,c,wx] | 0.186 * | 0.284 | 0.020 | 0.020 | 3 | 50 | 0.287 |
| aves_bio@L3 | pseudo->qwen4bT[c] | 0.173 * | 0.277 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| aves_bio@L3 | pseudo->clapT[pca64,c,wx] | 0.172 * | 0.266 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| aves_bio@L3 | pseudo->qwen4bT | 0.170 * | 0.261 | 0.048 | 0.048 | 1 | 20 | 0.273 |
| aves_bio@L3 | pseudo->clapT[c] | 0.163 | 0.275 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| aves_bio@L3 | pseudo->qwen4bT[c,st2] | 0.163 | 0.249 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| aves_bio@L3 | pivot[c] | 0.140 | 0.264 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pivot[c,+qwenT] | 0.140 | 0.266 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pivot | 0.139 | 0.239 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pivot[c,pca64,wx] | 0.088 | 0.204 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->qwen4bT | 0.192 * | 0.299 | 0.020 | 0.020 | 3 | 50 | 0.273 |
| beats@L12 | pseudo->qwen4bT[c] | 0.186 * | 0.290 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| beats@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.176 * | 0.267 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| beats@L12 | pseudo->qwen4bT[c,st2] | 0.170 * | 0.282 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| beats@L12 | pseudo->clapT[pca64,c,wx] | 0.169 * | 0.269 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| beats@L12 | pseudo->clapT[c] | 0.156 | 0.260 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| beats@L12 | pivot[c,+qwenT] | 0.149 | 0.267 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pivot[c] | 0.148 | 0.265 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pivot | 0.145 | 0.250 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pivot[c,pca64,wx] | 0.092 | 0.212 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->clapT[pca64,c,wx] | 0.187 * | 0.297 | 0.020 | 0.020 | 3 | 50 | 0.287 |
| birdmae_large@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.186 * | 0.286 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| birdmae_large@L24 | pseudo->qwen4bT | 0.184 * | 0.274 | 0.048 | 0.048 | 1 | 20 | 0.273 |
| birdmae_large@L24 | pseudo->qwen4bT[c] | 0.174 * | 0.267 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| birdmae_large@L24 | pseudo->clapT[c] | 0.158 | 0.268 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| birdmae_large@L24 | pivot | 0.158 | 0.259 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pivot[c,+qwenT] | 0.153 | 0.279 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT[c,st2] | 0.153 | 0.234 | 0.048 | 0.048 | 1 | 20 | 0.287 |
| birdmae_large@L24 | pivot[c] | 0.151 | 0.275 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pivot[c,pca64,wx] | 0.105 | 0.225 | 0.048 | 0.048 | 1 | 20 |  |
| larger_clap_general@L5 | zs | 0.165 | 0.256 | 0.020 | 0.020 | 3 | 50 |  |
| larger_clap_general@L5 | zs[c] | 0.161 | 0.278 | 0.020 | 0.020 | 3 | 50 |  |

### meerkat / acoustic_v2 (call_type, chance 0.143, CLAP zero-shot best 0.162)

| audio | variant | acc | top-3 | p_rot | p_shuf | seeds | nulls | pseudo-label acc |
|---|---|---|---|---|---|---|---|---|
| animal2vec@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.188 * | 0.497 | 0.039 | 0.039 | 3 | 50 | 0.166 |
| animal2vec@L24 | pivot | 0.174 * | 0.441 | 0.078 | 0.196 | 3 | 50 |  |
| animal2vec@L24 | pseudo->qwen4bT[c] | 0.174 * | 0.474 | 0.048 | 0.048 | 1 | 20 | 0.166 |
| animal2vec@L24 | pivot[c,+qwenT] | 0.171 * | 0.496 | 0.048 | 0.190 | 1 | 20 |  |
| animal2vec@L24 | pseudo->clapT[c] | 0.164 * | 0.468 | 0.143 | 0.143 | 1 | 20 | 0.166 |
| animal2vec@L24 | pseudo->clapT[pca64,c,wx] | 0.163 * | 0.487 | 0.095 | 0.190 | 1 | 20 | 0.166 |
| animal2vec@L24 | pseudo->qwen4bT[c,st2] | 0.161 | 0.467 | 0.048 | 0.286 | 1 | 20 | 0.166 |
| animal2vec@L24 | pivot[c] | 0.160 | 0.477 | 0.238 | 0.238 | 1 | 20 |  |
| animal2vec@L24 | pseudo->qwen4bT | 0.157 | 0.473 | 0.095 | 0.333 | 1 | 20 | 0.250 |
| animal2vec@L24 | pivot[c,pca64,wx] | 0.153 | 0.470 | 0.286 | 0.286 | 1 | 20 |  |
| aves_bio@L12 | pseudo->qwen4bT | 0.226 * | 0.562 | 0.020 | 0.020 | 3 | 50 | 0.250 |
| aves_bio@L12 | pseudo->qwen4bT[c,st2] | 0.203 * | 0.532 | 0.048 | 0.048 | 1 | 20 | 0.166 |
| aves_bio@L12 | pseudo->qwen4bT[c] | 0.192 * | 0.524 | 0.048 | 0.095 | 1 | 20 | 0.166 |
| aves_bio@L12 | pseudo->clapT[c] | 0.186 * | 0.520 | 0.143 | 0.048 | 1 | 20 | 0.166 |
| aves_bio@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.178 * | 0.474 | 0.048 | 0.048 | 1 | 20 | 0.166 |
| aves_bio@L12 | pivot[c,+qwenT] | 0.171 * | 0.500 | 0.157 | 0.235 | 3 | 50 |  |
| aves_bio@L12 | pseudo->clapT[pca64,c,wx] | 0.170 * | 0.472 | 0.048 | 0.048 | 1 | 20 | 0.166 |
| aves_bio@L12 | pivot | 0.160 | 0.439 | 0.048 | 0.286 | 1 | 20 |  |
| aves_bio@L12 | pivot[c] | 0.157 | 0.487 | 0.286 | 0.333 | 1 | 20 |  |
| aves_bio@L12 | pivot[c,pca64,wx] | 0.156 | 0.482 | 0.238 | 0.286 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT | 0.211 * | 0.546 | 0.039 | 0.020 | 3 | 50 | 0.250 |
| aves_bio@L3 | pseudo->qwen4bT[c] | 0.190 * | 0.501 | 0.048 | 0.048 | 1 | 20 | 0.166 |
| aves_bio@L3 | pseudo->qwen4bT[c,st2] | 0.177 * | 0.511 | 0.095 | 0.143 | 1 | 20 | 0.166 |
| aves_bio@L3 | pseudo->clapT[c] | 0.173 * | 0.476 | 0.143 | 0.143 | 1 | 20 | 0.166 |
| aves_bio@L3 | pseudo->qwen4bT[pca64,c,wx] | 0.167 * | 0.483 | 0.048 | 0.095 | 1 | 20 | 0.166 |
| aves_bio@L3 | pivot[c,+qwenT] | 0.165 * | 0.488 | 0.216 | 0.255 | 3 | 50 |  |
| aves_bio@L3 | pivot | 0.162 | 0.441 | 0.190 | 0.286 | 1 | 20 |  |
| aves_bio@L3 | pseudo->clapT[pca64,c,wx] | 0.156 | 0.462 | 0.190 | 0.143 | 1 | 20 | 0.166 |
| aves_bio@L3 | pivot[c] | 0.151 | 0.484 | 0.381 | 0.381 | 1 | 20 |  |
| aves_bio@L3 | pivot[c,pca64,wx] | 0.148 | 0.471 | 0.476 | 0.333 | 1 | 20 |  |
| beats@L12 | pseudo->qwen4bT | 0.216 * | 0.537 | 0.020 | 0.059 | 3 | 50 | 0.250 |
| beats@L12 | pseudo->qwen4bT[c] | 0.199 * | 0.502 | 0.048 | 0.048 | 1 | 20 | 0.166 |
| beats@L12 | pseudo->qwen4bT[c,st2] | 0.179 * | 0.489 | 0.190 | 0.190 | 1 | 20 | 0.166 |
| beats@L12 | pseudo->clapT[c] | 0.178 * | 0.496 | 0.095 | 0.048 | 1 | 20 | 0.166 |
| beats@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.176 * | 0.469 | 0.048 | 0.095 | 1 | 20 | 0.166 |
| beats@L12 | pivot[c,+qwenT] | 0.169 * | 0.492 | 0.176 | 0.176 | 3 | 50 |  |
| beats@L12 | pivot | 0.157 | 0.441 | 0.143 | 0.286 | 1 | 20 |  |
| beats@L12 | pseudo->clapT[pca64,c,wx] | 0.156 | 0.436 | 0.238 | 0.190 | 1 | 20 | 0.166 |
| beats@L12 | pivot[c,pca64,wx] | 0.154 | 0.479 | 0.381 | 0.238 | 1 | 20 |  |
| beats@L12 | pivot[c] | 0.150 | 0.470 | 0.381 | 0.333 | 1 | 20 |  |
| birdmae_base@L12 | pseudo->qwen4bT | 0.214 * | 0.523 | 0.020 | 0.098 | 3 | 50 | 0.250 |
| birdmae_base@L12 | pseudo->qwen4bT[c,st2] | 0.214 * | 0.495 | 0.048 | 0.048 | 1 | 20 | 0.166 |
| birdmae_base@L12 | pseudo->qwen4bT[c] | 0.186 * | 0.495 | 0.048 | 0.095 | 1 | 20 | 0.166 |
| birdmae_base@L12 | pivot[c,+qwenT] | 0.181 * | 0.492 | 0.118 | 0.157 | 3 | 50 |  |
| birdmae_base@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.178 * | 0.494 | 0.048 | 0.048 | 1 | 20 | 0.166 |
| birdmae_base@L12 | pivot[c,pca64,wx] | 0.175 * | 0.485 | 0.095 | 0.190 | 1 | 20 |  |
| birdmae_base@L12 | pseudo->clapT[pca64,c,wx] | 0.173 * | 0.479 | 0.095 | 0.048 | 1 | 20 | 0.166 |
| birdmae_base@L12 | pseudo->clapT[c] | 0.166 * | 0.480 | 0.238 | 0.190 | 1 | 20 | 0.166 |
| birdmae_base@L12 | pivot[c] | 0.160 | 0.491 | 0.143 | 0.333 | 1 | 20 |  |
| birdmae_base@L12 | pivot | 0.153 | 0.438 | 0.476 | 0.286 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT[c,st2] | 0.225 * | 0.510 | 0.020 | 0.020 | 3 | 50 | 0.166 |
| birdmae_large@L24 | pseudo->qwen4bT | 0.223 * | 0.524 | 0.048 | 0.048 | 1 | 20 | 0.250 |
| birdmae_large@L24 | pseudo->qwen4bT[c] | 0.196 * | 0.498 | 0.095 | 0.048 | 1 | 20 | 0.166 |
| birdmae_large@L24 | pivot[c,pca64,wx] | 0.179 * | 0.474 | 0.059 | 0.137 | 3 | 50 |  |
| birdmae_large@L24 | pivot[c,+qwenT] | 0.174 * | 0.483 | 0.048 | 0.190 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->clapT[c] | 0.174 * | 0.491 | 0.143 | 0.048 | 1 | 20 | 0.166 |
| birdmae_large@L24 | pivot[c] | 0.163 * | 0.456 | 0.143 | 0.286 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.162 | 0.482 | 0.190 | 0.095 | 1 | 20 | 0.166 |
| birdmae_large@L24 | pivot | 0.157 | 0.440 | 0.095 | 0.333 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->clapT[pca64,c,wx] | 0.154 | 0.460 | 0.381 | 0.238 | 1 | 20 | 0.166 |
| larger_clap_general@L5 | zs[c] | 0.162 | 0.489 | 0.314 | 0.196 | 3 | 50 |  |
| larger_clap_general@L5 | zs | 0.154 | 0.443 | 0.353 | 0.353 | 3 | 50 |  |

### meerkat / combined_v1 (call_type, chance 0.143, CLAP zero-shot best 0.187)

| audio | variant | acc | top-3 | p_rot | p_shuf | seeds | nulls | pseudo-label acc |
|---|---|---|---|---|---|---|---|---|
| animal2vec@L24 | pivot[c,+qwenT] | 0.197 * | 0.506 | 0.020 | 0.020 | 3 | 50 |  |
| animal2vec@L24 | pivot | 0.192 * | 0.496 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot[c,pca64,wx] | 0.190 * | 0.505 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot[c] | 0.188 * | 0.496 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.188 * | 0.478 | 0.020 | 0.039 | 3 | 50 | 0.218 |
| animal2vec@L24 | pseudo->clapT[pca64,c,wx] | 0.186 | 0.516 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| animal2vec@L24 | pseudo->clapT[c] | 0.185 | 0.502 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| animal2vec@L24 | pseudo->qwen4bT | 0.172 | 0.451 | 0.095 | 0.048 | 1 | 20 | 0.191 |
| animal2vec@L24 | pseudo->qwen4bT[c] | 0.170 | 0.482 | 0.143 | 0.048 | 1 | 20 | 0.218 |
| animal2vec@L24 | pseudo->qwen4bT[c,st2] | 0.165 | 0.490 | 0.190 | 0.048 | 1 | 20 | 0.218 |
| aves_bio@L12 | pseudo->clapT[c] | 0.218 * | 0.522 | 0.039 | 0.020 | 3 | 50 | 0.218 |
| aves_bio@L12 | pseudo->qwen4bT[c,st2] | 0.213 * | 0.545 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| aves_bio@L12 | pseudo->qwen4bT[c] | 0.208 * | 0.515 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| aves_bio@L12 | pivot[c,+qwenT] | 0.200 * | 0.497 | 0.039 | 0.020 | 3 | 50 |  |
| aves_bio@L12 | pivot | 0.199 * | 0.502 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot[c,pca64,wx] | 0.196 * | 0.493 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot[c] | 0.195 * | 0.496 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pseudo->clapT[pca64,c,wx] | 0.186 | 0.504 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| aves_bio@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.186 | 0.489 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| aves_bio@L12 | pseudo->qwen4bT | 0.163 | 0.447 | 0.143 | 0.190 | 1 | 20 | 0.191 |
| aves_bio@L3 | pseudo->clapT[c] | 0.209 * | 0.519 | 0.020 | 0.020 | 3 | 50 | 0.218 |
| aves_bio@L3 | pivot[c,+qwenT] | 0.202 * | 0.499 | 0.020 | 0.020 | 3 | 50 |  |
| aves_bio@L3 | pseudo->qwen4bT[c] | 0.198 * | 0.517 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| aves_bio@L3 | pivot[c] | 0.197 * | 0.488 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pivot | 0.195 * | 0.505 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pivot[c,pca64,wx] | 0.195 * | 0.492 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT[pca64,c,wx] | 0.188 * | 0.470 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| aves_bio@L3 | pseudo->clapT[pca64,c,wx] | 0.182 | 0.487 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| aves_bio@L3 | pseudo->qwen4bT[c,st2] | 0.179 | 0.467 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| aves_bio@L3 | pseudo->qwen4bT | 0.164 | 0.445 | 0.143 | 0.190 | 1 | 20 | 0.191 |
| beats@L12 | pivot[c,+qwenT] | 0.202 * | 0.510 | 0.039 | 0.020 | 3 | 50 |  |
| beats@L12 | pivot | 0.201 * | 0.488 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pivot[c,pca64,wx] | 0.201 * | 0.506 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pivot[c] | 0.199 * | 0.519 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->clapT[c] | 0.192 * | 0.470 | 0.020 | 0.059 | 3 | 50 | 0.218 |
| beats@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.190 * | 0.489 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| beats@L12 | pseudo->clapT[pca64,c,wx] | 0.188 * | 0.504 | 0.048 | 0.048 | 1 | 20 | 0.218 |
| beats@L12 | pseudo->qwen4bT | 0.187 | 0.464 | 0.143 | 0.095 | 1 | 20 | 0.191 |
| beats@L12 | pseudo->qwen4bT[c] | 0.183 | 0.457 | 0.143 | 0.190 | 1 | 20 | 0.218 |
| beats@L12 | pseudo->qwen4bT[c,st2] | 0.159 | 0.417 | 0.333 | 0.238 | 1 | 20 | 0.218 |
| birdmae_base@L12 | pivot[c] | 0.202 * | 0.495 | 0.039 | 0.020 | 3 | 50 |  |
| birdmae_base@L12 | pivot[c,+qwenT] | 0.198 * | 0.505 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_base@L12 | pivot | 0.192 * | 0.493 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_base@L12 | pivot[c,pca64,wx] | 0.192 * | 0.503 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_base@L12 | pseudo->qwen4bT | 0.186 | 0.489 | 0.048 | 0.190 | 1 | 20 | 0.191 |
| birdmae_base@L12 | pseudo->clapT[c] | 0.180 | 0.464 | 0.095 | 0.190 | 1 | 20 | 0.218 |
| birdmae_base@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.179 | 0.472 | 0.048 | 0.095 | 1 | 20 | 0.218 |
| birdmae_base@L12 | pseudo->qwen4bT[c] | 0.176 | 0.450 | 0.048 | 0.286 | 1 | 20 | 0.218 |
| birdmae_base@L12 | pseudo->clapT[pca64,c,wx] | 0.169 | 0.508 | 0.095 | 0.095 | 1 | 20 | 0.218 |
| birdmae_base@L12 | pseudo->qwen4bT[c,st2] | 0.168 | 0.461 | 0.048 | 0.381 | 1 | 20 | 0.218 |
| birdmae_large@L24 | pivot[c,pca64,wx] | 0.199 * | 0.504 | 0.020 | 0.039 | 3 | 50 |  |
| birdmae_large@L24 | pivot[c,+qwenT] | 0.195 * | 0.502 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pivot[c] | 0.193 * | 0.488 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pivot | 0.190 * | 0.496 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.189 * | 0.473 | 0.059 | 0.020 | 3 | 50 | 0.218 |
| birdmae_large@L24 | pseudo->clapT[c] | 0.181 | 0.475 | 0.143 | 0.190 | 1 | 20 | 0.218 |
| birdmae_large@L24 | pseudo->clapT[pca64,c,wx] | 0.179 | 0.482 | 0.143 | 0.048 | 1 | 20 | 0.218 |
| birdmae_large@L24 | pseudo->qwen4bT[c] | 0.178 | 0.448 | 0.048 | 0.238 | 1 | 20 | 0.218 |
| birdmae_large@L24 | pseudo->qwen4bT[c,st2] | 0.170 | 0.438 | 0.095 | 0.143 | 1 | 20 | 0.218 |
| birdmae_large@L24 | pseudo->qwen4bT | 0.165 | 0.474 | 0.143 | 0.286 | 1 | 20 | 0.191 |
| larger_clap_general@L5 | zs | 0.187 | 0.495 | 0.078 | 0.098 | 3 | 50 |  |
| larger_clap_general@L5 | zs[c] | 0.176 | 0.486 | 0.176 | 0.039 | 3 | 50 |  |

### meerkat / descriptions_v1 (call_type, chance 0.143, CLAP zero-shot best 0.180)

| audio | variant | acc | top-3 | p_rot | p_shuf | seeds | nulls | pseudo-label acc |
|---|---|---|---|---|---|---|---|---|
| animal2vec@L24 | pseudo->qwen4bT[c] | 0.217 * | 0.557 | 0.020 | 0.020 | 3 | 50 | 0.228 |
| animal2vec@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.214 * | 0.526 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| animal2vec@L24 | pseudo->clapT[c] | 0.195 * | 0.540 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| animal2vec@L24 | pseudo->clapT[pca64,c,wx] | 0.194 * | 0.548 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| animal2vec@L24 | pivot[c,pca64,wx] | 0.190 * | 0.558 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot[c] | 0.190 * | 0.551 | 0.020 | 0.059 | 3 | 50 |  |
| animal2vec@L24 | pivot[c,+qwenT] | 0.183 * | 0.561 | 0.048 | 0.143 | 1 | 20 |  |
| animal2vec@L24 | pseudo->qwen4bT[c,st2] | 0.168 | 0.468 | 0.190 | 0.381 | 1 | 20 | 0.228 |
| animal2vec@L24 | pseudo->qwen4bT | 0.167 | 0.475 | 0.190 | 0.286 | 1 | 20 | 0.210 |
| animal2vec@L24 | pivot | 0.164 | 0.491 | 0.048 | 0.143 | 1 | 20 |  |
| aves_bio@L12 | pseudo->clapT[c] | 0.235 * | 0.623 | 0.020 | 0.020 | 3 | 50 | 0.228 |
| aves_bio@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.226 * | 0.549 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| aves_bio@L12 | pseudo->clapT[pca64,c,wx] | 0.223 * | 0.564 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| aves_bio@L12 | pivot[c,+qwenT] | 0.220 * | 0.557 | 0.020 | 0.039 | 3 | 50 |  |
| aves_bio@L12 | pseudo->qwen4bT[c] | 0.220 * | 0.608 | 0.048 | 0.143 | 1 | 20 | 0.228 |
| aves_bio@L12 | pseudo->qwen4bT[c,st2] | 0.209 * | 0.558 | 0.048 | 0.143 | 1 | 20 | 0.228 |
| aves_bio@L12 | pivot[c,pca64,wx] | 0.197 * | 0.561 | 0.095 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot[c] | 0.197 * | 0.556 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pseudo->qwen4bT | 0.167 | 0.491 | 0.238 | 0.381 | 1 | 20 | 0.210 |
| aves_bio@L12 | pivot | 0.161 | 0.493 | 0.048 | 0.190 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT[pca64,c,wx] | 0.218 * | 0.529 | 0.020 | 0.020 | 3 | 50 | 0.228 |
| aves_bio@L3 | pseudo->clapT[c] | 0.212 * | 0.589 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| aves_bio@L3 | pseudo->qwen4bT[c] | 0.210 * | 0.560 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| aves_bio@L3 | pseudo->clapT[pca64,c,wx] | 0.209 * | 0.541 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| aves_bio@L3 | pseudo->qwen4bT[c,st2] | 0.209 * | 0.511 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| aves_bio@L3 | pivot[c,+qwenT] | 0.199 * | 0.559 | 0.020 | 0.059 | 3 | 50 |  |
| aves_bio@L3 | pivot[c,pca64,wx] | 0.180 * | 0.546 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pivot[c] | 0.179 | 0.546 | 0.143 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT | 0.162 | 0.474 | 0.238 | 0.429 | 1 | 20 | 0.210 |
| aves_bio@L3 | pivot | 0.159 | 0.505 | 0.048 | 0.143 | 1 | 20 |  |
| beats@L12 | pseudo->qwen4bT[c] | 0.247 * | 0.608 | 0.020 | 0.020 | 3 | 50 | 0.228 |
| beats@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.245 * | 0.536 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| beats@L12 | pseudo->clapT[pca64,c,wx] | 0.237 * | 0.550 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| beats@L12 | pseudo->clapT[c] | 0.233 * | 0.599 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| beats@L12 | pivot[c,pca64,wx] | 0.203 * | 0.571 | 0.020 | 0.059 | 3 | 50 |  |
| beats@L12 | pivot[c,+qwenT] | 0.201 * | 0.549 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->qwen4bT[c,st2] | 0.198 * | 0.551 | 0.095 | 0.143 | 1 | 20 | 0.228 |
| beats@L12 | pivot[c] | 0.196 * | 0.549 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->qwen4bT | 0.181 * | 0.488 | 0.143 | 0.333 | 1 | 20 | 0.210 |
| beats@L12 | pivot | 0.165 | 0.487 | 0.048 | 0.190 | 1 | 20 |  |
| birdmae_base@L12 | pseudo->clapT[c] | 0.255 * | 0.604 | 0.020 | 0.020 | 3 | 50 | 0.228 |
| birdmae_base@L12 | pseudo->qwen4bT[c] | 0.252 * | 0.609 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| birdmae_base@L12 | pseudo->qwen4bT[c,st2] | 0.248 * | 0.574 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| birdmae_base@L12 | pseudo->clapT[pca64,c,wx] | 0.226 * | 0.573 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| birdmae_base@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.224 * | 0.549 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| birdmae_base@L12 | pseudo->qwen4bT | 0.205 * | 0.477 | 0.048 | 0.095 | 1 | 20 | 0.210 |
| birdmae_base@L12 | pivot[c,+qwenT] | 0.201 * | 0.554 | 0.020 | 0.078 | 3 | 50 |  |
| birdmae_base@L12 | pivot[c] | 0.188 * | 0.558 | 0.095 | 0.048 | 1 | 20 |  |
| birdmae_base@L12 | pivot[c,pca64,wx] | 0.183 * | 0.557 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_base@L12 | pivot | 0.164 | 0.490 | 0.048 | 0.190 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT[c] | 0.248 * | 0.597 | 0.020 | 0.020 | 3 | 50 | 0.228 |
| birdmae_large@L24 | pseudo->clapT[c] | 0.244 * | 0.607 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| birdmae_large@L24 | pseudo->qwen4bT[c,st2] | 0.239 * | 0.562 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| birdmae_large@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.234 * | 0.552 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| birdmae_large@L24 | pseudo->clapT[pca64,c,wx] | 0.219 * | 0.552 | 0.048 | 0.048 | 1 | 20 | 0.228 |
| birdmae_large@L24 | pivot[c,+qwenT] | 0.208 * | 0.551 | 0.020 | 0.059 | 3 | 50 |  |
| birdmae_large@L24 | pivot[c,pca64,wx] | 0.190 * | 0.552 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pivot[c] | 0.187 * | 0.545 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT | 0.183 * | 0.468 | 0.048 | 0.190 | 1 | 20 | 0.210 |
| birdmae_large@L24 | pivot | 0.168 | 0.492 | 0.048 | 0.143 | 1 | 20 |  |
| larger_clap_general@L5 | zs[c] | 0.180 | 0.526 | 0.137 | 0.059 | 3 | 50 |  |
| larger_clap_general@L5 | zs | 0.178 | 0.490 | 0.118 | 0.137 | 3 | 50 |  |

### watkins / combined_v1 (species, chance 0.032, CLAP zero-shot best 0.127)

| audio | variant | acc | top-3 | p_rot | p_shuf | seeds | nulls | pseudo-label acc |
|---|---|---|---|---|---|---|---|---|
| animal2vec@L24 | pivot[c,+qwenT] | 0.140 * | 0.288 | 0.020 | 0.020 | 3 | 50 |  |
| animal2vec@L24 | pseudo->qwen4bT | 0.137 * | 0.241 | 0.020 | 0.020 | 3 | 50 | 0.229 |
| animal2vec@L24 | pivot[c] | 0.134 * | 0.265 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot[c,pca64,wx] | 0.118 | 0.245 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot | 0.114 | 0.226 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pseudo->clapT[c] | 0.110 | 0.281 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| animal2vec@L24 | pseudo->clapT[pca64,c,wx] | 0.107 | 0.238 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| animal2vec@L24 | pseudo->qwen4bT[c,st2] | 0.107 | 0.249 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| animal2vec@L24 | pseudo->qwen4bT[c] | 0.107 | 0.254 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| animal2vec@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.103 | 0.240 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| aves_bio@L12 | pivot[c,+qwenT] | 0.158 * | 0.290 | 0.020 | 0.020 | 3 | 50 |  |
| aves_bio@L12 | pivot[c] | 0.138 * | 0.283 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot[c,pca64,wx] | 0.136 * | 0.267 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot | 0.127 | 0.245 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pseudo->clapT[pca64,c,wx] | 0.125 | 0.238 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| aves_bio@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.121 | 0.228 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| aves_bio@L12 | pseudo->qwen4bT | 0.118 | 0.210 | 0.048 | 0.048 | 1 | 20 | 0.229 |
| aves_bio@L12 | pseudo->qwen4bT[c] | 0.116 | 0.249 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| aves_bio@L12 | pseudo->clapT[c] | 0.112 | 0.246 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| aves_bio@L12 | pseudo->qwen4bT[c,st2] | 0.090 | 0.273 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| aves_bio@L3 | pivot[c,+qwenT] | 0.169 * | 0.304 | 0.020 | 0.020 | 3 | 50 |  |
| aves_bio@L3 | pivot[c] | 0.155 * | 0.284 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT | 0.136 * | 0.211 | 0.020 | 0.020 | 3 | 50 | 0.229 |
| aves_bio@L3 | pivot[c,pca64,wx] | 0.135 * | 0.278 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->clapT[pca64,c,wx] | 0.125 | 0.222 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| aves_bio@L3 | pivot | 0.122 | 0.234 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT[pca64,c,wx] | 0.120 | 0.248 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| aves_bio@L3 | pseudo->qwen4bT[c] | 0.117 | 0.261 | 0.048 | 0.095 | 1 | 20 | 0.163 |
| aves_bio@L3 | pseudo->clapT[c] | 0.116 | 0.249 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| aves_bio@L3 | pseudo->qwen4bT[c,st2] | 0.113 | 0.267 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| beats@L12 | pivot[c,+qwenT] | 0.157 * | 0.311 | 0.020 | 0.020 | 3 | 50 |  |
| beats@L12 | pseudo->qwen4bT | 0.148 * | 0.265 | 0.020 | 0.020 | 3 | 50 | 0.229 |
| beats@L12 | pivot[c] | 0.137 * | 0.285 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pivot[c,pca64,wx] | 0.136 * | 0.282 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.129 * | 0.262 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| beats@L12 | pseudo->qwen4bT[c] | 0.128 * | 0.295 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| beats@L12 | pivot | 0.126 | 0.236 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->clapT[pca64,c,wx] | 0.125 | 0.257 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| beats@L12 | pseudo->qwen4bT[c,st2] | 0.124 | 0.301 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| beats@L12 | pseudo->clapT[c] | 0.117 | 0.262 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| birdmae_large@L24 | pivot[c,+qwenT] | 0.150 * | 0.304 | 0.020 | 0.020 | 3 | 50 |  |
| birdmae_large@L24 | pivot[c,pca64,wx] | 0.147 * | 0.276 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT | 0.140 * | 0.231 | 0.020 | 0.020 | 3 | 50 | 0.229 |
| birdmae_large@L24 | pivot[c] | 0.137 * | 0.286 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->clapT[pca64,c,wx] | 0.131 * | 0.261 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| birdmae_large@L24 | pseudo->clapT[c] | 0.125 | 0.295 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| birdmae_large@L24 | pivot | 0.123 | 0.232 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.121 | 0.270 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| birdmae_large@L24 | pseudo->qwen4bT[c] | 0.115 | 0.285 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| birdmae_large@L24 | pseudo->qwen4bT[c,st2] | 0.098 | 0.256 | 0.048 | 0.048 | 1 | 20 | 0.163 |
| larger_clap_general@L5 | zs[c] | 0.127 | 0.263 | 0.020 | 0.020 | 3 | 50 |  |
| larger_clap_general@L5 | zs | 0.126 | 0.240 | 0.020 | 0.020 | 3 | 50 |  |

### watkins / descriptions_v1 (species, chance 0.032, CLAP zero-shot best 0.121)

| audio | variant | acc | top-3 | p_rot | p_shuf | seeds | nulls | pseudo-label acc |
|---|---|---|---|---|---|---|---|---|
| animal2vec@L24 | pseudo->qwen4bT | 0.156 * | 0.232 | 0.020 | 0.020 | 3 | 50 | 0.244 |
| animal2vec@L24 | pseudo->qwen4bT[c] | 0.156 * | 0.256 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| animal2vec@L24 | pseudo->clapT[c] | 0.144 * | 0.254 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| animal2vec@L24 | pivot[c,+qwenT] | 0.142 * | 0.304 | 0.020 | 0.020 | 3 | 50 |  |
| animal2vec@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.140 * | 0.271 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| animal2vec@L24 | pseudo->clapT[pca64,c,wx] | 0.138 * | 0.275 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| animal2vec@L24 | pseudo->qwen4bT[c,st2] | 0.136 * | 0.237 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| animal2vec@L24 | pivot[c] | 0.124 * | 0.288 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot[c,pca64,wx] | 0.110 | 0.244 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot | 0.102 | 0.213 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pseudo->qwen4bT[c] | 0.178 * | 0.316 | 0.020 | 0.020 | 3 | 50 | 0.205 |
| aves_bio@L12 | pseudo->qwen4bT | 0.178 * | 0.304 | 0.048 | 0.048 | 1 | 20 | 0.244 |
| aves_bio@L12 | pseudo->clapT[c] | 0.175 * | 0.313 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| aves_bio@L12 | pseudo->clapT[pca64,c,wx] | 0.166 * | 0.316 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| aves_bio@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.166 * | 0.308 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| aves_bio@L12 | pivot[c,+qwenT] | 0.156 * | 0.317 | 0.020 | 0.020 | 3 | 50 |  |
| aves_bio@L12 | pseudo->qwen4bT[c,st2] | 0.147 * | 0.299 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| aves_bio@L12 | pivot[c] | 0.131 * | 0.304 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot[c,pca64,wx] | 0.118 | 0.290 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot | 0.106 | 0.228 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->clapT[pca64,c,wx] | 0.191 * | 0.327 | 0.020 | 0.020 | 3 | 50 | 0.205 |
| aves_bio@L3 | pseudo->clapT[c] | 0.182 * | 0.296 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| aves_bio@L3 | pseudo->qwen4bT[pca64,c,wx] | 0.178 * | 0.333 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| aves_bio@L3 | pseudo->qwen4bT | 0.172 * | 0.279 | 0.048 | 0.048 | 1 | 20 | 0.244 |
| aves_bio@L3 | pseudo->qwen4bT[c] | 0.169 * | 0.297 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| aves_bio@L3 | pivot[c,+qwenT] | 0.165 * | 0.327 | 0.020 | 0.020 | 3 | 50 |  |
| aves_bio@L3 | pseudo->qwen4bT[c,st2] | 0.158 * | 0.312 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| aves_bio@L3 | pivot[c] | 0.150 * | 0.318 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pivot[c,pca64,wx] | 0.132 * | 0.287 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pivot | 0.100 | 0.214 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->qwen4bT | 0.200 * | 0.323 | 0.020 | 0.020 | 3 | 50 | 0.244 |
| beats@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.172 * | 0.317 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| beats@L12 | pivot[c,+qwenT] | 0.169 * | 0.326 | 0.020 | 0.020 | 3 | 50 |  |
| beats@L12 | pseudo->qwen4bT[c] | 0.169 * | 0.288 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| beats@L12 | pseudo->qwen4bT[c,st2] | 0.164 * | 0.258 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| beats@L12 | pseudo->clapT[pca64,c,wx] | 0.161 * | 0.304 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| beats@L12 | pseudo->clapT[c] | 0.153 * | 0.284 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| beats@L12 | pivot[c] | 0.142 * | 0.314 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pivot[c,pca64,wx] | 0.118 | 0.304 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pivot | 0.113 | 0.222 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT | 0.173 * | 0.284 | 0.020 | 0.020 | 3 | 50 | 0.244 |
| birdmae_large@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.170 * | 0.314 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| birdmae_large@L24 | pivot[c,+qwenT] | 0.165 * | 0.320 | 0.020 | 0.020 | 3 | 50 |  |
| birdmae_large@L24 | pseudo->clapT[pca64,c,wx] | 0.159 * | 0.301 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| birdmae_large@L24 | pseudo->qwen4bT[c] | 0.159 * | 0.281 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| birdmae_large@L24 | pivot[c] | 0.145 * | 0.322 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT[c,st2] | 0.144 * | 0.248 | 0.048 | 0.048 | 1 | 20 | 0.205 |
| birdmae_large@L24 | pivot[c,pca64,wx] | 0.141 * | 0.317 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pivot | 0.108 | 0.221 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->clapT[c] | 0.103 | 0.317 | 0.048 | 0.095 | 1 | 20 | 0.205 |
| larger_clap_general@L5 | zs[c] | 0.121 | 0.282 | 0.020 | 0.020 | 3 | 50 |  |
| larger_clap_general@L5 | zs | 0.112 | 0.237 | 0.020 | 0.020 | 3 | 50 |  |

### zebra_finch / acoustic_v2 (call_type, chance 0.091, CLAP zero-shot best 0.233)

| audio | variant | acc | top-3 | p_rot | p_shuf | seeds | nulls | pseudo-label acc |
|---|---|---|---|---|---|---|---|---|
| animal2vec@L24 | pivot[c,+qwenT] | 0.379 * | 0.710 | 0.020 | 0.020 | 3 | 50 |  |
| animal2vec@L24 | pivot[c,pca64,wx] | 0.331 * | 0.690 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pivot[c] | 0.324 * | 0.692 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pseudo->clapT[pca64,c,wx] | 0.271 * | 0.592 | 0.020 | 0.020 | 3 | 50 | 0.298 |
| animal2vec@L24 | pseudo->clapT[c] | 0.264 * | 0.668 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| animal2vec@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.261 * | 0.597 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| animal2vec@L24 | pseudo->qwen4bT[c,st2] | 0.243 * | 0.657 | 0.048 | 0.095 | 1 | 20 | 0.298 |
| animal2vec@L24 | pseudo->qwen4bT[c] | 0.211 | 0.680 | 0.095 | 0.095 | 1 | 20 | 0.298 |
| animal2vec@L24 | pivot | 0.112 | 0.380 | 0.190 | 0.571 | 1 | 20 |  |
| animal2vec@L24 | pseudo->qwen4bT | 0.082 | 0.291 | 0.619 | 0.619 | 1 | 20 | 0.097 |
| aves_bio@L12 | pseudo->clapT[c] | 0.304 * | 0.691 | 0.020 | 0.020 | 3 | 50 | 0.298 |
| aves_bio@L12 | pseudo->qwen4bT[c,st2] | 0.293 * | 0.694 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| aves_bio@L12 | pivot[c,pca64,wx] | 0.274 * | 0.655 | 0.020 | 0.020 | 3 | 50 |  |
| aves_bio@L12 | pivot[c,+qwenT] | 0.273 * | 0.652 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot[c] | 0.272 * | 0.660 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pseudo->clapT[pca64,c,wx] | 0.271 * | 0.567 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| aves_bio@L12 | pseudo->qwen4bT[c] | 0.262 * | 0.709 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| aves_bio@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.256 * | 0.573 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| aves_bio@L12 | pseudo->qwen4bT | 0.158 | 0.444 | 0.095 | 0.190 | 1 | 20 | 0.097 |
| aves_bio@L12 | pivot | 0.116 | 0.400 | 0.048 | 0.571 | 1 | 20 |  |
| aves_bio@L3 | pseudo->clapT[c] | 0.346 * | 0.757 | 0.020 | 0.020 | 3 | 50 | 0.298 |
| aves_bio@L3 | pseudo->qwen4bT[c,st2] | 0.309 * | 0.821 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| aves_bio@L3 | pivot[c,pca64,wx] | 0.295 * | 0.662 | 0.020 | 0.020 | 3 | 50 |  |
| aves_bio@L3 | pivot[c,+qwenT] | 0.278 * | 0.634 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pivot[c] | 0.273 * | 0.642 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->clapT[pca64,c,wx] | 0.270 * | 0.582 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| aves_bio@L3 | pseudo->qwen4bT[c] | 0.268 * | 0.811 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| aves_bio@L3 | pseudo->qwen4bT[pca64,c,wx] | 0.262 * | 0.591 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| aves_bio@L3 | pseudo->qwen4bT | 0.169 | 0.452 | 0.095 | 0.238 | 1 | 20 | 0.097 |
| aves_bio@L3 | pivot | 0.115 | 0.407 | 0.333 | 0.571 | 1 | 20 |  |
| beats@L12 | pivot[c,pca64,wx] | 0.325 * | 0.659 | 0.020 | 0.020 | 3 | 50 |  |
| beats@L12 | pivot[c,+qwenT] | 0.313 * | 0.680 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pivot[c] | 0.312 * | 0.684 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->clapT[pca64,c,wx] | 0.312 * | 0.619 | 0.020 | 0.020 | 3 | 50 | 0.298 |
| beats@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.301 * | 0.622 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| beats@L12 | pseudo->qwen4bT[c,st2] | 0.241 * | 0.695 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| beats@L12 | pseudo->clapT[c] | 0.207 | 0.607 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| beats@L12 | pseudo->qwen4bT[c] | 0.204 | 0.677 | 0.048 | 0.095 | 1 | 20 | 0.298 |
| beats@L12 | pseudo->qwen4bT | 0.154 | 0.426 | 0.143 | 0.143 | 1 | 20 | 0.097 |
| beats@L12 | pivot | 0.115 | 0.406 | 0.333 | 0.571 | 1 | 20 |  |
| birdmae_base@L12 | pseudo->clapT[pca64,c,wx] | 0.289 * | 0.574 | 0.020 | 0.020 | 3 | 50 | 0.298 |
| birdmae_base@L12 | pivot[c,pca64,wx] | 0.283 * | 0.637 | 0.020 | 0.020 | 3 | 50 |  |
| birdmae_base@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.275 * | 0.595 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| birdmae_base@L12 | pivot[c,+qwenT] | 0.268 * | 0.624 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_base@L12 | pivot[c] | 0.256 * | 0.633 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_base@L12 | pseudo->clapT[c] | 0.252 * | 0.683 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| birdmae_base@L12 | pseudo->qwen4bT[c] | 0.239 * | 0.741 | 0.048 | 0.095 | 1 | 20 | 0.298 |
| birdmae_base@L12 | pseudo->qwen4bT[c,st2] | 0.237 * | 0.718 | 0.048 | 0.095 | 1 | 20 | 0.298 |
| birdmae_base@L12 | pseudo->qwen4bT | 0.178 | 0.535 | 0.048 | 0.095 | 1 | 20 | 0.097 |
| birdmae_base@L12 | pivot | 0.115 | 0.396 | 0.476 | 0.571 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->clapT[pca64,c,wx] | 0.293 * | 0.587 | 0.020 | 0.020 | 3 | 50 | 0.298 |
| birdmae_large@L24 | pivot[c,pca64,wx] | 0.288 * | 0.651 | 0.020 | 0.020 | 3 | 50 |  |
| birdmae_large@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.285 * | 0.595 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| birdmae_large@L24 | pivot[c,+qwenT] | 0.259 * | 0.620 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pivot[c] | 0.250 * | 0.628 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->clapT[c] | 0.240 * | 0.644 | 0.048 | 0.048 | 1 | 20 | 0.298 |
| birdmae_large@L24 | pseudo->qwen4bT[c,st2] | 0.227 | 0.698 | 0.048 | 0.095 | 1 | 20 | 0.298 |
| birdmae_large@L24 | pseudo->qwen4bT[c] | 0.219 | 0.716 | 0.048 | 0.095 | 1 | 20 | 0.298 |
| birdmae_large@L24 | pseudo->qwen4bT | 0.137 | 0.442 | 0.238 | 0.238 | 1 | 20 | 0.097 |
| birdmae_large@L24 | pivot | 0.122 | 0.399 | 0.143 | 0.476 | 1 | 20 |  |
| larger_clap_general@L5 | zs[c] | 0.233 | 0.578 | 0.020 | 0.020 | 3 | 50 |  |
| larger_clap_general@L5 | zs | 0.128 | 0.414 | 0.157 | 0.373 | 3 | 50 |  |

### zebra_finch / combined_v1 (call_type, chance 0.091, CLAP zero-shot best 0.119)

| audio | variant | acc | top-3 | p_rot | p_shuf | seeds | nulls | pseudo-label acc |
|---|---|---|---|---|---|---|---|---|
| animal2vec@L24 | pivot[c,+qwenT] | 0.155 * | 0.372 | 0.059 | 0.078 | 3 | 50 |  |
| animal2vec@L24 | pseudo->qwen4bT | 0.143 * | 0.385 | 0.098 | 0.059 | 3 | 50 | 0.159 |
| animal2vec@L24 | pivot | 0.132 * | 0.297 | 0.048 | 0.143 | 1 | 20 |  |
| animal2vec@L24 | pivot[c,pca64,wx] | 0.130 * | 0.326 | 0.048 | 0.238 | 1 | 20 |  |
| animal2vec@L24 | pivot[c] | 0.123 * | 0.319 | 0.143 | 0.238 | 1 | 20 |  |
| animal2vec@L24 | pseudo->clapT[pca64,c,wx] | 0.087 | 0.302 | 0.762 | 0.667 | 1 | 20 | 0.085 |
| animal2vec@L24 | pseudo->clapT[c] | 0.081 | 0.281 | 0.429 | 0.762 | 1 | 20 | 0.085 |
| animal2vec@L24 | pseudo->qwen4bT[c] | 0.079 | 0.273 | 0.619 | 0.619 | 1 | 20 | 0.085 |
| animal2vec@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.078 | 0.242 | 0.857 | 0.762 | 1 | 20 | 0.085 |
| animal2vec@L24 | pseudo->qwen4bT[c,st2] | 0.069 | 0.248 | 0.810 | 0.667 | 1 | 20 | 0.085 |
| aves_bio@L12 | pivot[c,+qwenT] | 0.150 * | 0.374 | 0.039 | 0.098 | 3 | 50 |  |
| aves_bio@L12 | pivot | 0.141 * | 0.309 | 0.048 | 0.143 | 1 | 20 |  |
| aves_bio@L12 | pivot[c,pca64,wx] | 0.137 * | 0.340 | 0.048 | 0.143 | 1 | 20 |  |
| aves_bio@L12 | pivot[c] | 0.125 * | 0.329 | 0.143 | 0.143 | 1 | 20 |  |
| aves_bio@L12 | pseudo->qwen4bT | 0.107 | 0.352 | 0.286 | 0.429 | 1 | 20 | 0.159 |
| aves_bio@L12 | pseudo->clapT[pca64,c,wx] | 0.095 | 0.317 | 0.381 | 0.667 | 1 | 20 | 0.085 |
| aves_bio@L12 | pseudo->clapT[c] | 0.084 | 0.309 | 0.714 | 0.952 | 1 | 20 | 0.085 |
| aves_bio@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.080 | 0.269 | 0.762 | 0.667 | 1 | 20 | 0.085 |
| aves_bio@L12 | pseudo->qwen4bT[c,st2] | 0.077 | 0.272 | 0.857 | 0.714 | 1 | 20 | 0.085 |
| aves_bio@L12 | pseudo->qwen4bT[c] | 0.069 | 0.278 | 0.857 | 0.619 | 1 | 20 | 0.085 |
| aves_bio@L3 | pivot[c,pca64,wx] | 0.151 * | 0.355 | 0.020 | 0.118 | 3 | 50 |  |
| aves_bio@L3 | pivot[c,+qwenT] | 0.135 * | 0.360 | 0.238 | 0.143 | 1 | 20 |  |
| aves_bio@L3 | pivot | 0.131 * | 0.299 | 0.048 | 0.143 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT | 0.123 * | 0.449 | 0.275 | 0.196 | 3 | 50 | 0.159 |
| aves_bio@L3 | pivot[c] | 0.121 * | 0.330 | 0.190 | 0.190 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT[c,st2] | 0.099 | 0.306 | 0.286 | 0.476 | 1 | 20 | 0.085 |
| aves_bio@L3 | pseudo->clapT[c] | 0.094 | 0.330 | 0.476 | 0.762 | 1 | 20 | 0.085 |
| aves_bio@L3 | pseudo->clapT[pca64,c,wx] | 0.083 | 0.310 | 0.714 | 0.905 | 1 | 20 | 0.085 |
| aves_bio@L3 | pseudo->qwen4bT[c] | 0.083 | 0.301 | 0.476 | 0.619 | 1 | 20 | 0.085 |
| aves_bio@L3 | pseudo->qwen4bT[pca64,c,wx] | 0.073 | 0.269 | 0.857 | 0.857 | 1 | 20 | 0.085 |
| beats@L12 | pivot[c,+qwenT] | 0.167 * | 0.415 | 0.059 | 0.118 | 3 | 50 |  |
| beats@L12 | pivot[c,pca64,wx] | 0.161 * | 0.368 | 0.048 | 0.095 | 1 | 20 |  |
| beats@L12 | pivot[c] | 0.148 * | 0.353 | 0.048 | 0.190 | 1 | 20 |  |
| beats@L12 | pivot | 0.144 * | 0.304 | 0.048 | 0.143 | 1 | 20 |  |
| beats@L12 | pseudo->qwen4bT | 0.126 * | 0.399 | 0.235 | 0.294 | 3 | 50 | 0.159 |
| beats@L12 | pseudo->clapT[pca64,c,wx] | 0.115 | 0.357 | 0.095 | 0.238 | 1 | 20 | 0.085 |
| beats@L12 | pseudo->clapT[c] | 0.112 | 0.339 | 0.286 | 0.381 | 1 | 20 | 0.085 |
| beats@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.105 | 0.324 | 0.286 | 0.190 | 1 | 20 | 0.085 |
| beats@L12 | pseudo->qwen4bT[c,st2] | 0.092 | 0.322 | 0.190 | 0.286 | 1 | 20 | 0.085 |
| beats@L12 | pseudo->qwen4bT[c] | 0.092 | 0.310 | 0.190 | 0.429 | 1 | 20 | 0.085 |
| birdmae_base@L12 | pseudo->qwen4bT | 0.170 * | 0.440 | 0.039 | 0.059 | 3 | 50 | 0.159 |
| birdmae_base@L12 | pivot[c,pca64,wx] | 0.156 * | 0.355 | 0.020 | 0.098 | 3 | 50 |  |
| birdmae_base@L12 | pivot[c,+qwenT] | 0.142 * | 0.358 | 0.095 | 0.048 | 1 | 20 |  |
| birdmae_base@L12 | pivot | 0.137 * | 0.303 | 0.048 | 0.143 | 1 | 20 |  |
| birdmae_base@L12 | pivot[c] | 0.124 * | 0.331 | 0.095 | 0.143 | 1 | 20 |  |
| birdmae_base@L12 | pseudo->clapT[c] | 0.101 | 0.293 | 0.476 | 0.476 | 1 | 20 | 0.085 |
| birdmae_base@L12 | pseudo->clapT[pca64,c,wx] | 0.085 | 0.342 | 0.714 | 0.762 | 1 | 20 | 0.085 |
| birdmae_base@L12 | pseudo->qwen4bT[c] | 0.084 | 0.279 | 0.762 | 0.476 | 1 | 20 | 0.085 |
| birdmae_base@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.076 | 0.283 | 0.857 | 0.857 | 1 | 20 | 0.085 |
| birdmae_base@L12 | pseudo->qwen4bT[c,st2] | 0.062 | 0.266 | 0.952 | 0.905 | 1 | 20 | 0.085 |
| birdmae_large@L24 | pseudo->qwen4bT | 0.177 * | 0.429 | 0.039 | 0.059 | 3 | 50 | 0.159 |
| birdmae_large@L24 | pivot[c,pca64,wx] | 0.144 * | 0.332 | 0.020 | 0.137 | 3 | 50 |  |
| birdmae_large@L24 | pivot | 0.134 * | 0.303 | 0.095 | 0.143 | 1 | 20 |  |
| birdmae_large@L24 | pivot[c,+qwenT] | 0.133 * | 0.353 | 0.048 | 0.095 | 1 | 20 |  |
| birdmae_large@L24 | pivot[c] | 0.127 * | 0.327 | 0.095 | 0.143 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->clapT[c] | 0.100 | 0.284 | 0.333 | 0.524 | 1 | 20 | 0.085 |
| birdmae_large@L24 | pseudo->qwen4bT[c,st2] | 0.097 | 0.307 | 0.571 | 0.524 | 1 | 20 | 0.085 |
| birdmae_large@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.082 | 0.284 | 0.619 | 0.762 | 1 | 20 | 0.085 |
| birdmae_large@L24 | pseudo->clapT[pca64,c,wx] | 0.081 | 0.329 | 0.667 | 0.810 | 1 | 20 | 0.085 |
| birdmae_large@L24 | pseudo->qwen4bT[c] | 0.079 | 0.271 | 0.619 | 0.571 | 1 | 20 | 0.085 |
| larger_clap_general@L5 | zs | 0.119 | 0.309 | 0.255 | 0.255 | 3 | 50 |  |
| larger_clap_general@L5 | zs[c] | 0.097 | 0.303 | 0.373 | 0.412 | 3 | 50 |  |

### zebra_finch / descriptions_v1 (call_type, chance 0.091, CLAP zero-shot best 0.176)

| audio | variant | acc | top-3 | p_rot | p_shuf | seeds | nulls | pseudo-label acc |
|---|---|---|---|---|---|---|---|---|
| animal2vec@L24 | pivot[c,+qwenT] | 0.250 * | 0.570 | 0.020 | 0.039 | 3 | 50 |  |
| animal2vec@L24 | pseudo->clapT[c] | 0.248 * | 0.535 | 0.020 | 0.020 | 3 | 50 | 0.200 |
| animal2vec@L24 | pivot[c] | 0.226 * | 0.509 | 0.048 | 0.095 | 1 | 20 |  |
| animal2vec@L24 | pivot[c,pca64,wx] | 0.225 * | 0.506 | 0.048 | 0.048 | 1 | 20 |  |
| animal2vec@L24 | pseudo->qwen4bT[c] | 0.208 * | 0.539 | 0.048 | 0.143 | 1 | 20 | 0.200 |
| animal2vec@L24 | pseudo->qwen4bT[c,st2] | 0.193 * | 0.461 | 0.048 | 0.238 | 1 | 20 | 0.200 |
| animal2vec@L24 | pseudo->clapT[pca64,c,wx] | 0.182 * | 0.417 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| animal2vec@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.178 * | 0.466 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| animal2vec@L24 | pseudo->qwen4bT | 0.135 | 0.334 | 0.048 | 0.286 | 1 | 20 | 0.150 |
| animal2vec@L24 | pivot | 0.132 | 0.295 | 0.048 | 0.333 | 1 | 20 |  |
| aves_bio@L12 | pivot[c,+qwenT] | 0.243 * | 0.547 | 0.020 | 0.039 | 3 | 50 |  |
| aves_bio@L12 | pseudo->clapT[c] | 0.238 * | 0.521 | 0.020 | 0.020 | 3 | 50 | 0.200 |
| aves_bio@L12 | pivot[c,pca64,wx] | 0.226 * | 0.500 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L12 | pivot[c] | 0.221 * | 0.499 | 0.048 | 0.095 | 1 | 20 |  |
| aves_bio@L12 | pseudo->clapT[pca64,c,wx] | 0.204 * | 0.440 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| aves_bio@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.197 * | 0.469 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| aves_bio@L12 | pseudo->qwen4bT[c,st2] | 0.184 * | 0.428 | 0.095 | 0.143 | 1 | 20 | 0.200 |
| aves_bio@L12 | pseudo->qwen4bT[c] | 0.180 * | 0.484 | 0.095 | 0.143 | 1 | 20 | 0.200 |
| aves_bio@L12 | pseudo->qwen4bT | 0.153 | 0.398 | 0.095 | 0.190 | 1 | 20 | 0.150 |
| aves_bio@L12 | pivot | 0.141 | 0.309 | 0.048 | 0.286 | 1 | 20 |  |
| aves_bio@L3 | pseudo->clapT[c] | 0.259 * | 0.548 | 0.020 | 0.020 | 3 | 50 | 0.200 |
| aves_bio@L3 | pivot[c,pca64,wx] | 0.249 * | 0.521 | 0.020 | 0.039 | 3 | 50 |  |
| aves_bio@L3 | pivot[c,+qwenT] | 0.230 * | 0.528 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->qwen4bT[pca64,c,wx] | 0.220 * | 0.490 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| aves_bio@L3 | pivot[c] | 0.211 * | 0.482 | 0.048 | 0.048 | 1 | 20 |  |
| aves_bio@L3 | pseudo->clapT[pca64,c,wx] | 0.208 * | 0.442 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| aves_bio@L3 | pseudo->qwen4bT[c] | 0.201 * | 0.515 | 0.048 | 0.143 | 1 | 20 | 0.200 |
| aves_bio@L3 | pseudo->qwen4bT[c,st2] | 0.174 | 0.494 | 0.048 | 0.238 | 1 | 20 | 0.200 |
| aves_bio@L3 | pseudo->qwen4bT | 0.160 | 0.410 | 0.048 | 0.238 | 1 | 20 | 0.150 |
| aves_bio@L3 | pivot | 0.131 | 0.298 | 0.048 | 0.286 | 1 | 20 |  |
| beats@L12 | pivot[c,+qwenT] | 0.255 * | 0.575 | 0.020 | 0.039 | 3 | 50 |  |
| beats@L12 | pivot[c,pca64,wx] | 0.232 * | 0.515 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pivot[c] | 0.228 * | 0.520 | 0.048 | 0.048 | 1 | 20 |  |
| beats@L12 | pseudo->clapT[pca64,c,wx] | 0.204 * | 0.481 | 0.020 | 0.020 | 3 | 50 | 0.200 |
| beats@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.202 * | 0.545 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| beats@L12 | pseudo->qwen4bT[st2] | 0.195 * | 0.519 | 0.095 | 0.095 | 1 | 20 | 0.150 |
| beats@L12 | pseudo->clapT | 0.193 * | 0.602 | 0.095 | 0.190 | 1 | 20 | 0.150 |
| beats@L12 | pseudo->qwen4bT | 0.175 | 0.454 | 0.095 | 0.190 | 1 | 20 | 0.150 |
| beats@L12 | pseudo->clapT[c] | 0.167 | 0.512 | 0.143 | 0.238 | 1 | 20 | 0.200 |
| beats@L12 | pseudo->qwen4bT[c,st2] | 0.145 | 0.392 | 0.143 | 0.286 | 1 | 20 | 0.200 |
| beats@L12 | pivot | 0.144 | 0.302 | 0.048 | 0.333 | 1 | 20 |  |
| beats@L12 | pseudo->qwen4bT[c] | 0.125 | 0.467 | 0.190 | 0.333 | 1 | 20 | 0.200 |
| birdmae_base@L12 | pivot[c,pca64,wx] | 0.234 * | 0.487 | 0.048 | 0.095 | 1 | 20 |  |
| birdmae_base@L12 | pivot[c,+qwenT] | 0.228 * | 0.530 | 0.020 | 0.039 | 3 | 50 |  |
| birdmae_base@L12 | pseudo->clapT[c] | 0.226 * | 0.517 | 0.020 | 0.039 | 3 | 50 | 0.200 |
| birdmae_base@L12 | pseudo->qwen4bT | 0.223 * | 0.519 | 0.048 | 0.048 | 1 | 20 | 0.150 |
| birdmae_base@L12 | pseudo->qwen4bT[c] | 0.212 * | 0.558 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| birdmae_base@L12 | pivot[c] | 0.210 * | 0.474 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_base@L12 | pseudo->qwen4bT[c,st2] | 0.198 * | 0.532 | 0.048 | 0.095 | 1 | 20 | 0.200 |
| birdmae_base@L12 | pseudo->clapT[pca64,c,wx] | 0.193 * | 0.428 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| birdmae_base@L12 | pseudo->qwen4bT[pca64,c,wx] | 0.190 * | 0.471 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| birdmae_base@L12 | pivot | 0.137 | 0.303 | 0.048 | 0.286 | 1 | 20 |  |
| birdmae_large@L24 | pivot[c,pca64,wx] | 0.233 * | 0.493 | 0.020 | 0.039 | 3 | 50 |  |
| birdmae_large@L24 | pseudo->clapT[c] | 0.220 * | 0.515 | 0.039 | 0.039 | 3 | 50 | 0.200 |
| birdmae_large@L24 | pivot[c,+qwenT] | 0.219 * | 0.523 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT | 0.215 * | 0.512 | 0.048 | 0.048 | 1 | 20 | 0.150 |
| birdmae_large@L24 | pseudo->qwen4bT[pca64,c,wx] | 0.209 * | 0.483 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| birdmae_large@L24 | pseudo->clapT[pca64,c,wx] | 0.206 * | 0.441 | 0.048 | 0.048 | 1 | 20 | 0.200 |
| birdmae_large@L24 | pivot[c] | 0.203 * | 0.472 | 0.048 | 0.048 | 1 | 20 |  |
| birdmae_large@L24 | pseudo->qwen4bT[c] | 0.194 * | 0.531 | 0.095 | 0.143 | 1 | 20 | 0.200 |
| birdmae_large@L24 | pseudo->qwen4bT[c,st2] | 0.181 * | 0.512 | 0.095 | 0.095 | 1 | 20 | 0.200 |
| birdmae_large@L24 | pivot | 0.134 | 0.303 | 0.095 | 0.286 | 1 | 20 |  |
| larger_clap_general@L5 | zs[c] | 0.176 | 0.441 | 0.039 | 0.039 | 3 | 50 |  |
| larger_clap_general@L5 | zs | 0.119 | 0.305 | 0.333 | 0.294 | 3 | 50 |  |
