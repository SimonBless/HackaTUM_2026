# BEANS HumBugDB (mosquito wingbeat)

Source: `DBD-research-group/beans_humbugdb` @ `3b1dc1e30c6f6e382749f1ca2ae5f993ec67a537`  
Licence: not stated on HF card; HumBugDB (Kiskin et al. 2021) is released under CC BY 4.0 on Zenodo

All numbers are **measured over all rows** (headers decoded with soundfile) unless marked as estimate/external.

## Rows and durations

- Rows: 10410 (test: 1859, train: 5577, train_low: 1115, valid: 1859)
- Duration (all rows): min 0.005s / p5 0.40 / median 5.12 / mean 12.86 / p95 54.27 / max 1794.7s; total 37.20 h (n=10410)
  - test: min 0.038s / p5 0.39 / median 5.12 / mean 13.05 / p95 54.27 / max 796.3s; total 6.74 h (n=1859)
  - train: min 0.030s / p5 0.42 / median 5.12 / mean 12.86 / p95 54.27 / max 1794.7s; total 19.92 h (n=5577)
  - train_low: min 0.055s / p5 0.32 / median 5.12 / mean 12.06 / p95 54.27 / max 63.9s; total 3.74 h (n=1115)
  - valid: min 0.005s / p5 0.44 / median 5.06 / mean 13.17 / p95 54.27 / max 1380.0s; total 6.80 h (n=1859)
- Sample rates (Hz: n): {8000: 3570, 44100: 6840}
- Channels: {1: 10410}
- Codec: {'WAV/PCM_24': 10410}; decode errors: 0; encoded size 12.19 GB

## Duplicates / leakage (md5 of encoded audio bytes)

```
{
 "n_rows": 10410,
 "n_unique_audio": 9294,
 "dup_groups_by_split_combo": {
  "train+train_low": 1115,
  "test+valid": 1
 },
 "n_audio_with_conflicting_labels": 0
}
```

- Duration excluding train_low (which is a strict subset of train; n=9295): min 0.005s / p5 0.42 / median 5.12 / mean 12.96 / p95 54.27 / max 1794.7s; total 33.46 h (n=9295)
- Split overlaps (unique audio shared): [{'pair': 'train_low/train', 'n_a': 1115, 'n_b': 5577, 'shared_unique_audio': 1115}, {'pair': 'train/valid', 'n_a': 5577, 'n_b': 1859, 'shared_unique_audio': 0}, {'pair': 'train/test', 'n_a': 5577, 'n_b': 1859, 'shared_unique_audio': 0}, {'pair': 'valid/test', 'n_a': 1859, 'n_b': 1859, 'shared_unique_audio': 1}]
- Sample-rate shortcut (majority label per sr): {'majority_label_accuracy_from_sr': 0.4010566762728146, 'chance_majority_class': 0.3536023054755043}

## Labels

- Classes: **14** (column `label`); per-class min/median/max = 117/292.5/3681 (max/min 31.5); classes with >=20: 14, >=100: 14, >=1000: 2
- 12 mosquito species/complex classes + 'others' + 'non-mosquito'. Species-level, clip-level, single-label.
- Mixed granularity: 'an funestus ss' (species) vs 'an funestus sl' (species group) and 'culex pipiens complex'.
- Sound source is wingbeat flight tone (not vocalisation); no call types.

| class | n | test | train | train_low | valid | expanded(annot.) | genus | rank(annot.) | median_dur_s | hours | n@8kHz | n@44.1kHz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| non-mosquito | 3681 | 658 | 1972 | 394 | 657 | background / non-mosquito audio | - | negative | 4.86 | 18.7 | 796 | 2885 |
| an arabiensis | 2223 | 397 | 1191 | 238 | 397 | Anopheles arabiensis | Anopheles | species | 2.56 | 5.94 | 1290 | 933 |
| others | 911 | 162 | 488 | 98 | 163 | other / unidentified mosquito species | - | catch-all | 0.52 | 1.65 | 507 | 404 |
| an gambiae ss | 825 | 147 | 442 | 88 | 148 | Anopheles gambiae sensu stricto | Anopheles | species (s.s.) | 2.5 | 0.77 | 825 | 0 |
| culex quinquefasciatus | 759 | 136 | 407 | 81 | 135 | Culex quinquefasciatus | Culex | species | 9.7 | 2.32 | 92 | 667 |
| culex pipiens complex | 610 | 109 | 327 | 65 | 109 | Culex pipiens complex | Culex | species complex | 10.24 | 2.57 | 0 | 610 |
| an funestus ss | 427 | 76 | 229 | 46 | 76 | Anopheles funestus sensu stricto | Anopheles | species (s.s.) | 15.3 | 2.32 | 0 | 427 |
| an squamosus | 158 | 28 | 85 | 17 | 28 | Anopheles squamosus | Anopheles | species | 12.8 | 0.67 | 0 | 158 |
| ma uniformis | 147 | 26 | 79 | 16 | 26 | Mansonia uniformis | Mansonia | species | 7.68 | 0.49 | 0 | 147 |
| an dirus | 144 | 26 | 77 | 15 | 26 | Anopheles dirus | Anopheles | species (complex) | 6.81 | 0.29 | 21 | 123 |
| an harrisoni | 139 | 25 | 74 | 15 | 25 | Anopheles harrisoni | Anopheles | species | 6.66 | 0.3 | 0 | 139 |
| ae aegypti | 138 | 24 | 74 | 15 | 25 | Aedes aegypti | Aedes | species | 5.12 | 0.43 | 39 | 99 |
| an maculatus | 131 | 24 | 70 | 14 | 23 | Anopheles maculatus | Anopheles | species (complex) | 6.56 | 0.27 | 0 | 131 |
| an funestus sl | 117 | 21 | 62 | 13 | 21 | Anopheles funestus sensu lato (species group) | Anopheles | species complex (s.l.) | 10.24 | 0.47 | 0 | 117 |
