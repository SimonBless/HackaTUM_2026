# UrbanSound8K

Source: `danavery/urbansound8K` @ `8aa9177a0c5a6949ee4ee4b7fcabb01dfd4ae466`  
Licence: CC BY-NC 4.0 (HF card)

All numbers are **measured over all rows** (headers decoded with soundfile) unless marked as estimate/external.

## Rows and durations

- Rows: 8732 (fold01: 873, fold02: 888, fold03: 925, fold04: 990, fold05: 936, fold06: 823, fold07: 838, fold08: 806, fold09: 816, fold10: 837)
- Duration (all rows): min 0.050s / p5 0.97 / median 4.00 / mean 3.61 / p95 4.00 / max 4.0s; total 8.75 h (n=8732)
  - fold01: min 0.050s / p5 1.00 / median 4.00 / mean 3.63 / p95 4.00 / max 4.0s; total 0.88 h (n=873)
  - fold02: min 0.060s / p5 0.61 / median 4.00 / mean 3.54 / p95 4.00 / max 4.0s; total 0.87 h (n=888)
  - fold03: min 0.097s / p5 1.11 / median 4.00 / mean 3.67 / p95 4.00 / max 4.0s; total 0.94 h (n=925)
  - fold04: min 0.269s / p5 1.05 / median 4.00 / mean 3.57 / p95 4.00 / max 4.0s; total 0.98 h (n=990)
  - fold05: min 0.179s / p5 0.96 / median 4.00 / mean 3.55 / p95 4.00 / max 4.0s; total 0.92 h (n=936)
  - fold06: min 0.106s / p5 0.93 / median 4.00 / mean 3.60 / p95 4.00 / max 4.0s; total 0.82 h (n=823)
  - fold07: min 0.100s / p5 1.10 / median 4.00 / mean 3.66 / p95 4.00 / max 4.0s; total 0.85 h (n=838)
  - fold08: min 0.268s / p5 0.87 / median 4.00 / mean 3.58 / p95 4.00 / max 4.0s; total 0.80 h (n=806)
  - fold09: min 0.170s / p5 1.08 / median 4.00 / mean 3.65 / p95 4.00 / max 4.0s; total 0.83 h (n=816)
  - fold10: min 0.239s / p5 1.14 / median 4.00 / mean 3.63 / p95 4.00 / max 4.0s; total 0.84 h (n=837)
- Sample rates (Hz: n): {8000: 12, 11024: 7, 11025: 39, 16000: 45, 22050: 44, 24000: 82, 32000: 4, 44100: 5370, 48000: 2502, 96000: 610, 192000: 17}
- Channels: {1: 739, 2: 7993}
- Codec: {'WAV/FLOAT': 169, 'WAV/IMA_ADPCM': 1, 'WAV/MS_ADPCM': 8, 'WAV/PCM_16': 5758, 'WAV/PCM_U8': 43, 'WAVEX/PCM_24': 2753}; decode errors: 0; encoded size 7.09 GB

## Duplicates / leakage (md5 of encoded audio bytes)

```
{
 "n_rows": 8732,
 "n_unique_audio": 8732,
 "dup_groups_by_split_combo": {},
 "n_audio_with_conflicting_labels": 0
}
```

## Labels

- Classes: **10** (column `class`); per-class min/median/max = 374/1000/1000 (max/min 2.7); classes with >=20: 10, >=100: 10, >=1000: 7
- Clip-level (<=4 s slices of annotated occurrences), single-label; salience 1=foreground, 2=background.
- Salience counts: {1: 5702, 2: 3030}
- Freesound sources: {'n_unique_fsID': 1297, 'fsID_spanning_folds': 5, 'fsID_with_multiple_classes': 5, 'slices_per_fsID_median': 4.0, 'slices_per_fsID_max': 100}
- CSV cross-check vs UrbanSound8K.csv: {'csv_rows': 8732, 'matched': 8732, 'label_mismatch': 0, 'fold_mismatch': 0}
- Animal classes: dog_bark only (children_playing = human).

| class | n | fold01 | fold02 | fold03 | fold04 | fold05 | fold06 | fold07 | fold08 | fold09 | fold10 | classID | animal | fg(sal=1) | bg(sal=2) | n_fsID | median_dur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dog_bark | 1000 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 3 | yes | 645 | 355 | 337 | 4.0 |
| children_playing | 1000 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 2 |  | 588 | 412 | 158 | 4.0 |
| air_conditioner | 1000 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 0 |  | 569 | 431 | 64 | 4.0 |
| street_music | 1000 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 9 |  | 625 | 375 | 166 | 4.0 |
| engine_idling | 1000 | 96 | 100 | 107 | 107 | 107 | 107 | 106 | 88 | 89 | 93 | 5 |  | 916 | 84 | 97 | 4.0 |
| jackhammer | 1000 | 120 | 120 | 120 | 120 | 120 | 68 | 76 | 78 | 82 | 96 | 7 |  | 731 | 269 | 45 | 4.0 |
| drilling | 1000 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 4 |  | 902 | 98 | 119 | 4.0 |
| siren | 929 | 86 | 91 | 119 | 166 | 71 | 74 | 77 | 80 | 82 | 83 | 8 |  | 269 | 660 | 74 | 4.0 |
| car_horn | 429 | 36 | 42 | 43 | 59 | 98 | 28 | 28 | 30 | 32 | 33 | 1 |  | 153 | 276 | 125 | 3.49 |
| gun_shot | 374 | 35 | 35 | 36 | 38 | 40 | 46 | 51 | 30 | 31 | 32 | 6 |  | 304 | 70 | 117 | 1.47 |
