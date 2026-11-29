# BEANS Watkins Marine Mammal Sound Database

Source: `DBD-research-group/beans_watkins` @ `e57b7eb6e0868ceec03f75b31e6d7bac28dbd98a`  
Licence: not stated on HF card; Watkins MMSD 'best of' cuts are free for personal/academic use (WHOI) -- check before redistribution

All numbers are **measured over all rows** (headers decoded with soundfile) unless marked as estimate/external.

## Rows and durations

- Rows: 1898 (test: 339, train: 1017, train_low: 203, valid: 339)
- Duration (all rows): min 0.054s / p5 0.51 / median 1.73 / mean 10.66 / p95 35.18 / max 1260.0s; total 5.62 h (n=1898)
  - test: min 0.054s / p5 0.49 / median 1.69 / mean 11.96 / p95 38.63 / max 1179.2s; total 1.13 h (n=339)
  - train: min 0.066s / p5 0.47 / median 1.72 / mean 9.83 / p95 36.24 / max 1260.0s; total 2.78 h (n=1017)
  - train_low: min 0.124s / p5 0.60 / median 1.89 / mean 12.65 / p95 35.07 / max 1260.0s; total 0.71 h (n=203)
  - valid: min 0.101s / p5 0.58 / median 1.68 / mean 10.63 / p95 27.75 / max 1220.1s; total 1.00 h (n=339)
- Sample rates (Hz: n): {600: 48, 640: 8, 1280: 19, 5000: 11, 5120: 53, 8000: 5, 10000: 70, 10200: 18, 10240: 92, 14900: 77, 16000: 13, 18000: 6, 20000: 70, 20480: 18, 21900: 29, 30000: 60, 40000: 42, 40960: 53, 41600: 7, 42100: 1, 43900: 24, 44100: 6, 55500: 15, 60600: 198, 80000: 254, 81600: 111, 81920: 517, 148100: 9, 160000: 4, 166600: 60}
- Channels: {1: 1898}
- Codec: {'WAV/PCM_16': 1887, 'WAV/PCM_U8': 11}; decode errors: 0; encoded size 1.55 GB

## Duplicates / leakage (md5 of encoded audio bytes)

```
{
 "n_rows": 1898,
 "n_unique_audio": 1670,
 "dup_groups_by_split_combo": {
  "train+train_low": 197,
  "test+train": 7,
  "train+train+train_low": 4,
  "train+train": 4,
  "valid+valid": 3,
  "train+valid": 3,
  "test+test": 1,
  "test+valid": 1,
  "train+train_low+valid": 1,
  "test+train+train_low": 1
 },
 "n_audio_with_conflicting_labels": 25,
 "conflicting_label_pairs": {
  "Bearded_Seal | Bowhead_Whale": 10,
  "Melon_Headed_Whale | Sperm_Whale": 7,
  "Long-Finned_Pilot_Whale | Sperm_Whale": 5,
  "Short-Finned_Pacific_Pilot_Whale | Sperm_Whale": 2,
  "Pantropical_Spotted_Dolphin | Sperm_Whale": 1
 }
}
```

- Duration over unique audio only (dedup by md5, n=1670): min 0.054s / p5 0.51 / median 1.70 / mean 9.65 / p95 32.59 / max 1260.0s; total 4.48 h (n=1670)
- Sample-rate shortcut: {'majority_label_accuracy_from_sr': 0.42992623814541625, 'chance_majority_class': 0.06743940990516333, 'n_distinct_sr': 30, 'note': 'accuracy of predicting the species from the WAV sample rate alone (all rows)'}
- Split overlaps (unique audio shared): [{'pair': 'train_low/train', 'n_a': 203, 'n_b': 1009, 'shared_unique_audio': 203}, {'pair': 'train/valid', 'n_a': 1009, 'n_b': 336, 'shared_unique_audio': 4}, {'pair': 'train/test', 'n_a': 1009, 'n_b': 338, 'shared_unique_audio': 8}, {'pair': 'valid/test', 'n_a': 336, 'n_b': 338, 'shared_unique_audio': 1}]

## Labels

- Classes: **31** (column `label`); per-class min/median/max = 11/62/128 (max/min 11.6); classes with >=20: 29, >=100: 1, >=1000: 0
- Species-level only, clip-level, single-label. No call-type, individual, behaviour or location fields.
- Groups (my annotation): {'Odontoceti': 20, 'Mysticeti': 6, 'Pinnipedia': 5}

| class | n | test | train | train_low | valid | sci_name(annot.) | group(annot.) | median_dur_s | sample_rates |
|---|---|---|---|---|---|---|---|---|---|
| Spinner_Dolphin | 128 | 22 | 69 | 14 | 23 | Stenella longirostris | Odontoceti/Delphinidae | 1.41 | 60600,80000,81920 |
| Frasers_Dolphin | 97 | 17 | 52 | 10 | 18 | Lagenodelphis hosei | Odontoceti/Delphinidae | 1.89 | 60600,81920 |
| Striped_Dolphin | 91 | 16 | 49 | 10 | 16 | Stenella coeruleoalba | Odontoceti/Delphinidae | 1.35 | 60600,81600,81920,166600 |
| Sperm_Whale | 84 | 15 | 45 | 9 | 15 | Physeter macrocephalus | Odontoceti/Physeteridae | 2.83 | 40000,40960,44100,60600,81600,81920,160000 |
| Long-Finned_Pilot_Whale | 78 | 14 | 42 | 8 | 14 | Globicephala melas | Odontoceti/Delphinidae | 1.37 | 30000,60600,80000,81600,81920 |
| Grampus,_Rissos_Dolphin | 75 | 14 | 40 | 8 | 13 | Grampus griseus | Odontoceti/Delphinidae | 0.59 | 30000,40000,40960,81920 |
| Short-Finned_Pacific_Pilot_Whale | 75 | 14 | 40 | 8 | 13 | Globicephala macrorhynchus | Odontoceti/Delphinidae | 1.42 | 30000,40000,40960,44100,60600,80000 |
| Pantropical_Spotted_Dolphin | 74 | 13 | 40 | 8 | 13 | Stenella attenuata | Odontoceti/Delphinidae | 1.05 | 40960,55500,60600,80000,81920,148100 |
| Humpback_Whale | 72 | 13 | 38 | 8 | 13 | Megaptera novaeangliae | Mysticeti/Balaenopteridae | 11.2 | 5120,10240,14900 |
| Clymene_Dolphin | 71 | 13 | 38 | 8 | 12 | Stenella clymene | Odontoceti/Delphinidae | 2.01 | 41600,42100,43900,60600,81920,166600 |
| Melon_Headed_Whale | 70 | 12 | 38 | 7 | 13 | Peponocephala electra | Odontoceti/Delphinidae | 0.85 | 60600,81920 |
| Bowhead_Whale | 67 | 12 | 36 | 7 | 12 | Balaena mysticetus | Mysticeti/Balaenidae | 4.08 | 10000,10240 |
| False_Killer_Whale | 66 | 12 | 35 | 7 | 12 | Pseudorca crassidens | Odontoceti/Delphinidae | 0.88 | 30000,80000,81920 |
| Atlantic_Spotted_Dolphin | 65 | 11 | 35 | 7 | 12 | Stenella frontalis | Odontoceti/Delphinidae | 1.46 | 43900,60600,80000 |
| White-beaked_Dolphin | 64 | 12 | 34 | 7 | 11 | Lagenorhynchus albirostris | Odontoceti/Delphinidae | 2.34 | 60600,80000 |
| White-sided_Dolphin | 62 | 11 | 33 | 7 | 11 | Lagenorhynchus acutus | Odontoceti/Delphinidae | 2.18 | 60600,80000,81920,148100,166600 |
| Northern_Right_Whale | 60 | 11 | 32 | 6 | 11 | Eubalaena glacialis | Mysticeti/Balaenidae | 2.16 | 5120,8000,10000,10200,14900,20480 |
| Common_Dolphin | 58 | 11 | 31 | 6 | 10 | Delphinus delphis | Odontoceti/Delphinidae | 1.85 | 43900,60600,81600,81920 |
| Beluga,_White_Whale | 56 | 10 | 30 | 6 | 10 | Delphinapterus leucas | Odontoceti/Monodontidae | 2.04 | 10240,16000,20000,30000,40000,40960,80000,81920 |
| Narwhal | 56 | 10 | 30 | 6 | 10 | Monodon monoceros | Odontoceti/Monodontidae | 1.42 | 60600,81920 |
| Fin,_Finback_Whale | 56 | 10 | 30 | 6 | 10 | Balaenoptera physalus | Mysticeti/Balaenopteridae | 43.85 | 600,640 |
| Ross_Seal | 56 | 10 | 30 | 6 | 10 | Ommatophoca rossii | Pinnipedia/Phocidae | 3.11 | 16000,20000,30000 |
| Rough-Toothed_Dolphin | 56 | 10 | 30 | 6 | 10 | Steno bredanensis | Odontoceti/Delphinidae | 1.29 | 81920 |
| Harp_Seal | 53 | 10 | 28 | 6 | 9 | Pagophilus groenlandicus | Pinnipedia/Phocidae | 1.42 | 10240,43900 |
| Walrus | 43 | 7 | 23 | 5 | 8 | Odobenus rosmarus | Pinnipedia/Odobenidae | 4.24 | 5120,10240,20000,20480,30000,40960 |
| Bearded_Seal | 41 | 8 | 22 | 4 | 7 | Erignathus barbatus | Pinnipedia/Phocidae | 2.84 | 5120,10240,18000,20480,30000 |
| Killer_Whale | 39 | 7 | 21 | 4 | 7 | Orcinus orca | Odontoceti/Delphinidae | 2.09 | 20480,21900,40960 |
| Southern_Right_Whale | 28 | 5 | 15 | 3 | 5 | Eubalaena australis | Mysticeti/Balaenidae | 1.76 | 5120 |
| Bottlenose_Dolphin | 27 | 4 | 15 | 3 | 5 | Tursiops truncatus | Odontoceti/Delphinidae | 1.3 | 30000,60600,81920 |
| Minke_Whale | 19 | 3 | 10 | 2 | 4 | Balaenoptera acutorostrata | Mysticeti/Balaenopteridae | 1.34 | 1280 |
| Leopard_Seal | 11 | 2 | 6 | 1 | 2 | Hydrurga leptonyx | Pinnipedia/Phocidae | 5.17 | 5000 |
