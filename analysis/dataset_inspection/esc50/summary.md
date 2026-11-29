# ESC-50

Source: `ashraq/esc50` @ `unknown (no .cache metadata; shard filenames+sizes match current main e3e2a63f)`  
Licence: CC BY-NC 3.0 (per local README / original ESC-50 repo)

All numbers are **measured over all rows** (headers decoded with soundfile) unless marked as estimate/external.

## Rows and durations

- Rows: 2000 (fold1: 400, fold2: 400, fold3: 400, fold4: 400, fold5: 400)
- Duration (all rows): min 5.000s / p5 5.00 / median 5.00 / mean 5.00 / p95 5.00 / max 5.0s; total 2.78 h (n=2000)
  - fold1: min 5.000s / p5 5.00 / median 5.00 / mean 5.00 / p95 5.00 / max 5.0s; total 0.56 h (n=400)
  - fold2: min 5.000s / p5 5.00 / median 5.00 / mean 5.00 / p95 5.00 / max 5.0s; total 0.56 h (n=400)
  - fold3: min 5.000s / p5 5.00 / median 5.00 / mean 5.00 / p95 5.00 / max 5.0s; total 0.56 h (n=400)
  - fold4: min 5.000s / p5 5.00 / median 5.00 / mean 5.00 / p95 5.00 / max 5.0s; total 0.56 h (n=400)
  - fold5: min 5.000s / p5 5.00 / median 5.00 / mean 5.00 / p95 5.00 / max 5.0s; total 0.56 h (n=400)
- Sample rates (Hz: n): {44100: 2000}
- Channels: {1: 2000}
- Codec: {'WAV/PCM_16': 2000}; decode errors: 0; encoded size 0.88 GB

## Duplicates / leakage (md5 of encoded audio bytes)

```
{
 "n_rows": 2000,
 "n_unique_audio": 2000,
 "dup_groups_by_split_combo": {},
 "n_audio_with_conflicting_labels": 0
}
```

## Labels

- Classes: **50** (column `category`); per-class min/median/max = 40/40/40 (max/min 1.0); classes with >=20: 50, >=100: 0, >=1000: 0
- Clip-level, single-label, 5 folds x 8 clips/class (perfectly balanced).
- Hierarchy: 5 official major categories (target//10), 10 classes each. ESC-10 subset: 10 classes.
- Animal classes: vocal ['cat', 'chirping_birds', 'cow', 'crow', 'dog', 'frog', 'hen', 'pig', 'rooster', 'sheep']; non-vocal animal ['crickets', 'insects'] (480 clips).
- Freesound source recordings: 1524 unique src_file; 4 src_files span >1 fold.
- Silence padding (measured, all clips): 377 clips have <4.5 s between first/last non-silent sample; 360 clips are >20% exact zeros; shortest classes: {'glass_breaking': 1.75, 'sneezing': 2.38, 'rooster': 2.75, 'door_wood_knock': 2.77, 'coughing': 3.28, 'can_opening': 3.93, 'drinking_sipping': 5.0, 'pouring_water': 5.0}

| class | n | fold1 | fold2 | fold3 | fold4 | fold5 | target | major | animal | esc10 |
|---|---|---|---|---|---|---|---|---|---|---|
| dog | 40 | 8 | 8 | 8 | 8 | 8 | 0 | Animals | vocal | True |
| rooster | 40 | 8 | 8 | 8 | 8 | 8 | 1 | Animals | vocal | True |
| pig | 40 | 8 | 8 | 8 | 8 | 8 | 2 | Animals | vocal | False |
| cow | 40 | 8 | 8 | 8 | 8 | 8 | 3 | Animals | vocal | False |
| frog | 40 | 8 | 8 | 8 | 8 | 8 | 4 | Animals | vocal | False |
| cat | 40 | 8 | 8 | 8 | 8 | 8 | 5 | Animals | vocal | False |
| hen | 40 | 8 | 8 | 8 | 8 | 8 | 6 | Animals | vocal | False |
| insects | 40 | 8 | 8 | 8 | 8 | 8 | 7 | Animals | non-vocal | False |
| sheep | 40 | 8 | 8 | 8 | 8 | 8 | 8 | Animals | vocal | False |
| crow | 40 | 8 | 8 | 8 | 8 | 8 | 9 | Animals | vocal | False |
| rain | 40 | 8 | 8 | 8 | 8 | 8 | 10 | Natural soundscapes & water sounds |  | True |
| sea_waves | 40 | 8 | 8 | 8 | 8 | 8 | 11 | Natural soundscapes & water sounds |  | True |
| crackling_fire | 40 | 8 | 8 | 8 | 8 | 8 | 12 | Natural soundscapes & water sounds |  | True |
| crickets | 40 | 8 | 8 | 8 | 8 | 8 | 13 | Natural soundscapes & water sounds | non-vocal | False |
| chirping_birds | 40 | 8 | 8 | 8 | 8 | 8 | 14 | Natural soundscapes & water sounds | vocal | False |
| water_drops | 40 | 8 | 8 | 8 | 8 | 8 | 15 | Natural soundscapes & water sounds |  | False |
| wind | 40 | 8 | 8 | 8 | 8 | 8 | 16 | Natural soundscapes & water sounds |  | False |
| pouring_water | 40 | 8 | 8 | 8 | 8 | 8 | 17 | Natural soundscapes & water sounds |  | False |
| toilet_flush | 40 | 8 | 8 | 8 | 8 | 8 | 18 | Natural soundscapes & water sounds |  | False |
| thunderstorm | 40 | 8 | 8 | 8 | 8 | 8 | 19 | Natural soundscapes & water sounds |  | False |
| crying_baby | 40 | 8 | 8 | 8 | 8 | 8 | 20 | Human, non-speech sounds |  | True |
| sneezing | 40 | 8 | 8 | 8 | 8 | 8 | 21 | Human, non-speech sounds |  | True |
| clapping | 40 | 8 | 8 | 8 | 8 | 8 | 22 | Human, non-speech sounds |  | False |
| breathing | 40 | 8 | 8 | 8 | 8 | 8 | 23 | Human, non-speech sounds |  | False |
| coughing | 40 | 8 | 8 | 8 | 8 | 8 | 24 | Human, non-speech sounds |  | False |
| footsteps | 40 | 8 | 8 | 8 | 8 | 8 | 25 | Human, non-speech sounds |  | False |
| laughing | 40 | 8 | 8 | 8 | 8 | 8 | 26 | Human, non-speech sounds |  | False |
| brushing_teeth | 40 | 8 | 8 | 8 | 8 | 8 | 27 | Human, non-speech sounds |  | False |
| snoring | 40 | 8 | 8 | 8 | 8 | 8 | 28 | Human, non-speech sounds |  | False |
| drinking_sipping | 40 | 8 | 8 | 8 | 8 | 8 | 29 | Human, non-speech sounds |  | False |
| door_wood_knock | 40 | 8 | 8 | 8 | 8 | 8 | 30 | Interior/domestic sounds |  | False |
| mouse_click | 40 | 8 | 8 | 8 | 8 | 8 | 31 | Interior/domestic sounds |  | False |
| keyboard_typing | 40 | 8 | 8 | 8 | 8 | 8 | 32 | Interior/domestic sounds |  | False |
| door_wood_creaks | 40 | 8 | 8 | 8 | 8 | 8 | 33 | Interior/domestic sounds |  | False |
| can_opening | 40 | 8 | 8 | 8 | 8 | 8 | 34 | Interior/domestic sounds |  | False |
| washing_machine | 40 | 8 | 8 | 8 | 8 | 8 | 35 | Interior/domestic sounds |  | False |
| vacuum_cleaner | 40 | 8 | 8 | 8 | 8 | 8 | 36 | Interior/domestic sounds |  | False |
| clock_alarm | 40 | 8 | 8 | 8 | 8 | 8 | 37 | Interior/domestic sounds |  | False |
| clock_tick | 40 | 8 | 8 | 8 | 8 | 8 | 38 | Interior/domestic sounds |  | True |
| glass_breaking | 40 | 8 | 8 | 8 | 8 | 8 | 39 | Interior/domestic sounds |  | False |
| helicopter | 40 | 8 | 8 | 8 | 8 | 8 | 40 | Exterior/urban noises |  | True |
| chainsaw | 40 | 8 | 8 | 8 | 8 | 8 | 41 | Exterior/urban noises |  | True |
| siren | 40 | 8 | 8 | 8 | 8 | 8 | 42 | Exterior/urban noises |  | False |
| car_horn | 40 | 8 | 8 | 8 | 8 | 8 | 43 | Exterior/urban noises |  | False |
| engine | 40 | 8 | 8 | 8 | 8 | 8 | 44 | Exterior/urban noises |  | False |
| train | 40 | 8 | 8 | 8 | 8 | 8 | 45 | Exterior/urban noises |  | False |
| church_bells | 40 | 8 | 8 | 8 | 8 | 8 | 46 | Exterior/urban noises |  | False |
| airplane | 40 | 8 | 8 | 8 | 8 | 8 | 47 | Exterior/urban noises |  | False |
| fireworks | 40 | 8 | 8 | 8 | 8 | 8 | 48 | Exterior/urban noises |  | False |
| hand_saw | 40 | 8 | 8 | 8 | 8 | 8 | 49 | Exterior/urban noises |  | False |
