# Audit: do the sperm-whale word vocabularies contain anything that makes sense for sperm whales?

2026-11-29. Independent audit by a separate agent that was not told the main session's conclusions; this file holds
its report text (the agent could not write report files itself). CPU only, nothing existing was modified. Reproduce:
`PY=~/miniconda3/envs/hk-text/bin/python; $PY -s pools.py && $PY -s audit.py && $PY -s handread_top100.py`

## Bottom line

The vocabularies describe what the recordings sound like to CLAP (wet, crackling, ticking noise) and nothing
else. There is no sign of whale meaning, and CLAP does not recognise the clips as a whale.

- Well above chance: water words (`water`, `dive`, `swim`, `sea`, many "water ..." compounds), 5.9 times the pool
  rate, 560 of 1,680 lists significant after correction. A weaker click-like signal (`crackle`, `drip`, `clock`,
  `staccato`, `tack hammer`, `clickety-click`, `tap`, `tick`), 2.4 times, 112 lists significant.
- Absent: rhythm / counting / code (1.0 times), communication (1.3 times, no list significant), social and
  behavioural meaning (0.34 times, no list significant).
- The water signal is a recording signal: the dolphin recordings get it more strongly, and cooking words (`fried`,
  `fry`, `boil`, `cook`), meant as a placebo, are enriched 3.4 times too. `whale` is 20,054th of 20,751 words by
  closeness to the mean clip and appears in 15 of 1,680 lists.
- The whale audio model adds little: the same clips through a dolphin-whistle model give lists that share 63 % of
  their words.
- A typical 100-word list holds 6.6 words meeting any criterion (3.1 expected). About 45 of the 100 commonest words
  have no link to the sound that I can see.

## What was tested

- Lists: 1,680 = 2 prompts x 3 pools x 10 maps x 28 method/size settings, from the dashboard `vocab.json`
  (sha256 in `summary.json`). The file gained two maps (`mlp2`, `mlp2_nce`) during the audit. `mlp` and `ridge`
  give identical lists.
- Criteria: `criteria.py`, written before any list was opened. A click-train acoustics, B rhythm / count / code,
  C communication, Dm marine setting, Da the animal, E social and behavioural meaning; contrasts G other sound
  words, M machines, F food.
- Test: one-sided hypergeometric per list and category against the list's own pool; family of 16,800 tests;
  Benjamini-Hochberg q < 0.05 and Bonferroni.
- Pools: `wn` 20,751 words, `wn_freq` 5,658; `wn_rel` rebuilt exactly from the stored mapped embeddings.
- Controls: dog, zebra finch, meerkat, dolphin, and the whale clips through `openwhistle_w2v2`; 1,008 matched
  configurations.

## Results

| Category | Base rate in `wn` | Hits / expected | Ratio | Lists q<0.05 | Lists Bonferroni |
|---|---:|---:|---:|---:|---:|
| A click-train acoustics | 0.39 % | 2,574 / 1,057 | 2.43 | 112 | 2 |
| B rhythm / count / code | 0.69 % | 1,530 / 1,525 | 1.00 | 1 | 0 |
| C communication | 0.70 % | 1,781 / 1,347 | 1.32 | 0 | 0 |
| Dm marine setting | 0.43 % | 4,855 / 820 | 5.92 | 560 | 105 |
| Da the animal itself | 0.12 % | 1,142 / 350 | 3.26 | 23 | 0 |
| E social / behavioural | 0.79 % | 408 / 1,199 | 0.34 | 0 | 0 |
| HOW (A or B) | 1.06 % | 4,097 / 2,552 | 1.61 | 33 | 1 |
| SOURCE (Dm or Da) | 0.55 % | 5,997 / 1,170 | 5.12 | 565 | 95 |
| MEANING (C or E) | 1.45 % | 2,188 / 2,475 | 0.88 | 0 | 0 |
| ANY | 3.03 % | 12,022 / 6,081 | 1.98 | 276 | 9 |
| contrast G other sounds | 0.83 % | 2,919 / 1,381 | 2.11 | 132 | 0 |
| contrast M machines | 0.73 % | 1,494 / 1,001 | 1.49 | 20 | 0 |
| contrast F food | 0.63 % | 4,699 / 1,378 | 3.41 | 359 | 87 |

- 1,570 of 16,800 primary tests pass at q < 0.05, 212 pass Bonferroni; 731 lists pass on at least one category,
  134 on anything other than the water categories.
- Eight maps of the brief (1,344 lists): A 95, Dm 428, Da 20, HOW 29, SOURCE 435, ANY 226, B 1, C 0, E 0, MEANING 0.
- The counts overstate the evidence: lists share words and the hits come from few words (A 39 distinct, Da 9).
  One test per prompt x pool x map cell (60 cells): A 27, Dm 45, HOW 17, ANY 38, B 3, C 1, E 0, MEANING 0.
- Single words only: Dm 5.7 times but 102 lists; A 2.4 times and 35 lists.
- False matches of the rule (left unchanged): `so-called`, `ion exchange`, `electric current`, `double bogey`,
  `rhythm method`, `break seal`.
- Pass rule: Dm passes; A does not exceed the contrasts; B, C, E, MEANING fail; Da is `fish` (74 % of hits).

### Relevant words actually selected (number of lists)

- A: crackle 280, drip 248, clock 236, staccato 212, tack hammer 210, crack 208, cracked 205, telegraph form 182,
  tap 98, clickety-click 95, snap 85, telegraph 78, rattle 63, click 54, tick 45, woodpecker 27, typing 16.
- B: timing 267, double 228, one-third 157, two 139, repeated 112, regularity 89, cycle 85, rhythmic 41, pattern 38.
- C: telegraphy 446, so-called 358 (false match), telegraph form 182, consonant 141, speak 96, tongue 92.
- Dm: water 977, watering place 500, dive 375, water fountain 279, water level 276, swim 243, sea 87, underwater 45.
- Da: fish 849, fresh fish 167, creature 37, animal 29, blubber 16, whale 15 (all in `word/wn/splice`).
- E: all together 94, solidarity 64, imitation 53, grandmother 38.

### Which settings do best

| Factor | Click acoustics (A) | Marine setting (Dm) |
|---|---|---|
| Prompt | `word` 2.7, `sound` 2.1 | `sound` 6.4, `word` 5.4 |
| Pool | `wn` 2.8, `wn_freq` 2.6, `wn_rel` 2.2 | `wn` 8.5, `wn_freq` 6.1, `wn_rel` 3.8 |
| Prompt x pool | `word/wn` 4.9, `word/wn_freq` 3.8, `sound/wn_rel` 3.3, `sound/wn` 0.65 | `sound/wn` 9.0, `word/wn` 7.9 |
| Map | `clap` 3.2 best, `procrustes` 1.6 worst | about 6.5, except `procrustes` 3.9, `res_nce_only` 2.7 |
| Method | `knn_vote` 3.1, `facility` 3.1, `splice` 2.0 | `ot_mass` 11.6, `splice` 4.0 |
| Size | 200: 63 of 360 lists pass; 50: 5 of 360 | 50 words 8.8, 200 words 5.5 |

Best lists:
- `sound/wn_rel/clap/knn_vote/200` (A, 10 against 1.6, Bonferroni p = 0.006): telegraph form, crack, cracked,
  cracking, crack up, clickety-click, tick, telegraph, crackle, patter.
- `word/wn/res_nce_only/knn_vote/200` (A, 8 against 0.78, Bonferroni p = 0.019): staccato, tack hammer, crackle,
  drip, tap, typing, beating, clock.
- `sound/wn/rrr32/ot_mass/200` (Dm, 24 against 0.86): water and 14 "water ..." compounds, arabian sea, swim,
  swimming, dive, sea, tide, submerge, plunge, underwater.
- `sound/wn_freq/procrustes/ot_mass/200` (only B list at q < 0.05): double, timing, repeated, three, one-third,
  four, pair.

Real or noise: the lists are repeatable (rerun Jaccard 0.89 to 1.00; correlation with the other audio model 0.74
for A, 0.85 for Dm), but the factor differences rest on a handful of words. Dropping `crackle`, `drip` and `clock`
reverses the prompt ranking. Robust: `ot_mass` picks the most water words; `procrustes` and `res_nce_only` pick
fewer of everything; `word/wn` and `sound/wn_rel` hold the click-like words, `sound/wn` almost none.

### Whale-specific or generic

- Mean Jaccard of matched lists: dog 0.009, zebra finch 0.014, meerkat 0.022, dolphin 0.053 (random 0.007);
  same clips through the other audio model 0.50.
- Shared with dolphin (share of matched lists, whale / dolphin): water 61 / 44 %, rain 58 / 33, fish 57 / 35,
  dive 25 / 54, swim 15 / 45, boat 31 / 60, boil 25 / 34, cook 22 / 39.
- Of 1,231 words in at least 2 % of whale lists: 621 whale only, 224 whale and dolphin, 386 also land animals;
  relevant by the criteria 26, 21 and 19.

| Share of a list (matched) | Whale | Whale, other model | Dolphin | Meerkat | Zebra finch | Dog |
|---|---:|---:|---:|---:|---:|---:|
| A click acoustics | 1.20 % | 1.02 % | 0.56 % | 0.89 % | 0.94 % | 0.51 % |
| Dm marine setting | 3.04 % | 2.94 % | 5.39 % | 0.40 % | 0.19 % | 0.02 % |
| E social / behavioural | 0.17 % | 0.22 % | 0.26 % | 0.78 % | 0.37 % | 0.80 % |
| MEANING (C or E) | 1.15 % | 1.13 % | 0.69 % | 1.81 % | 2.12 % | 1.31 % |
| F food (contrast) | 2.62 % | 2.41 % | 4.06 % | 0.72 % | 0.19 % | 0.21 % |

Click enrichment relative to each run's own pool: whale 2.4, meerkat 2.7, dolphin 2.4, zebra finch 2.1, dog 1.7.

### The commonest words

water 58 %, rain 52 %, fish 51 %, watch 47 %, sizzle 42 %, fried 41 %, electricity 41 %, solve 40 %,
electroshock therapy 39 %, sizzling 37 %, rain dance 35 %, insect 34 %, bug 33 %, cling 32 %, nozzle 32 %,
bicycle 32 %, reproducible 31 %, buzz 31 %, subject 31 %, drown 31 %.

Reading of the top 100 (`handread_top100.csv`, post hoc and subjective): 21 wet or aquatic, 13 crackle (frying,
electrical), 12 ticking or clicking things, 2 insects, 7 other sound words, 45 with no visible link. They share
the texture of a noisy underwater click recording. Rank by closeness to the mean clip, of 20,751: crackle 2nd,
clickety-click 17th, tick 215th, fish 1,057th, water 1,455th, click 3,469th, underwater 9,401st, sea 15,086th,
ocean 17,157th, whale 20,054th.

## Limitations

- The pool cannot name the animal: `sperm whale`, `dolphin`, `cetacean`, `squid`, `coda`, `echolocation`,
  `hydrophone`, `morse code`, `pod` are not in it.
- The criteria are one person's word lists, cover 3 % of the pool and miss `sizzle`, `watch`, `rain`, `spark`.
- Food is not a clean placebo in the whale run; in dog, meerkat and zebra finch it is at or below chance.
- Tests are not independent; one selection seed per configuration.
- Controls differ in audio model, window length and dataset size; four whale maps have no control.
- No audio was listened to; DSWP has no labels, so no check against coda type, click count or rhythm.
- The "nearest to the mean clip" numbers use the `sound`-prompt ranking for both prompts.
