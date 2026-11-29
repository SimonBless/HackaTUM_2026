# Results — overnight run, 28 Nov 2026

Frozen encoders only (fine-tuning is a separate track). All numbers are top-1 label-transfer accuracy at clip level
(nearest class text), unless stated. Labels are used only for scoring and for the runs marked *paired* (references).
Full tables: `results/summary.md` / `results/summary.csv` (≈2,000 runs); raw JSONs in `results/`.

**Claim boundary.** "Bridge" methods use a general-purpose CLAP (trained on web audio–text, not on our animal tasks)
and free row-aligned pairs (the same clip through two audio encoders, the same string through two text encoders).
They use **no task-specific audio–text pairs and no labels**. ESC-50 is excluded from bridge claims: CLAP was very
likely trained on it (95% zero-shot).

## 1. Headline: held-out results (50 null runs each)

Zebra finch held-out = birds never seen when fitting (bird-disjoint split). Methods are deterministic, so seeds give
identical numbers.

| Dataset | Chance | CLAP zero-shot (centred) | Best bridge | Paired ceiling (all pairs, whitened audio) |
|---|---|---|---|---|
| Zebra finch, 11 call types | 9.1% | 27.2% | **33.8%** pseudo-label Procrustes, animal2vec → CLAP text, rich_v2 | 86% (BirdMAE-L, fit split) |
| MeerKAT, 7 call types | 14.3% | 18.1% | **25.0%** pivot, BEATs → CLAP audio → CLAP text (+ Qwen3 text pivot) | 70% (BirdMAE-L, fit split) |

- **Pivot**: fit a map from the animal encoder to CLAP audio on the same clips (no labels), then score against
  CLAP text. Optionally map Qwen3 text into CLAP text via the same strings.
- **Pseudo-label Procrustes**: CLAP zero-shot labels the most confident clips; those (clip, class text) pairs fit an
  orthogonal map from the animal encoder into the text space.
- Both pass the decision-7 gate (above chance, p < 0.05 vs random rotations and shuffled text) on held-out data.
- The gain over a fair CLAP baseline is about 7 points on both datasets.
- **Centring is essential.** Without subtracting each side's mean, pivot and CLAP zero-shot fall to about 11% on
  zebra finch. The earlier "CLAP zero-shot 12%" numbers were uncentred.

**Other datasets** (fit split, 3 seeds, 50 nulls, from the bridge agent's confirmation; `results/summary/pivot.md`):

| Dataset / text set | Chance | CLAP zero-shot (centred) | Best pivot | Best pseudo |
|---|---|---|---|---|
| Watkins, 31 species / descriptions_v1 | 3.2% | 12.1% | 16.9% | 20.0% (BEATs → Qwen3-4B) |
| Animal mix, 84 classes / descriptions_v1 | 1.2% | 16.1% | 15.8% | 19.2% (BEATs → Qwen3-4B) |

Pivot wins on zebra finch; pseudo-label Procrustes wins on MeerKAT, Watkins and the 84-class mix. On zebra finch
(acoustic_v2) the CLAP pseudo-labels are only 30% correct, yet the animal encoder fitted on them reaches 35%.

**A different bridge model does not help.** CLAP2-large as the bridge (its own audio and text towers, centred) is
weaker than LAION larger_clap_general: held-out zebra finch 18.6% zero-shot / 24.8% best bridge, MeerKAT 20.5% / 20.0%.
On animal sounds (27 call types, fit split) its pseudo-label bridge reaches 38.6% (AVES, rich_v2) vs 25.4% zero-shot.

**Label-free model selection** (mutual-kNN, OT/GW cost between mapped audio and texts): mutual-kNN correlates weakly
with accuracy across bridge variants (mean Spearman +0.24), not strongly enough to pick a configuration without labels.

## 2. Fully unpaired alignment (GeoWarP, cluster-to-class matching)

Essentially at chance on all animal encoder × text encoder pairs.

| Setting | Result |
|---|---|
| ESC-50, BEATs ↔ Qwen3-4B, GeoWarP | 1.4–1.9% (chance 2.0%) |
| Zebra finch / MeerKAT, BEATs, BirdMAE-L, animal2vec ↔ Qwen3-4B, GeoWarP | at chance, 3 seeds each |
| Positive control: CLAP audio ↔ CLAP text, ESC-50, GeoWarP | 19.1% (chance 2%), but fragile: other cluster counts / text sets fall back to chance |
| Best unpaired lead: zebra finch, AVES layer 3 ↔ Qwen3-4B, cluster matching (m=3) | 16–17% on fit and held-out (chance 9.1%), only 2 of 5–7 seeds pass the gate |

**Why it fails (geometry screen, 160k configurations, `results/screen/`).** At class level the true class matching
agrees with the audio geometry far better than a random one (zebra finch z ≈ 3–5, ESC-50 z ≈ 20), but a *wrong*
matching fits even better in 100% of zebra-finch and MeerKAT configurations and 97.5% of ESC-50 ones. The problem is
not that there is no shared structure; it is that the structure does not identify the matching.

**More classes do not help** (84-class animal mix, random subsets, mean over 3 draws):

| Classes | CLAP↔CLAP GeoWarP | BEATs↔Qwen3 GeoWarP | BEATs↔Qwen3 paired ceiling |
|---|---|---|---|
| 5 (chance 20%) | 52% | 1% | 91% |
| 10 (10%) | 21% | 14% | 85% |
| 20 (5%) | 8% | 5% | 81% |
| 40 (2.5%) | 3% | 2% | 78% |

Even the positive control loses identifiability as the class count grows.

## 3. What a linear map can do (paired references)

Pairs-per-class curve, Qwen3-4B text (mean over 3 seeds; `wx64` = audio whitened after PCA 64):

| Dataset, encoder | 1 pair/class | 5 pairs/class | All pairs | All pairs, wx64 |
|---|---|---|---|---|
| Zebra finch, BirdMAE-L | 45% | 56% | 68% | **86%** |
| MeerKAT, BirdMAE-L | 22% | 31% | 46% | **70%** |
| ESC-50, BirdMAE-L | 39% | 58% | 76% | **85%** |

Whitening helps only with many pairs; with one pair per class it hurts.

## 4. What did not help the bridge

- Combining encoders (animal2vec + AVES [+ BEATs], 256-d each): 32.6% / 23.6% held-out, below the best single encoder.
- Pseudo-label fraction 0.1–1.0: flat. Self-training rounds: lower on average (25% vs 29%).
- LLM-generated descriptions (30 per class, Qwen3-8B): 39.6% on fit but 28.6% held-out for zebra finch → overfits.
- Qwen3-Embedding-8B text: no gain over 4B in the bridge.
- Anchors (k known classes) lift only their own classes; nothing transfers to unknown classes.

## 5. Text and encoder findings

- Text sets: free-text descriptions line up with audio geometry far better than "a sound of X" templates;
  `rich_v2` (acoustic + context + descriptions) is best in the screen on ESC-50 and zebra finch, `descriptions_v1` on
  MeerKAT. Acoustic-only text works best for the pivot.
- Encoders: on zebra finch AVES and BirdMAE are strongest; animal2vec is weak on ESC-50 (animal-only pretraining) but
  the best pivot / pseudo source on zebra finch.
- MeerKAT is the hardest dataset everywhere (k-means purity 0.29, chance 0.14).

## 6. Caveats

- All configuration choices were made with labels on the fit split (exploratory). Held-out numbers above are the
  ones to quote; there was no single frozen config chosen before seeing held-out results.
- Watkins accuracies are inflated (cuts of one recording in both splits; sample rate predicts species at 43%).
- Several hand-written / LLM descriptions (Watkins dolphins, giant otter calls, zebra finch thuk/tuck/whine) were
  written from memory and need a human check (`configs/descriptions_v2/`, `configs/descriptions_v3/`).

## 7. Next steps (suggested)

1. Freeze one bridge config per dataset and apply it to the unlabelled MeerKAT clips; build viewer pages
   (`scripts/make_viewer.py`) from the confirmation runs (they store per-clip predictions).
2. Use bridge pseudo-labels as the starting point for the fine-tuning track instead of random initialisation.
3. Report the unpaired negative result together with the identifiability analysis; it is a finding, not a failure.
