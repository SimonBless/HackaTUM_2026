# Bag of words per dataset

The text inputs we embed. One folder per dataset (names as in `~/datasets/wbs` and `~/embeddings/audio`). Every
entry is a single word or at most two words ("begging call"). Since the embeddings are aligned to *audio* (GeoWarP,
audio = X, text = Y), every word should name something that could be heard: a behaviour, a feeling or
communicative message, a sound type, or a caller role that changes the voice (pup, piglet). No objects, places or
predators (net, boat, fish, burrow, hawk): they have no audio counterpart and act as outliers in the matching.

## Structure (revised 2026-11-28)

```
core.yaml                   ranked concepts shared by all species (fear, aggression, alarm, affection, play, ...)
<dataset>/labels.yaml       the dataset's labels (hand-written)
<dataset>/specific.yaml     ranked species-specific behaviours, sound types and caller roles (hand-written)
<dataset>/words_N.yaml      GENERATED from the three files above (do not edit)
<dataset>/eval.yaml         optional free-form phrases for reading results (dolphinfree only)
core_example.yaml           NOT used or embedded: a pool of context words (mate, male, mother, nest, tree, ...)
```

`pipeline/preprocessing/scripts/build_bow_lists.py` writes `words_20 ... words_100`: the labels first, then core and
specific words alternating (core first), each in its own ranked order, skipping words already in the list; when one
source runs out the other fills up. So every list is about half core, half specific, and the lists are nested.
After editing a source, rebuild (`python3 pipeline/preprocessing/scripts/build_bow_lists.py`); the test
`pipeline/preprocessing/tests/test_bow_lists.py` fails if a generated file is out of date.

**core_example.yaml** collects the words the audibility rule keeps out: kin and partners (mate, mother, infant),
sex and age (male, female, juvenile), social roles, groups, body states, resources, threats, places and times
(`shared`), plus per-dataset examples (`datasets`: tree and canopy for the macaques, burrow for meerkats, cave for
the bats, ...). The builder ignores it. Use it for ablations (do context words help or hurt the alignment?) or move
single words into a `specific.yaml` when the dataset actually labels them (caller sex or age).

**core.yaml** holds only concepts that plausibly occur in the vocalisations of every species covered here (birds,
bats, meerkats, dogs, otters, pigs, dolphins), ranked from the most basic (arousal, valence) down. Species-specific
behaviours (hunting, rooting), sound types (whistle, bark, song) and young-animal words (pup, chick, piglet) go into
`specific.yaml`. "mother" and "infant" are deliberately not in core: no dataset labels a mother's calls, and caller
age is covered per species. A shared core makes datasets comparable and gives the ablations labels + core,
labels + specific, and both.

## Folders

| Folder = dataset in `~/datasets` | Animal(s) | Labels in the data |
|---|---|---|
| `zebra_finch` | zebra finch | manifest `~/embeddings/manifests/zebra_finch.parquet`, column `call_type` |
| `meerkat` | meerkat | manifest `meerkat.parquet`, column `call_type` |
| `egyptian_fruit_bat` | Egyptian fruit bat | `raw/Annotations.csv`, column `Context` (int → name, below) |
| `animal_sounds` | dog + giant otter | manifest `animal_sounds.parquet`, column `call_type` (filter by `species`) |
| `barkopedia_activity` | dog | `train/train_label.csv` + `validation/valid_labels.csv`, column `activity` (strip, lower-case) |
| `soundwel` | pig | `data/raw-00000-of-00001.parquet`, column `Context` |
| `dolphinfree` | short-beaked common dolphin | `~/datasets/wbs/dolphinfree`, field `behavior_label` (`attraction to the boat` → curiosity) |

Not covered: every other dataset (species labels only or a single animal class), catmeows (3 contexts, not
written yet), macaque and killer whale in `animal_sounds` (one call type / presence only). All labels of every
dataset: [`labels_by_dataset.md`](labels_by_dataset.md).

## Files per folder

Each file is a plain YAML list of strings, no duplicates; every string is one model input. Quote entries that
YAML would read as booleans or null (`"yes"`, `"no"`).

| File | Contents |
|---|---|
| `labels.yaml` | the labels only: one short word per class (the dataset label, or the feeling/message behind it) |
| `specific.yaml` | ranked species-specific words; at least enough to fill `words_100` together with core |
| `words_20.yaml` | generated: the labels + core/specific words, 20 in total |
| `words_30.yaml` ... `words_100.yaml` | generated: the first 30 / 40 / 50 / 100 entries of the same merged list |
| `eval.yaml` | optional, not part of the nested lists or of the embedding plan: free-form phrases for reading results after alignment (so far only `dolphinfree`: primitive "dolphin speech" such as "me hungry", "follow me"); embed with `--lists eval` |

- `animal_sounds` mixes two species: its labels are the dog bark contexts (aggression, contact, playing) plus
  alarm, threat, submission, and the giant-otter call types; `specific.yaml` covers both (barking, humming,
  wavering scream, swimming, pup, cub).
- `soundwel` has 19 labels, so `words_20` adds only one word ("fear").
- `dolphinfree` has 5 labels; `specific.yaml` starts with the sound types (whistle, click, echolocation, buzz,
  burst pulse), then dolphin behaviours (hunting, fleeing, investigation, synchrony, ...).

## Dataset notes

- **zebra_finch**: `Di` (distress) has only 18 clips. Held-out split is bird-disjoint.
- **meerkat**: rows with `call_type == ""` are 2,000 unlabelled demo clips; `oth`, `eating`, `synch`, `beep` are
  excluded (`configs/class_names.yaml`).
- **egyptian_fruit_bat**: `Context` codes: 0 Unknown, 1 Separation, 2 Biting, 3 Feeding, 4 Fighting, 5 Grooming,
  6 Isolation, 7 Kissing, 8 Landing, 9 Mating protest, 10 Threat-like, 11 General, 12 Sleeping. No words for
  Unknown and General (no specific message). Labels are per file; 832 files have several contexts. Context is
  confounded with treatment, period and age (Isolation = pups only). Calls peak around 11.6 kHz: prefer BirdMAE
  or time-expansion.
- **animal_sounds**: giant otter classes without a clear message have no label: hah, whistle, double whistle,
  short hum, underwater call, ascending/wavering scream and the three "gradation" classes.
- **barkopedia_activity**: no label for `rest` (no message). Labels come from a vision-language model, manually
  verified. The `environement` (sic) column is a place and is not covered.
- **soundwel**: call-type codes (`Call Type (Freq)`: LFt, HFs, ...) are acoustic and undocumented, so no words.
  Valence and age are almost fixed per context. LongIsolation mixes isolation (963 calls, negative) with the
  reunion phase (590, positive).
- **dolphinfree**: labels are the visually observed behavioural state of the *group* during a whole 1-min file
  (not a single caller, no times inside a file). `behavior_label` is set only when one state has 100 %: 187 of
  392 files (travelling 96, attraction to the boat 49, socialising 19, foraging 13, milling 10); the other files
  are mixed (percentages in `original.behaviour_percent`) or unobserved (63, e.g. lunch breaks). `attraction to
  the boat` is worded as `curiosity` (the message behind it). Confounds: recordings come from playback
  experiments (beacon signals may be audible when `activation_sequence = during`), and pure foraging occurs only
  in before/during sequences, never in controls. Native rate 256/512 kHz: at 16/32 kHz the encoders keep the
  whistles but lose most of the click energy.
