# Animal-vocalization datasets: what we have (measured) and what exists (survey)

*Merged 2026-11-28. **Part A** is our measurement of every dataset in `~/datasets` (scripts and summaries in
`analysis/dataset_inspection/`). **Part B** is the original deep-research survey of open datasets, unchanged. The section
below lists where they disagree. Encoders: [encoder doc](audio-encoders-deep-research.md); method: [alignment doc](alignmen-methods-deep-research.md).*

## Where the survey (Part B) and our measurements (Part A) differ

| Dataset / topic | Survey says | Measured locally | Consequence |
|---|---|---|---|
| MeerKAT | 66,398 fully labelled files, 8 vocal + 3 non-vocal classes, ~59 GB audio | 384,592 clips, **66,397** with ≥ 1 event (one fewer than the README), 254,069 events; all 11 labels confirmed (`synch`, `beep` look like technical markers, `eating` is non-vocal); no individual/session IDs; zip is 24.8 GB | Agrees in substance. Random splits may leak recordings. |
| Egyptian fruit bat | Total hours "not verifiable"; access route unclear (indexed Zenodo copy restricted); labels: emitter, addressee, context | All 30 zips of the **figshare collection** (10.6084/m9.figshare.c.3666502, licence CC0 per figshare) are complete: 293,238 files, **151.4 h** (48.8 h annotated, 9.3 h voiced). Labels are per *file*; context is dominated by General/Sleeping (70 %) and confounded with treatment; only 43 % of rows have a certain emitter | Access is solved. Use the six behavioural contexts, balanced; split by bat/treatment. |
| Bat bandwidth (also `PLAN.md` Phase 1) | Resampling to 8–32 kHz loses most energy | Call energy peaks at a median of **11.6 kHz** (91 % above 8 kHz, 12 % above 16 kHz) | A 32 kHz encoder (BirdMAE) keeps 85–90 %; only 16/8 kHz encoders need time-expansion. |
| Watkins | ≈13,700 clips, ≈50 species, call-type strings for ≈84 % | We only have the **BEANS subset**: 1,670 unique clips, 31 species, species labels only; 25 audio files carry two different species; some train/test leakage; sample rate alone predicts species 43 % of the time | Deduplicate and resample before use; call types would need the full WHOI archive. |
| Giant otter | 441 recordings; 22 adult + 17 neonate types | 441 clips (plus 441 byte-identical copies), **21** call types, no adult/neonate field | Use metadata files only; class-level test. |
| NIPS4B birds | 87 classes, multi-label | Local `animal-sounds/birds`: 77 labels, **one label per file** (multi-label collapsed); "Aegcau_call" (111 files) is probably an export artefact | Not usable as is. |
| Orca | San Juan Island set: 9,600 × 3 s at 64 kHz, 3 classes | Local `animal-sounds/orca` is a different set: 594 × 4 s at 44.1 kHz, call / no_call | Presence/absence only. |
| Macaque coos | 7,285 coos, 8 callers, 24.4/44.1 kHz | Same. Sample rate is confounded with individual | Resample everything. |
| AnimalSpeak (`PLAN.md`: "have — many distinct texts") | — | Captions and URLs only, **no audio**; 894k rows, median 6 words; 0 meerkat, 11 zebra finch, 1 fruit-bat rows | Usable as a text pool only after taxon filtering; little overlap with our species. |
| iNatSounds-mini (`PLAN.md`: sanity check) | — | **Test split is a byte-identical copy of train**: 2,048 recordings, median 1 per species | Too thin per species; never use its "test". |
| Start order | `PLAN.md`: zebra finch, MeerKAT, Watkins | Part A §5 proposes **ESC-50 as a positive control first**, then zebra finch, a balanced MeerKAT subset, the bat contexts; Watkins only after deduplication | Decision for the team (`PLAN.md` open decisions). |
| Zebra finch | Not covered by the survey | 3,433 files (23.6 min), 11 call types, 45 birds; clean but tiny | Fast first call-type test. |

## Part A — Local datasets (measured 2026-11-28)


**How this was measured:**
- Durations come from the audio headers of **every** file, unless a row says "sample". Zip and parquet members were read in place; nothing was extracted or changed in `~/datasets`.
- Scripts and per-dataset summaries are in `analysis/dataset_inspection/<dataset>/` (see its README). Large per-clip tables (`clips.csv`, `*.parquet`) are written next to the scripts but git-ignored; rerun the scripts to regenerate them.
- The analysis env is conda `datainfo`: `conda env create -f environments/datainfo.yml`.
- Data stays in `~/datasets`; nothing from it is copied into the repo.

### 1. Overview

"Label levels" lists every label dimension. **Bold** marks the one closest to a *call type*.

| Dataset | Audio (unique) | Clips / files | Clip length (median; p5–p95) | Sample rate | Label levels | Call-type classes (≥100 ex.) | Text side |
|---|---|---|---|---|---|---|---|
| **Zebra finch** (Elie & Theunissen) | 23.6 min | 3,433 files (3,385 unique) | 0.15 s; 0.06–1.97 s | 44.1 kHz, 99 % stereo | **call type (11)**, bird ID (45), adult/chick, date (73), rendition | 10 of 11 | short English call names (Tet, Distance, Nest, Thuk, …) |
| **MeerKAT** | 1,068 h (184 h labelled) | 384,592 × 10 s clips; 254,069 events | events 0.105 s; p95 ≈ 0.6 s | 8 kHz mono | **call type (11 labels, ≈8 are vocal)**, focal flag | 11 (10 ≥ 1,000) | codes: cc, sn, soc, al, agg, mo, ld, … |
| **Egyptian fruit bat** (Prat et al.) | 151 h files; 48.8 h annotated (9.3 h voiced) | 293,238 files; 87,986 annotated (91,080 rows) | file 1.41 s; voiced 0.18 s per file | 250 kHz mono | **context (13)**, emitter (41 bats), addressee, pre/post behaviour, treatment (21) | 12 contexts ≥100, 8 ≥1,000 | behavioural contexts (Feeding, Fighting, Isolation, …) |
| animal-sounds / **giant otter** | 6.4 min | 441 (+441 duplicates) | 0.68 s | 96 / 48 kHz | **call type (21)** | 0 (9–32 each) | descriptive English names (bark, hum, whine, begging scream, …) |
| animal-sounds / dogs (Yin & McCowan) | 147.5 min | 693 bouts | 8.1 s; up to 179 s | 44.1 kHz stereo | individual (10), **context (3)**, sex, breed | 3 | aggression / contact / play |
| animal-sounds / birds (NIPS4B) | 48.3 min | 686 | 5.0 s | 44.1 kHz | species (58) × call/song/drum = 77 | 1 (suspect) | 6-letter species codes |
| animal-sounds / macaque | 42.5 min | 7,285 | 0.32 s | 24.4 / 44.1 kHz | individual (8), one call type (coo) | n/a | none |
| animal-sounds / orca | 39.6 min | 594 | 4.0 s | 44.1 kHz | call / no_call | n/a | none |
| **ESC-50** | 2.78 h | 2,000 | 5.0 s (fixed) | 44.1 kHz | **class (50)**, major category (5), fold | 50 × 40 | rich English class names |
| UrbanSound8K | 8.75 h | 8,732 | 4.0 s | 11 rates, mostly stereo | class (10), salience, fold | 10 | 10 class names (one animal class) |
| BEANS Watkins | 4.5 h | 1,670 unique | 1.73 s; 0.5–35 s | 30 rates, 600 Hz–166 kHz | **species (31)** | 1 (median 62) | common names of marine mammals |
| BEANS HumBugDB | 33.5 h | 9,294 unique | 5.1 s; 0.4–54 s | 8 / 44.1 kHz | species (14, mosquitoes) | 14 | abbreviated binomials |
| iNatSounds-mini | 11.1 h | **2,048** (test = copy of train) | 14.3 s; 3.4–50 s | 22.05 kHz | species (1,212); taxonomy via GBIF | 0 (median 1 per species) | scientific + common names |
| AnimalSpeak | **no audio** | 894,256 caption rows (URLs) | n/a | n/a | species (26k), free-text captions | n/a | **real captions** (median 6 words) |
| **Clotho v2.1** (downloaded 2026-11-29) | 37.1 h | **5,929** (dev 3,839 / val 1,045 / eval 1,045) | 22.5 s; 15–30 s | 44.1 kHz | none (general sounds, Freesound) | n/a | **5 human captions per clip** (the audio analogue of MS COCO) |

### 2. Call-type datasets (the core of the project)

#### 2.1 Zebra finch
All 3,433 WAVs were decoded.

**Audio**
- 44.1 kHz PCM_16. 3,408 files are stereo, with two genuinely different microphones (channel correlation about 0.39); 25 are mono.
- Durations: min 0.033 s, median 0.154 s, mean 0.41 s, p95 1.97 s, max 15.7 s.
- Single calls: 2,966 files, median 0.127 s.
- Sequences ("seq" in the name): 467 files, median 0.65 s. These are all Begging files, 183 Nest files and 10 Whine files.

**Labels**
- Clip-level and single-label.
- Call type is the only acoustic label. One sparse sub-level exists: Nest → Kakle (58) / Ark (9).

| Code | Call type | Files | Birds | Median dur. | Note |
|---|---|---|---|---|---|
| Te | Tet | 613 | 24 | 0.10 s | |
| DC | Distance | 607 | 25 | 0.20 s | |
| Ne | Nest | 580 | 20 | 0.11 s | 183 are sequences |
| Th | Thuk | 301 | 12 | 0.07 s | |
| Be | Begging | 274 | 15 | 1.22 s | chicks; all sequences |
| Tu | Tuck | 240 | 13 | 0.07 s | |
| LT | Long tonal | 231 | 13 | 0.21 s | chicks |
| Ag | Wsst (aggressive) | 200 | 22 | 0.23 s | |
| So | Song | 192 | 13 | 1.95 s | males only |
| Wh | Whine | 175 | 15 | 0.25 s | |
| Di | Distress | 20 | 10 | 0.35 s | too few |

**Other levels**
- 45 bird IDs (33 adult, 18 chick; 6 appear as both), 73 recording dates, 240 bird × date sessions.
- Sex is not labelled. Song implies male (13 birds).

**Pitfalls**
- 48 exact-duplicate pairs, including one label conflict: HPiHPi4748 NestC-36 has the same audio as WhineC-08.
- Many spelling variants of the type codes, and about 41 names that don't parse cleanly.
- Sub-cuts of one recording (suffixes a/b/c). **Split by bird or session**, never randomly.

#### 2.2 MeerKAT (`MeerKAT_10s_2024-06-12.zip`)
All 384,592 label files were scanned.

**Audio**
- Every clip is 10 s at 8 kHz mono. PCM_16 for 353k clips, PCM_24 for 31k.
- 1,068 h in total. Only 66,397 clips (17 %, 184 h) contain at least one event.
- Clip IDs are random, and there is **no individual, group, date or session metadata**.

**Labels**
- Event-level, with on/off times and a focal / non-focal flag.
- Labelled clips are multi-event: median 2 events, max 69. 33 % contain at least 2 classes.
- 254,069 events in total.

"Clean 1 s" means the event is ≤ 1 s, not cut by the clip edge, and the 1 s window around it contains no event of another class.

| Label | Meaning | Events | Median dur. | Clean 1 s windows | …of which focal |
|---|---|---|---|---|---|
| cc | close call | 111,728 | 0.115 s | 91,184 | 49,232 |
| sn | short note | 67,387 | 0.037 s | 42,728 | 17,900 |
| soc | social | 24,219 | 0.216 s | 14,012 | 2,836 |
| oth | other | 13,946 | 0.13 s | 7,504 | 4,692 |
| al | alarm | 8,333 | 0.112 s | 5,896 | 2,584 |
| agg | aggression | 6,395 | 0.128 s | 3,207 | 1,464 |
| mo | move | 5,306 | 0.182 s | 3,230 | 1,506 |
| ld | lead | 832 | 0.201 s | 548 | 440 |
| synch | sync marker (*not a call*, inferred) | 9,989 | 1.26 s | 988 | 987 |
| eating | eating (non-vocal) | 3,779 | 1.02 s | 1,232 | 1,227 |
| beep | beep marker (*not a call*, inferred) | 2,155 | 0.30 s | 105 | 105 |

**Granularity:** about 8 vocal call types, with no sub-types or individuals. The imbalance is strong: cc makes up 44 % of events and ld 0.3 %.

**Pitfalls**
- sn events are very short (37 ms), so a 1 s window around one is mostly context.
- 11k events overlap another event, and 8.8k are truncated at a clip edge.
- No session IDs exist, so a random split may leak recordings.
- animal2vec was pretrained on this data (see the [encoder doc](audio-encoders-deep-research.md)).

#### 2.3 Egyptian fruit bat
All 30 zips are complete: 293,238 WAVs, matching `FileInfo.csv` 1:1.

**Audio**
- 250 kHz mono PCM_16.
- Files are recording windows: median 1.41 s, p95 3.7 s, max 47.8 s. 151 h in total.
- Each file holds a bout of syllables:
  - 953k syllables in total, median 86 ms each, 1–163 per file.
  - Gaps between syllables: median 83 ms.
  - Voiced time is only about 13 % of annotated file time.

**Labels**
- Per *file*, not per syllable. 832 files carry more than one context.
- **Context** (13 classes) is the only call-type-like label, and it describes *behaviour*:

| Context | Files | Context | Files |
|---|---|---|---|
| Sleeping | 32,786 | Separation | 499 |
| General (unspecified) | 28,956 | Grooming | 379 |
| Fighting | 7,833 | Kissing | 359 |
| Feeding | 6,668 | Unknown | 636 |
| Isolation (pups) | 5,665 | Landing | 16 |
| Mating protest | 2,261 | | |
| Biting | 1,753 | | |
| Threat-like | 1,019 | | |

- **Emitter:** 41 known bats, but only 43 % of rows have a certain emitter. Negative IDs mean "one of this pair". In Fighting only 8 % have a certain emitter.
- **Addressee and pre/post behaviour:** about 89 % of rows are "present → stay", so they are uninformative.

**Pitfalls**
- General and Sleeping make up 70 % of rows, and the largest-to-smallest class ratio is about 2000:1.
- Context is **confounded with treatment, recording period, channel and age**. For example, Isolation calls come only from pups.
- A cleaner subset is the six behavioural contexts (Biting, Feeding, Fighting, Isolation, Mating protest, Threat-like): about 25k files, balanceable by subsampling.

**Spectrum** (sample of 300 voiced segments)
- Energy peaks at a **median of 11.6 kHz** (10th–90th percentile 7.9–14.5 kHz), not at 40 kHz+.
- Fraction of call power above each frequency:

| Above | Fraction |
|---|---|
| 4 kHz | ≈100 % |
| 8 kHz | 91 % |
| 16 kHz | 12 % |
| 24 kHz | 1 % |

- So a **32 kHz encoder (BirdMAE) keeps about 85–90 %** of call energy. 16 kHz encoders (AVES, BEATs) keep about 9 %, unless the audio is time-expanded 2–4×. animal2vec at 8 kHz keeps under 0.1 %.

#### 2.4 Smaller call-type sets (`animal-sounds`)

**Giant otter**
- 441 calls (each file has an exact duplicate whose name contains a space; use the metadata files only).
- 21 call types with descriptive names, 9–32 each:
  - contact call, begging scream, snort, hum, growl, bark, whine, whistle, isolation call, suckling call, …
  - plus "gradation" intermediates.
- No individual labels. Too small for sample-level GeoWarP, but well suited to a **class-level** test.

**Dogs**
- 693 bark bouts from 10 individuals × 3 contexts: aggression 99, contact 385, play 209.
- Long files (median 8 s). Stereo.
- One empty file, and filename typos.

**Birds (NIPS4B)**
- One label per file, although the original is multi-label.
- "Aegcau_call" holds 111 files and is probably an artefact of how the labels were exported.
- Median 7 files per class. **Not usable as is.**

**Macaque**
- 8 individuals, one call type (coo).
- Sample rate is confounded with individual. Identity only, so no text side.

**Orca:** call vs no_call only.

The README's `egyptian_fruit_bat` and `zebra_finch` configs are not present locally. We have the original datasets instead.

### 3. Species- and sound-class datasets

**ESC-50 (`ashraq/esc50`)**
- 2,000 clips of exactly 5 s: 50 classes × 40 clips, 5 folds, 5 major categories.
- 12 animal classes: dog, rooster, pig, cow, frog, cat, hen, sheep, crow, chirping birds, insects, crickets.
- 377 clips have less than 4.5 s of non-silent audio (zero-padded).
- CC BY-NC 3.0.

**UrbanSound8K**
- 8,732 clips of ≤ 4 s, 10 classes (dog_bark is the only animal class), 10 folds.
- 11 sample rates, mostly stereo, mixed codecs.
- CC BY-NC 4.0.

**BEANS Watkins**
- 31 marine-mammal species with common names (20 toothed whales and dolphins, 6 baleen whales, 5 seals and walrus). 11–128 clips per species.
- **25 audio files carry two different species labels**, and some clips leak between train/test and train/valid.
- **Sample rate alone predicts the species 43 % of the time**, because 30 different rates are used. Deduplicate and resample everything before use.

**BEANS HumBugDB**
- Mosquito wingbeat tones: 12 species + "others" + "non-mosquito".
- Mixed taxonomic ranks, and some classes were recorded at only one sample rate.
- Poor fit for a text side.

**iNatSounds-mini (`mteb/INatSoundsMini`)**
- **The test split is byte-identical to train** (verified via md5), so there are only 2,048 recordings.
- 1,212 species, median 1 clip per species. 939 birds, 118 amphibians, 111 insects, 41 mammals, 3 reptiles.
- Recording-level weak labels; clips median 14 s.
- None of our target species, except a few *Canis* clips and one macaque species.

**Clotho v2.1 (`~/datasets/clotho`, webdataset `~/datasets/wbs/clotho`)**
- Zenodo record 4783391 (10 files, md5-verified, 6.6 GB); downloaded for the GeoWarP paper reproduction
  (`pipeline/alignment/README.md`), not for animal sounds.
- 5,929 clips of 15–30 s (mean 22.5 s), 44.1 kHz, official splits development / validation / evaluation; five captions
  per clip; Freesound metadata (keywords, sound id, licence) kept in the webdataset JSON (`original`).
- 14 file names collide after key sanitising; `src/hackatum/datasets/clotho.py` gives them the suffix `__2`.
- Captions: experimental, non-commercial use only, with attribution to Tampere University; audio: per-file Freesound
  licences. Freesound is also the source of ESC-50, so check for overlap before mixing the two.

**AnimalSpeak (`AnimalSpeak_limited.csv`)**
- 894k rows of captions plus audio URLs:
  - Xeno-canto 607k
  - iNaturalist 257k
  - Animal Sound Archive 16k
  - Watkins 14.6k (the richest captions)
- **No local audio**; the full set would be about 1 TB or more.
- Captions are short: median 6 words, and 198k are just the common name.
  - 98k name a specific call type ("flight call" 70k, alarm 24k, begging 7.5k, …).
  - Watkins rows carry real behaviour descriptions.
- Almost none of our species: 11 zebra finch, 0 meerkat, 1 Egyptian fruit bat, 4 giant otter, 2,633 orca (Watkins).
- CC BY-NC-SA, with per-recording licences.

### 3b. Datasets downloaded later (labels inventoried 2026-11-28, audio not yet measured)

Fetched by `scripts/download_datasets.py` (`~/datasets/MANIFEST.md`) or added later. Only their **labels** were
read, for the bag-of-words inventory (all labels per dataset: `configs/bag_of_words/labels_by_dataset.md`). Durations, sample rates and
duplicates have **not** been measured yet.

| Dataset | Animal | Label levels (classes) | Size | Notes |
|---|---|---|---|---|
| `catmeows` (Ludovico et al. 2020, Zenodo 4008297) | cat, 21 individuals, 2 breeds | **context (3)**: brushing, waiting for food, isolation; plus cat ID, breed, sex, owner, session in the filename | 440 meows + 43 extras (30 uncut sequences, 13 non-meow vocalisations) | "open access for scientific research and non-commercial purposes" (README) |
| `soundwel` (HF `oliveirabruno01/soundwel-pig-vocalizations`) | pig | **context (18)** / context category (17), **call type (6 codes: LFt, LFs, LFm, HFs, HFm, Mixed)**, valence (Pos/Neg), age (Piglet/Weaner/GrFinishing), sex, recording team (6) | raw 6,887 calls, train 1,392, test 337 (relation of raw to train/test not checked) | call-type code suffixes not documented locally; context `Run` has no call type; recording team may be confounded with context |
| `barkopedia_activity` (HF `ArlingtonCL2/Barkopedia_Dog_Act_Env`) | dog | **activity (8)**, environment (6 official + ~10 rare free-text values) | 12,480 train + 500 validation labelled; test zip without labels | labels made with a vision-language model, then manually verified (README); case variants in the raw CSV |
| `beans_next_t2_behavior` (HF `EarthSpeciesProject/BEANS-Next`, subset) | 543 species names (mostly birds; xeno-canto 880, iNaturalist 287) | **vocalization type**, free-text multiple-choice answers (268 distinct; Flight call 284, Alarm call 193, Begging call 153, …) | 1,167 t2-behavior questions; audio was still downloading (≈725 files) | CC BY-NC(-SA); median 1 question per species, so it is a long tail, not a class set |

### 4. Cross-cutting findings

1. **Only four local datasets carry call-type labels:** zebra finch (11), MeerKAT (≈8 vocal), giant otter (21) and fruit bat (13 behavioural contexts). *(Update: the later downloads in §3b add cat contexts, pig contexts + call types, dog activities and the BEANS-Next vocalization types.)* Everything else is species- or sound-class-level, identity-only, or presence/absence.
2. **No dataset has free-text descriptions with its audio.** The text side must come from label names expanded into many descriptions (PLAN Phase 2), or from AnimalSpeak captions, which needs downloading and has almost no overlap with our species.
3. **Sample rate leaks labels** in Watkins (43 %), macaque, HumBugDB and partly UrbanSound8K. Resample everything to the encoder rate before embedding.
4. **The natural unit is short.** Call-type datasets have median call lengths of 0.04–0.25 s, so a 1 s window is mostly context. Pooling only the voiced frames, or using shorter windows, may matter.
5. **Leakage-safe splits need IDs:** bird and session for zebra finch, bat and treatment for the fruit bats. MeerKAT has no IDs at all.
6. **Licences:** MeerKAT, ESC-50, UrbanSound8K and AnimalSpeak are non-commercial; zebra finch and giant otter are CC BY; the fruit bats are CC0.

### 5. What to test first (recommendation)

Suggested order:

| Step | Dataset | Why | Size for the test |
|---|---|---|---|
| 0, positive control | **ESC-50** | 50 balanced, semantically distinct, well-named classes; fixed 5 s clips; the text side is trivial. If GeoWarP or CKA finds nothing here, the pipeline is broken, not the biology. BEATs and AVES have seen similar audio. | all 2,000 clips |
| 1, first call-type test | **Zebra finch** | Clean single calls, 10 usable types, bird IDs for leakage-safe splits, fast to embed. Already the "start here" set in PLAN.md. | about 3.4k clips, 10 types (drop Distress) |
| 2, scale | **MeerKAT, class-balanced** | 8 vocal types with ≥ 548 clean 1 s windows each (≥ 1,464 for all but ld). Allows a balanced set of about 500–1,000 per class. | about 4–8k windows |
| 3, harder and confounded | **Fruit bat, six behavioural contexts** | Rich behavioural text, but per-file labels and treatment confounds. Use BirdMAE at 32 kHz, or time-expansion for the 16 kHz encoders. | about 6 × 1,000 balanced |
| class-level side test | **Giant otter** | 21 named call types; class means vs class texts as a small QAP. | 441 clips |

**Defer or skip:**
- Watkins, until deduplicated and resampled.
- iNatSounds-mini: too few clips per species, and the test split is a copy of train.
- UrbanSound8K: only 10 classes.
- HumBugDB.
- NIPS4B birds, macaque and orca from `animal-sounds`.
- AnimalSpeak audio, unless a later phase needs real captions.

---

## Part B — Literature survey of open datasets (deep research, unchanged)

*Original title: Open animal-vocalization datasets for unsupervised audio–text alignment*

### Executive comparison

For an unsupervised audio–text alignment study in which labels are held out for evaluation, the strongest matches are **MeerKAT** for terrestrial mammal call semantics, **OpenWhistle** for a clean labeled/unlabeled dolphin pairing, **MarmAudio** for large-scale primate vocalizations, **AnuraSet + U-AnuraSet** for an explicit labeled/unlabeled frog pairing, **InsectSet459** for broad insect species evaluation, and **CEB/NIPS4Bplus** for songbirds. These resources combine genuinely downloadable audio with useful evaluation labels and enough acoustic diversity to make representation/alignment results meaningful. citeturn312016search2turn110935view2turn524087view1turn158029search8turn110935view1turn164642view1

“Open” is not uniform across these collections. Zenodo, Hugging Face and the Max Planck Edmond repository generally permit direct research downloads, but some source-derived collections retain recording-level licenses; BirdCLEF requires a Kaggle account and competition-rule acceptance for access; ChiroVox mixes open and contributor-consent records; and some bat or behavioral metadata require author requests for identities or ordering. citeturn892941search3turn164642view0turn109616search1turn312016search2

| Taxon / dataset | Audio amount | Sample rate | Useful evaluation labels | License / terms | Access and size | Representative papers / use |
|---|---|---|---|---|---|---|
| **Meerkat — MeerKAT: Meerkat Kalahari Audio Transcripts** | 384,592 × 10-s files; **1,068 h total**, of which 66,398 files / **184 h fully labeled** | Distributed files standardized to **8 kHz, 16 bit**; originals include 8-kHz collars and 48-kHz boom microphones | **8 vocalization classes**: close, short-note, social, alarm, aggressive, move, lead, other; 3 non-vocal/event classes; “focal” flag for focal vs nearby animal. Individual identity is deliberately removed from public filenames but can be requested. | **CC BY-NC 4.0** in the peer-reviewed data-availability statement | Direct from Max Planck **Edmond**; about **59 GB audio / 61 GB including labels** | Schäfer-Zimmermann et al., *Methods in Ecology and Evolution*; underlying field material also used in Demartsev et al. studies of collective communication. citeturn312016search0turn312016search2turn524087view4 |
| **Bottlenose dolphin — OpenWhistle** | **31,780 unlabeled sequences, 114.284 h**, estimated ≈180k whistles; separate **8,354 expert-labeled whistles** | Public pretraining corpus **96 kHz mono**; benchmark models also use 44.1-kHz versions in some experiments | Labeled subset: **10 whistle contour types**: 7 signature-whistle types + 3 non-signature types. Important: a signature-whistle *type is not necessarily caller identity* because dolphins can imitate one another | **CC BY 4.0** | **Hugging Face**, direct; repository file-size total was not exposed in the indexed dataset card, so download size is **not independently verified here** | Mustun et al., *OpenWhistle: A Large-Scale Longitudinal Dataset and Benchmark of Bottlenose Dolphin Vocalizations*, NeurIPS 2026. citeturn971057search0turn110935view2 |
| **Common marmoset — MarmAudio** | **871,044 vocalization files** in the published data paper; **253 h** collected across 40 months; ≈215k calls have call-type annotations | **96 kHz**, FLAC | Vocalization/call type. The repository explicitly notes that sender identity and behavioral context are not available, so it is best as a call-type rather than caller-ID benchmark | **CC BY 4.0** | Direct **Zenodo**; repository total ≈**60.4 GB**, including **59.0-GB Vocalizations.zip** | Lamothe et al., *Scientific Data*, “A large annotated dataset of vocalizations by common marmosets.” citeturn169930search7turn524087view1turn926313view0 |
| **Infant common marmoset — InfantMarmosetsVox** | **350 × 10-min recordings ≈58.3 h** | **44.1 kHz** | Exact start/end boundaries, **call type** and **caller identity** for five pairs of twins = **10 caller classes**; repository does not expose a trustworthy unique call-type count in its summary, so that count should be read from the annotation files rather than inferred | **CC BY 4.0** | Direct **Zenodo**, **21.2 GB** | Zhang et al., automatic marmoset vocalization detection/classification; Sarkar & Magimai-Doss, INTERSPEECH 2023, self-supervised representations for animal caller discrimination. citeturn524087view2turn926313view1 |
| **Macaque — Fukushima et al. caller-ID coos** | **7,285 isolated coo calls** from 8 monkeys | Mixed: **5,756 files at 24,414 Hz; 1,529 at 44.1 kHz** in the curated distribution | **Caller identity: 8 classes**; call type is fixed to coo, making this unusually clean for evaluating identity alignment | License field in the legacy Dryad/Zenodo record is not clearly populated; treat reuse terms as **needs verification before redistribution** | Direct Zenodo/Dryad archive; **132.1 MB** | Fukushima et al., *Royal Society Open Science*, “Distributed acoustic cues for caller identity in macaque vocalization.” citeturn971057search5turn169930search6 |
| **Egyptian fruit bat — Prat/Taub/Pratt/Yovel corpus** | **293,238 WAV files**; 91,080 annotations; paper describes almost 300k short files. Total hours are **not stated in a sufficiently verifiable way in the primary description** | **250 kHz, 16 bit** | Emitter, addressee, interaction context, emitter/addressee behavior, developmental information; these are especially attractive evaluation variables. Unique class counts should be computed from `Annotations.csv` rather than guessed | Scientific Data article is CC BY; the archival copy found on Zenodo is restricted and is *not* the authoritative audio distribution. Redistribution terms therefore need checking at the actual data host | The original data have circulated via research archives/Internet Archive derivatives, but the currently indexed Zenodo record is restricted; classify this as **obtainable but access route requires checking rather than a one-click authoritative Zenodo download** | Prat et al., *Scientific Data* 2017, “An annotated dataset of Egyptian fruit bat vocalizations across varying contexts and during vocal ontogeny.” citeturn892941search1turn524087view0 |
| **European bats — ChirosetEurope v1.0** | **11,517 recordings**, 35 species | Source recordings are heterogeneous; the archive provides preprocessing/resampling code rather than imposing one source rate | **Species: 35 classes**; broad call categories include **search-phase echolocation, feeding buzzes, social vocalizations**; harmonized metadata support geography/device/context filtering | Zenodo record **CC BY 4.0** for the collection metadata/hosted material; individual externally hosted recordings retain their original source licenses | Zenodo; hosted `audio.zip` **9.6 GB**, but the full logical dataset also points to public source recordings that cannot legally be redistributed in one archive | Baier et al. 2026 dataset paper; Ghani et al. 2026 **ChiroEcho** uses ChirosetEurope for European bat classification. citeturn164642view0turn926313view3 |
| **Worldwide bats — ChiroVox** | At the 2022 paper: **3,902 recordings, 192 species**; the site is designed to grow, so current totals should be queried live rather than assumed from the paper | Mixed; sampling rate is stored per record | Species/subspecies, taxonomic certainty, recording method, habitat/microhabitat, and **call type** such as search, feeding, social, distress | **Per-record license**. Some are open under Creative Commons; others are “consensual access” and require permission. Commercial use is generally restricted unless approved by contributor | Direct per-record download from ChiroVox for open records; restricted recordings **by request**. No single stable total download size | Görföl et al., *PeerJ* 2022, “ChiroVox: a public library of bat calls.” citeturn892941search3 |
| **Marine mammals — Watkins Marine Mammal Sound Database** | **13,693/≈13,700 clips**, ≈50 cetacean and pinniped species in the 2018 remaster | **Variable original rates**; examples in the database include 10 kHz through >160 kHz. Earth Species tooling provides optional **16- and 32-kHz resampled** paths | Species; fine/coarse call-type strings such as click, whistle, moan, squeal and burst pulse. Call type exists for ≈84% of rows in the harmonized representation; this is not a neat fixed-class benchmark unless you normalize taxonomy/call strings | WHOI terms: free for **personal/academic** use; commercial use restricted; attribution required. This is a custom usage regime, not a standard blanket CC license | Direct WHOI archive / remastered mirrors; total download size was **not reliably exposed** in the primary indexed material | Watkins/Schevill historical archive; described in the WHOI database paper/technical documentation and reused widely in marine-mammal classification research. citeturn707533search0turn971057search2turn971057search3 |
| **Killer whale — San Juan Island orca/non-orca clips** | **9,600 clips × 3 s = 8 h** | **64 kHz** | Three coarse folders/classes: southern-resident killer whale vocalizations, humpback-whale clips, and miscellaneous/non-orca negatives | Zenodo dataset; verify the record’s explicit license before redistribution because the indexed summary did not return the rights field | Direct **Zenodo**; size not surfaced in the retrieved metadata | Fabio et al., “Comparing acoustic representations for deep learning-based classification of underwater acoustic signals: a case study on orca vocalizations.” citeturn707533search4 |
| **Giant otter — adult/neonate vocal repertoire** | **441 recordings** in the commonly redistributed corpus | Original recordings include **48 or 96 kHz**, 24-bit; underwater material used a hydrophone | **22 adult vocalization types**, **17 neonate types**, based on acoustic structure and behavioral function | Earth Species redistribution lists **CC BY 4.0 / CC0** components; check provenance at file level if repackaging | Available through Earth Species dataset tooling / public mirrors; total original download size not verified from the primary paper landing page | Mumm & Knörnschild, *PLOS ONE*, “The Vocal Repertoire of Adult and Neonate Giant Otters.” citeturn164642view3turn906837search5 |
| **Songbirds — NIPS4Bplus** | **687 training recordings**, <1 h labeled audio; original challenge also has 1,000 ≈2-h test recordings without the same temporal labels | **44.1 kHz mono** | Original challenge **87 acoustic classes** combining species with `call`, `song`, or `drum`; among birds there are **51 species**. The re-annotated form also contains insects, one amphibian, unknown/human events | Public research dataset; redistribution/licensing is inherited from the NIPS4B release rather than a single modern CC declaration, so verify before republishing audio | Direct challenge/public mirrors and Earth Species tooling; small enough to be lightweight, but the original complete download size was not verified here | Morfi et al., “NIPS4Bplus: a richly annotated birdsong audio dataset”; also used as a benchmark in animal2vec/MeerKAT. citeturn728850search3turn728850search2turn312016search8 |
| **Central-European birds — CEB** | **20,826 files, 92,857 annotations**: 2,210 focal XC files, 18,469 train soundscapes, 147 strongly labeled test soundscapes | Repository does not state a single rate in the summary; audio is distributed as FLAC, so **inspect headers rather than assume one rate** | **266 scientific names / 256 eBird codes** overall; **21 vocalization types**. Test soundscapes have time-frequency boxes and vocalization type for every event | **CC BY 4.0** | Direct **Zenodo**, **49.7 GB** | 2026 CEB dataset release; designed explicitly for species detection, vocalization-type classification and sound-event localization. citeturn164642view1turn926313view4 |
| **Birds + frogs + insects + mammals — BirdCLEF+ 2026** | Kaggle release contains focal training clips plus 10,657 field soundscapes according to competition-derived metadata; the official task has **234 target classes** | All competition audio standardized to **32 kHz OGG** | **234 species/sonotype classes**; focal clips have primary/secondary species labels, while a subset of field soundscapes has expert multi-label annotations in 5-s windows. Some insect targets are sonotypes rather than named species | **CC BY-NC-SA 4.0** on Kaggle | **Kaggle account + competition rules required**; rules had to be accepted by the competition entry deadline. Total download size is not displayed in the indexed official page | BirdCLEF+ 2026/CLEF competition and participant working notes; excellent for cross-taxon evaluation but less clean as a language-semantic call-type benchmark. citeturn109616search0turn109616search1turn728850search5 |
| **Neotropical frogs — AnuraSet** | **93,378 × 3-s benchmark clips**; source annotation effort ≈**27 h** across 42 species | **22.05 kHz, 16 bit** benchmark clips | **Species: 42 classes**, multi-label; raw files also have 1-min calling-activity ratings (0 absent, 1 low, 2 moderate, 3 high), and strong labels with call start/end plus signal quality | The final Scientific Data paper states the dataset/raw data are **CC0**; an older Zenodo record shows CC Attribution metadata, so use the current release/paper as the governing reference and note the repository-version discrepancy | Direct **Zenodo**: benchmark **11.4 GB**, raw recordings **7.2 GB**, total listed deposit ≈**18.6 GB** | Cañas et al., *Scientific Data* 2023, “A dataset for benchmarking Neotropical anuran calls identification in passive acoustic monitoring.” citeturn524087view3turn158029search1turn926313view2 |
| **Orthoptera + cicadas — InsectSet459 v1.1** | **26,298 files**, **9.5 days ≈228 h** | **8–500 kHz**, heterogeneous | **Species: 459 classes**, covering Orthoptera and Cicadidae | Source recordings are CC 4.0 or CC0 and no-derivatives material was excluded; Zenodo collection itself is **CC BY 4.0** | Direct **Zenodo**, **83.7 GB** total: 51.2-GB train, 16.4-GB validation, 16.0-GB test + metadata | Faiß et al., InsectSet459 dataset paper in *Scientific Data*; extends earlier InsectSet32/47/66 benchmarks. citeturn110935view1 |

### Best labeled–unlabeled pairings

**OpenWhistle is probably the cleanest match to the proposed methodology.** The 114.284-h pretraining corpus is explicitly unlabeled and available on Hugging Face, while the same project provides a compact 8,354-whistle expert-labeled evaluation set across ten contour types. The audio comes from the same longitudinal population and recording environment, so domain shift between representation learning and downstream evaluation is unusually small. The major semantic caveat is that signature-whistle *types* are not equivalent to caller identity because conspecific imitation occurs. citeturn971057search7turn110935view2

**MeerKAT is the strongest terrestrial-mammal analogue.** Only 184 of 1,068 hours are strongly labeled; the remaining roughly 884 hours are therefore immediately usable as same-domain unlabeled data without sourcing another collection. The eight genuine vocalization classes are behaviorally interpretable enough to create short text prompts such as “alarm call,” “movement call,” or “aggressive call,” while event boundaries permit clip-level evaluation. The public data intentionally remove temporal order and individual identity, so it is excellent for call semantics but not public caller-ID alignment; the authors say identity/order can be requested. citeturn312016search2turn524087view4

**AnuraSet has the clearest explicit downstream extension.** The project separately released **U-AnuraSet**, an unlabeled extension totaling **177.6 h**, with **44.4 h from each of the same four recording sites** as the labeled dataset. That is almost exactly the experimental design needed for unsupervised representation/alignment followed by evaluation on 42 species with minimal site-domain mismatch. citeturn158029search8turn218028search8

**MarmAudio also naturally supports a label-held-out protocol.** All 253 hours are downloadable, but only around 215k of the >800k vocalization clips carry call-type annotations; the remainder can be treated as weakly or unlabeled within the same colony, microphone setup and acoustic environment. Because the dataset explicitly lacks sender identity and interaction context, the meaningful evaluation axis is call repertoire rather than identity or behavioral semantics. citeturn524087view1turn169930search7

**CEB has an analogous bird setup.** Its 18,469-file `train_soundscape` portion is only weakly/partially annotated, while the 147-file test soundscape subset is painstakingly time-frequency annotated with both species and vocalization type. This makes it attractive if the study wants natural soundscape mixtures rather than isolated calls, though a text-alignment experiment should be careful that “species-name alignment” and “song-vs-call alignment” are different tasks. citeturn164642view1

### Taxon-specific recommendations

For **bats**, use two datasets for complementary reasons. ChirosetEurope is the most convenient broad species benchmark because the taxonomy is deliberately harmonized and the dataset has 35 European species plus search/feeding/social distinctions; the drawback is heterogeneous source licensing and recording technology. The Egyptian fruit-bat corpus is much better for communication semantics because it contains emitter/addressee, behavioral and interaction-context annotations, but its current distribution is less straightforward than the modern Zenodo datasets. ChiroVox is valuable as a follow-on source for additional weakly labeled recordings, especially if the target experiment expands beyond Europe, but access and licensing must be checked per record. citeturn164642view0turn892941search1turn892941search3

For **whales and dolphins**, OpenWhistle should be the first choice for an alignment experiment because it combines scale, one-species longitudinal continuity and an explicitly separated unlabeled corpus with expert labels. Watkins is better when the target text is simply species names or broad call descriptors across many cetaceans; its historical recordings have highly variable sample rates and recording conditions, which is scientifically useful for robustness but adds substantial nuisance variation. The 9,600-clip orca dataset is a lightweight sanity-check benchmark for “orca vs humpback vs other” but does not offer the linguistic richness of OpenWhistle. citeturn110935view2turn971057search2turn707533search4

For **primates**, MarmAudio is the best scale choice, whereas InfantMarmosetsVox and the Fukushima macaque corpus are stronger if caller identity is the principal evaluation target. InfantMarmosetsVox provides roughly 58 hours of long recordings with exact call boundaries and ten known callers, while the macaque dataset offers thousands of isolated coos from exactly eight individuals; the latter strips away call-type variation, making identity retrieval especially interpretable. citeturn524087view2turn971057search5

For **meerkats and other terrestrial mammals**, MeerKAT is exceptional because unlabeled and strongly labeled data are already part of the same corpus. Giant otters are useful as a second mammal communication system because their 22 adult call types were explicitly organized around acoustic structure and behavioral function; however, the corpus is far smaller than MeerKAT and should be viewed mainly as a cross-species evaluation set. citeturn524087view4turn164642view3

For **songbirds**, CEB is preferable for contemporary strongly annotated evaluation, while NIPS4Bplus remains useful because it is tiny, well studied and includes species × vocalization-type distinctions. BirdCLEF+ 2026 is the obvious choice when scale and taxonomic breadth matter more than access simplicity: it provides focal recordings and real Pantanal soundscapes across birds, amphibians, mammals and insects, but the Kaggle-rule requirement, non-commercial/share-alike license and sonotype treatment of many insects make it less clean for a reusable benchmark package. citeturn926313view4turn728850search3turn109616search0

For **frogs**, AnuraSet is unusually well matched because its 42-species labels, strong temporal annotations and U-AnuraSet extension permit a controlled unsupervised→evaluation split without changing geography. The raw-recording package should be retained rather than only downloading the overlapping 3-s benchmark clips if the goal is truly unsupervised audio learning, because the benchmark segmentation creates substantial temporal redundancy. citeturn524087view3turn158029search8

For **insects**, InsectSet459 is currently the clearest large open benchmark: 459 Orthoptera/Cicadidae species, roughly 228 hours and 83.7 GB, with broad geographic and recording-device diversity. It is particularly suitable for evaluating species-name retrieval, but much less suitable for semantic “call type” alignment because the principal target is species identity rather than behavior or signal function. Its 8–500-kHz source-rate range also means resampling strategy must be explicit; a conventional 16- or 32-kHz speech encoder would discard diagnostically important ultrasonic content for some species. citeturn110935view1

### Additional unlabeled and weakly labeled material

Several of the listed resources already solve the “same taxon afterward” requirement without relying on a second institution. OpenWhistle’s Hugging Face pretraining split is explicitly unlabeled; MeerKAT contains hundreds of unlabeled hours beyond the 184-h strongly labeled subset; U-AnuraSet adds 177.6 hours from the same four sites; and MarmAudio contains far more vocalization files than its annotated subset. citeturn971057search0turn312016search2turn158029search8turn524087view1

For bats, **Xeno-canto has become a significant additional source**: a 2025 project report states that it held 6,697 recordings covering 190 bat species at the time of that report, and ChirosetEurope itself points to original public repositories rather than repackaging every source recording. These are useful for weak species-level supervision or completely label-ignored downstream application, but the per-record licenses must be preserved. citeturn218028search12turn164642view0

For marine mammals, Watkins is itself large enough to act as a weakly labeled application corpus, with species metadata and heterogeneous call descriptions across approximately 13,700 historical recordings. OpenWhistle is a better within-species longitudinal corpus, while Watkins is a better test of whether a learned representation survives major changes in species, hydrophone technology, geography and recording era. citeturn971057search2turn110935view2

For birds, the focal recordings underlying CEB and BirdCLEF originate partly from Xeno-canto, while BirdCLEF+ 2026 also incorporates iNaturalist material and provides separate continuous field soundscapes from the Pantanal. That makes BirdCLEF attractive as an application domain after evaluation on a smaller clean benchmark, provided the Kaggle competition terms are compatible with the intended use. citeturn164642view1turn109616search0

For giant otters and macaques, I did not find a comparably large, same-population unlabeled open corpus in the primary resources checked here. For those taxa, a practical design would therefore use the labeled datasets strictly as evaluation corpora and obtain additional recordings from species-level archives such as institutional sound libraries, Xeno-canto where coverage exists, or project investigators; such additional sources should be audited for licensing and population/domain shift before being treated as a matched unlabeled set. citeturn892941search3turn707533search0

### Access, licensing and metadata caveats

The most important licensing distinction is between a dataset being **publicly viewable** and its audio being **freely redistributable**. MeerKAT is explicitly non-commercial; BirdCLEF+ 2026 is CC BY-NC-SA; Watkins uses custom academic/personal-use terms; ChiroVox can require contributor consent; and ChirosetEurope intentionally leaves some audio at the original repository because its curators cannot legally redistribute every source file under one blanket license. citeturn312016search2turn109616search0turn707533search0turn892941search3turn164642view0

There is one notable **AnuraSet license discrepancy**. The Scientific Data article says the dataset and raw audio at the later Zenodo release are under **CC0**, whereas an older Zenodo record retrieved during this search displays **CC Attribution 1.0** metadata. For a reproducible project, cite and download the current DOI/version referenced by the paper and record the exact Zenodo version in the experiment manifest. citeturn158029search1turn926313view2

Several numerical fields should also be treated conservatively. The Egyptian fruit-bat paper gives exact file and annotation counts but not a simple trustworthy aggregate-hours figure in the metadata retrieved here; ChiroVox is a living archive whose 3,902-recording/192-species figure is the publication-time snapshot; and the full download sizes for Watkins, OpenWhistle and BirdCLEF+ 2026 were not exposed by the primary indexed pages consulted. Those fields are therefore reported as unverified rather than reverse-calculated or guessed. citeturn892941search1turn892941search3turn971057search0turn109616search0

For the alignment study specifically, the evaluation labels divide naturally into three difficulty levels. **Species-name alignment** is easiest to scale and is well served by InsectSet459, CEB, AnuraSet, ChirosetEurope and Watkins. **Call-type alignment** is semantically richer and is strongest in MeerKAT, OpenWhistle, MarmAudio, NIPS4Bplus and giant otters. **Caller-identity alignment** is available cleanly in InfantMarmosetsVox and the macaque coo corpus, while the Egyptian fruit-bat data additionally combine identity with interaction context. These datasets therefore support a useful progression from taxonomic semantics to vocal-category semantics to individual/social semantics without ever using the labels during representation learning. citeturn110935view1turn164642view1turn524087view3turn164642view0turn971057search2turn524087view4turn110935view2turn524087view1turn728850search3turn164642view3turn524087view2turn971057search5turn892941search1

### Decision-oriented shortlist

For a first experimental suite, I would prioritize **five complementary datasets**: **OpenWhistle** for a near-ideal labeled/unlabeled within-species dolphin experiment; **MeerKAT** for behaviorally meaningful mammal call labels and >800 h of same-corpus unlabeled audio; **MarmAudio** plus **InfantMarmosetsVox** for call-type and identity evaluation in primates; **AnuraSet/U-AnuraSet** for a rigorously matched frog experiment; and **InsectSet459** or **CEB** as a high-class-count species-retrieval stress test. Together they span underwater/terrestrial acoustics, isolated and naturalistic soundscapes, 8-kHz through ultrasonic recording regimes, species/call/identity label semantics, and both curated and highly noisy field conditions. citeturn110935view2turn312016search2turn524087view1turn524087view2turn158029search8turn110935view1turn164642view1

A second tier would add **ChirosetEurope** for bats, **Watkins** for broad cetacean transfer, **NIPS4Bplus** as a lightweight bird benchmark, and **giant otters** as a second behaviorally organized mammal repertoire. The Egyptian fruit-bat corpus is scientifically one of the most attractive datasets in the entire set because of its emitter/addressee/context annotations, but its present access path is sufficiently less clean than OpenWhistle, MeerKAT or MarmAudio that I would resolve the authoritative download and reuse terms before making it a core reproducibility benchmark. citeturn164642view0turn971057search2turn728850search3turn164642view3turn892941search1turn524087view0
