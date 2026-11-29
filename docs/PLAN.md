# Project plan: unpaired audio ↔ text alignment for animal sounds

*Rough outline, updated 2026-11-28 with the three docs in `docs/`, each of which combines a deep-research survey with
our own verified findings and lists where the two disagree:
[alignment methods](alignmen-methods-deep-research.md) (+ the vendored GeoWarP code and the paper's text-encoder protocol),
[audio encoders](audio-encoders-deep-research.md) (+ verified checkpoints, environments, install commands, smoke tests),
[datasets](dataset-deep-research-report.md) (+ measurements of everything in `~/datasets`).
This file is the single source of truth for the plan; update it via PRs.*

## Idea in one paragraph

Audio encoders and text encoders are trained separately, but (per Rosetta / the Platonic Representation
Hypothesis) may share enough geometry to be aligned **without paired data** — a single rotation found by
k-means–initialised Wasserstein Procrustes (GeoWarP, `unpaired-rosetta/`). We **start without any fine-tuning**:
align on datasets that have (vague) labels, use the labels *only to verify*, and once something beats random we
transfer the method to animals with no labels. If everything stays at chance, we fine-tune (audio side first, maybe
text) and retry. Throughout, we sweep many **audio encoder × text encoder** combinations.

```
 labelled data ──► embed (audio, text) ──► diagnostics ──► unpaired alignment ──► verify with labels
                                          (null-calibrated)  (method ladder)          │
                                                     better than random? ── yes ──► apply to unlabelled animals
                                                                                      │ no
                                         cheap fixes (pooling, text variety, class-level, GW) ──► still random?
                                                                                      ▼
                                              fine-tune audio side (SSL in-domain, then light heads) ──► retry
```

## What the research changes (read this first)

- **This is a genuine gap**: no published work does zero-pair alignment between an independently trained
  animal-audio encoder and a text encoder. A result either way is new.
- **Expect partial success, plan for it.** Speech↔text work (*Echoes in Plato's Cave*, 2026) finds robust *local*
  neighbourhood agreement but no reliable *global* shared geometry; a direct sound↔text attempt
  (Dzwonczyk & Cella 2025) found ICP mapping *worse* than doing nothing, while cluster matching sometimes helped;
  unsupervised word translation fails on ~40 % of language pairs but ~500–1,000 seed pairs rescue it.
  → Most likely outcome: **coarse (species/taxon) structure aligns, individual calls don't**. That is a positive
  result for shared coarse geometry and must be reported as such, not collapsed into one retrieval score.
- **Evaluate hierarchically**: species → call type → caller identity (increasingly hard).
- **Don't rely on one orthogonal map**: benchmark a ladder of methods incl. Gromov–Wasserstein / QAP, which only
  need matching *relational* structure.
- **Provenance matters**: most "self-supervised" audio encoders saw labels through *corpus selection*. Only
  animal2vec (pretrained checkpoint) is fully label- and text-free. CLAP / CLAP2 / BioLingual are text-trained →
  controls only.
- **Avoid label leakage**: picking the "best layer" with labels leaks supervision. Primary rule is preregistered
  (last layer + mean pool); layer sweeps are secondary or selected with a label-free criterion.

## MVP scope — start here (2026-11-28, after `docs/PLAN_REVIEW.md`)

The phases below are the full programme. We **start with a middle ground** between it and the review's minimal MVP,
then widen on the fly depending on how well it works. Everything outside this box is "later / if time".

**Goal of round 1**: one runnable vertical slice — manifest → cached embeddings → alignment + baselines → results
JSON → viewer that plays clips with their top-3 descriptions.

| Axis | Round 1 (now) | Later, only if round 1 works |
|---|---|---|
| Datasets | **ESC-50** (pipeline check / positive control) → **zebra finch** → **MeerKAT** (class-balanced subset + unlabelled demo part) | Watkins (after dedup), fruit bats, downloads (OpenWhistle, AnuraSet, …) |
| Audio encoders | **BEATs, BirdMAE-L, animal2vec** + CLAP/CLAP2 audio as text-trained reference | EAT, BirdAVES, Perch 2.0, BioLingual, OpenBEATs |
| Layers | last layer (+ store all layers, sweep later) | label-free layer selection |
| Text | **5–10 hand-written descriptions per class** + prompt templates × class names, each kept as its own text point | LLM-generated descriptions |
| Text encoders | **Qwen3-Embedding** (size that fits the 12 GB GPU) + CLAP text towers | Rosetta's generative pooling |
| Alignment granularity | **clip-level** (headline: truly unpaired, labels only for scoring) + **class-centroid QAP** as a clearly labelled *oracle panel* (centroids use labels) | — |
| Methods | **GeoWarP** vs **random rotation** and **shuffled-text** baselines; **few-pair Procrustes** and **fully paired Procrustes** as cheap reference points | GW, MUSE/VecMap, full anchor curve |
| Metrics | label-transfer / top-k accuracy at each label level, cluster↔class matching | CKA / mutual-kNN only as oracle diagnostics (they need paired rows) |
| Sample rates | not needed (ESC-50 / zebra finch / MeerKAT are ≤ 44.1 kHz) | resample vs time-expansion for bats / dolphins |
| Statistics | exploratory: gate as in decision 7 while iterating; **freeze one config before the final run on `heldout`** | — |
| Demo | viewer: play clip, top-3 descriptions, simple cluster view, honest disclaimer | — |

**Acceptance for round 1** (from the review): one command builds manifest + cached embeddings for ESC-50 or zebra
finch; one command runs alignment + baselines with a fixed seed and writes results JSON; the viewer shows top-3
descriptions for ≥ 10 playable clips; shuffled-text baseline reported next to the method; README explains setup,
the one-command path, caveats, and what is genuinely unpaired.

**Shared code contracts** (in `main`): `src/hackatum/paths.py` (storage locations), `manifest.py` (one parquet per
dataset, label columns never read by alignment code), `cache.py` (embedding cache layout), `results.py` (results
JSON). Team/agent workflow: `docs/WORKFLOW.md`.

**Round-1 rules** (from the follow-up review, `docs/PLAN_REVIEW_UPDATE.md`):
- **Encoder order**: BEATs first (end-to-end), BirdMAE-L second, animal2vec third once its conversion works — the
  demo never waits for animal2vec.
- **Text model**: pinned in the text encoder's `info.json` (model ID, revision, dim, precision, batch size);
  Qwen3-Embedding-8B does not fit the 12 GB GPU in bf16, so round 1 uses a smaller Qwen3-Embedding (4B or 0.6B) —
  the exact choice is recorded here once the text track reports it.
- **Splits are frozen** before experiments: stratified `fit`/`heldout`, zebra finch **bird-disjoint**. GeoWarP fits on
  `fit`; the frozen final configuration is evaluated on `heldout` once.
- **Scoring**: top-k counts distinct classes — each class's paraphrases are collapsed to their best score first.
- **Order of methods**: GeoWarP + random-rotation + shuffled-text baselines first; few-pair / full Procrustes and the
  centroid oracle afterwards, never blocking the demo.
- **The claim**: audio labels are used only for scoring, but class names seed the text descriptions. We claim
  "no task-specific audio–text pairs", **not** "no labels whatsoever".

> Everything below the decisions table (Phases 0–6, parallel split) is the **full programme**. Items not listed in
> the MVP scope above are **later / if time** — don't start them in round 1.

## Decisions (2026-11-28)

| # | Topic | Decision | Revisit if |
|---|---|---|---|
| 1 | Alignment granularity | ~~Class-level first~~ → **revised after review**: clip-level is the headline (class means use labels, so they leak supervision); class-centroid QAP kept as an oracle panel. | — |
| 2 | Text source | **Prompt templates × class names** ("a sound of a {X}", "the {X} call of a meerkat", …) **plus 5–10 hand-written descriptions per class**; ~~averaged per class~~ → revised: **each text is its own point** (clip-level alignment needs many points). | templates too uniform → LLM-generated descriptions |
| 3 | High sample rates (bats, dolphins, insects) | **Try both** resampling and time-expansion — cheap to run, keep the better one per dataset. | — |
| 4 | Layer | **Last layer** for the main result; all-layer sweep reported separately. | — |
| 5 | Text encoder / pooling | **Qwen3-Embedding-8B + mean pooling** (plus CLAP text towers). | near chance → pivot to Rosetta's Qwen3 generative pooling |
| 6 | Audio encoders | **Run all available encoders**, then compare (incl. whether the label-free animal2vec is better or worse). Round 1: the three we have (BEATs, BirdMAE-L, animal2vec) + CLAP reference. | round 1 works → add the rest |
| 7 | "Better than random" gate | **Middle ground**: above chance *and* p < 0.05 against ≥ 50 null runs (random rotations / shuffled labels), consistent over ≥ 3 seeds. Strict 100+ null runs only for final reported numbers. | — |
| 8 | Labelled vs unlabelled | Validate on labelled sets (labels only for scoring) → apply to unlabelled recordings of the same species. **First demo target: unlabelled MeerKAT**, OpenWhistle if time allows. | — |
| 9 | Fine-tuning | **Not in this track.** A teammate prepares fine-tuning in parallel as the fallback for the deadline. We only do cheap, training-free improvements (Phase 5b). **Update 2026-11-28:** the fine-tuning track is EAT continued pretraining of ESP eat-all on unlabelled MeerKAT (Phase 5b, `docs/FINETUNE_EAT.md`). | — |
| 10 | Storage | Enough space (see Phase 1 storage table), keep pooled embeddings only. **No new dataset downloads in round 1.** | round 1 works |

## Phase 0 — Infrastructure (shared, do first)

- [ ] Environments: one for the alignment code (`unpaired-rosetta/`) + text encoders, a separate one for audio
      encoders if their dependencies clash. Document the exact setup in the repo once it works.
- [ ] **Embedding cache** everybody writes to, so alignment never re-runs encoders:
      `~/embeddings/<dataset>/<encoder>/layer_<k>.npy` (`[n_clips, d]`, pooled, fp16) + `meta.parquet`
      (clip id, file, labels at every level, split). Text: `~/embeddings/<dataset>/text/<text_encoder>/...` + strings.
- [ ] **Manifest per encoder**: exact checkpoint file, repo revision / hash, pretrain-only vs fine-tuned,
      provenance class (see Phase 3).
- [ ] Clip standardisation per dataset: fixed clip length, mono, explicit resampling choice.
- [ ] Smoke test each encoder on ~100 clips before running at scale.

## Phase 1 — Data

Data lives in `~/datasets`, weights in `~/models`, embeddings in `~/embeddings` (shared storage, never inside the repo; locally the repo has git-ignored `datasets`/`models` symlinks). Keep only
pooled embeddings, not token-level features.

**Storage (checked 2026-11-28)**: shared NAS (`~/datasets`, `~/models`, `~/embeddings`) has **6.2 TB free, no user quota** (the NAS
is 94 % full overall, so stay reasonable). Currently used: datasets 136 GB, models 46 GB. Local disk
`/storage/local` has 2.1 TB free (fast, but this machine only); `/tmp` and `/` are nearly full — never put data there.

| To download | Size | Notes |
|---|---|---|
| OpenWhistle labelled (`dolphinteam/OpenWhistle-Classification-Finetuning`) | 4.6 GB | first |
| OpenWhistle unlabelled (`dolphinteam/OpenWhistle-Pretraining`) | 79 GB | only if dolphins become a target |
| AnuraSet v2 benchmark + raw (HF `AnuraSet/*`) | 12.4 + 8.5 GB | |
| MarmAudio / InfantMarmosetsVox | 60 / 21 GB | Zenodo (blocked earlier from this machine → retry or HF mirror) |
| InsectSet459 (HF `academic-datasets/InsectSet459`) | 92 GB | fits; tier 3, only if time |
| CEB / ChirosetEurope | 50 / 9.6 GB | Zenodo |
| Encoders: EAT-base pretrain (`worstchan/EAT-base_epoch30_pretrain`), BirdAVES (ESP), Perch 2.0, BioLingual, OpenBEATs | < 5 GB total | |

Everything above together is ≈ 340 GB — fits comfortably.


**Label levels** — every eval set is tagged with which it supports:
species (easy) · call type (semantic) · caller identity (hard).

| Tier | Dataset | Labels (level) | Unlabelled same-domain part | Status |
|---|---|---|---|---|
| 1 | **MeerKAT** | 8 call types (call type) | ~884 h unlabelled of 1,068 h | **have** (zip, 24 GB). animal2vec was pretrained on it → in-domain for that encoder, report it |
| 1 | **OpenWhistle** (dolphins) | 8,354 whistles, 10 contour types (call type; *not* caller ID) | 114 h unlabelled pretraining corpus | HF `dolphinteam/OpenWhistle-*`, CC BY 4.0 — **get labelled set first** |
| 1 | **AnuraSet + U-AnuraSet** (frogs) | 42 species (species) | 177.6 h from the same 4 sites | HF `AnuraSet/AnuraSet_v2.0.0`; U-AnuraSet via Zenodo |
| 1 | **MarmAudio** (marmosets) | ~215k calls with call type (call type) | rest of 871k files | Zenodo 60 GB → subset only |
| 1 | **InfantMarmosetsVox** | call type + 10 callers (caller ID) | — | Zenodo 21 GB |
| 2 | **Watkins** marine mammals | ~50 species, messy call-type strings (species) | itself (weakly labelled) | **have only the BEANS subset**: 1,670 unique clips, 31 species, species labels only; 25 files with two labels, sample rate predicts species 43 % → deduplicate + resample first |
| 2 | **Egyptian fruit bat** | emitter, addressee, context (caller ID / context) | ~205k unannotated files | **have** (complete figshare collection, CC0; 151 h, 250 kHz). Context labels are per file, 70 % General/Sleeping, confounded with treatment; emitter certain for 43 % |
| 2 | **Macaque coos** (Fukushima) | 8 callers, one call type (caller ID) | — | **have** (in `animal-sounds/macaque`) |
| 2 | **Giant otter** | 22 adult / 17 neonate call types (call type) | — | **have** (in `animal-sounds/giant_otter`): local copy has 441 clips, 21 types, no adult/neonate field |
| 2 | **Zebra finch** | 11 call types (call type), 45 birds | — | **have** — 3,433 files, 23.6 min; small, fast iteration set |
| 2 | ChirosetEurope (bats) | 35 species + search/feeding/social | — | Zenodo 9.6 GB |
| 2 | NIPS4Bplus (birds) | 87 species×call/song classes | — | small |
| 3 | InsectSet459 / CEB | 459 / 266 species (species) — class-count stress test | CEB soundscapes | 84 GB / 50 GB → subset only |
| — | ESC-50, iNatSounds-mini, orca/dogs/birds in `animal-sounds` | coarse classes | — | **have** — sanity checks. ESC-50 (50 balanced classes) is the proposed positive control; iNat-mini's test split is a copy of train; local orca = call/no_call only; local NIPS4B birds have collapsed labels |
| text | AnimalSpeak captions | per-recording captions | — | **have captions only (no audio)**: 894k rows, median 6 words; almost none for our species |

Not used: BirdCLEF+ 2026 (Kaggle rules + CC BY-NC-SA), ChiroVox (per-record consent).

- [ ] Manifest per eval set: clip boundaries, labels at each level, a fixed held-out split (never used for fitting).
- [ ] Sample rate: bats (250 kHz), dolphins (96 kHz), insects (up to 500 kHz) may lose energy when resampled to
      8–32 kHz → **run both** resampling and time-expansion (decision 3), keep the better one per dataset, apply
      identically across encoders. Measured for the fruit bats: call energy peaks at ~11.6 kHz, so 32 kHz (BirdMAE) keeps 85–90 %, 16 kHz keeps ~9 %, 8 kHz < 0.1 %
      → for bats time-expansion matters mainly for the 8/16 kHz encoders.
- [ ] **Start with**: zebra finch (tiny), MeerKAT (call types, have it), Watkins (species, have it). Then OpenWhistle.
      *Alternative proposal from the dataset measurements (datasets doc Part A §5): ESC-50 as a positive control first;
      Watkins only after deduplication. Decide before Phase 4.*

## Phase 2 — Text side (main design problem)

GeoWarP needs many distinct text points; one sentence per class gives only ~10 points and k-means degenerates.
**Decided: start class-level** (decision 1), so each class needs one robust text embedding.

- [ ] **Prompt templates** (decision 2): a list of ~20–50 templates ("a sound of a {X}", "a recording of a {X}",
      "the {X} call of a {species}", …), filled with each class name, embedded and **averaged per class**.
      Class names need a readable form (e.g. MeerKAT "cc" → "close call").
- [ ] Later / if templates are too uniform: 20–100 LLM-generated descriptions per label (acoustics, behaviour,
      context) with Qwen3-8B, deduplicated — needed anyway for sample-level alignment.
- [ ] Keep class proportions comparable to the audio side — but also run a control that **shuffles class
      frequencies** (the method may be exploiting cluster sizes rather than geometry).
- [ ] Alternative pool: AnimalSpeak captions filtered to the relevant taxa.
- [ ] **Bag of words per dataset** (started 2026-11-28, `configs/bag_of_words/`): one folder per dataset
      (zebra_finch, meerkat, egyptian_fruit_bat, animal_sounds, barkopedia_activity, soundwel) with `labels.yaml`
      and nested `words_{20,30,40,50,100}.yaml` (labels + the most basic terms of the animal's world, max 2 words
      each). **Revised 2026-11-28:** dolphinfree added; words must be audible (behaviours, feelings/messages, sound
      types, caller roles; no objects or places). The lists are now generated (`build_bow_lists.py`) from a shared
      `core.yaml` (36 cross-species concepts) + per-dataset `labels.yaml` + `specific.yaml`, about half core, half
      specific. Old text embeddings are out of date. Open: human check of the words; ablations labels + core vs.
      labels + specific.
- [ ] **All-layer text embeddings of the bag of words** (started 2026-11-28): mean over the bare word (no prompt,
      one sink token in front, not pooled), every layer stored in `~/embeddings/text/`
      (`pipeline/preprocessing/README.md`). **Revised 2026-11-28:** four decoder LMs loaded from the Hugging Face Hub,
      Qwen3-8B (recomputed from the Hub), huggyllama/llama-13b, google/gemma-3-27b-pt and Qwen3-32B, × every dataset
      with a bag-of-words folder × the word lists `words_20 ... words_100` (140 runs with dolphinfree, LRZ cluster). This replaces the
      earlier follow-ups (Qwen3-Embedding 0.6B/4B/8B, all-mpnet-base-v2), which are no longer planned.
- [ ] Fallback: **class-level alignment** (audio class means ↔ text class means, QAP), as in Blind Match.

## Phase 3 — Encoders

Provenance classes (from the encoder report): **clean** = no labels/text anywhere incl. corpus selection;
**label-assisted** = audio-only objective but label-curated corpus; **supervised**; **text-trained**.

| Role | Encoder | Class | Status |
|---|---|---|---|
| primary (clean anchor) | animal2vec — **pretrained** checkpoint only (8 kHz, MeerKAT; 24 blocks × 1024-d) | clean | **have** (raw fairseq `.pt`; convert once with `a2v2`) |
| primary | BirdMAE-L (32 kHz, 5 s) | label-assisted | **have** (Base + Large) |
| primary | BEATs, pretrained non-fine-tuned (avoid `iter3+` / AS-finetuned) | label-assisted | **have** `BEATs_iter3.pt` — verified SSL-only, not iter3+ (sha256 `8d1b2340…`, see encoder doc) |
| primary | EAT-base `*_pretrain` (not AS-2M fine-tuned) | label-assisted | to get |
| primary | BirdAVES-biox-large (HuBERT, 16 kHz) | label-assisted | to get (have AVES-bio base) |
| optional | OpenBEATs Base/Large | label-assisted | HF `shikhar7ssu/OpenBEATs-*` |
| upper bound | Perch 2.0 (species-supervised) | supervised | to get |
| text control | BioLingual, BEATs-NLM (NatureLM), CLAP / CLAP2 audio towers | text-trained | have CLAP/CLAP2; BioLingual on HF |

**Text encoders**: Qwen3-Embedding-8B, Qwen3-8B (mean pool) — **have**; CLAP / CLAP2 text towers used alone
(still unpaired w.r.t. our audio encoders); optionally a small sentence-transformer as a cheap baseline.

**Extraction rules (fixed before seeing results):**
- Primary: **last transformer layer, mask-aware mean pool** over time / patches, then **L2-normalise** — same for
  every encoder. BirdMAE: mean over patch tokens, not CLS. Perch: its official pooled embedding.
- AVES/BirdAVES change with zero padding → batch size 1 or identical clip lengths.
- animal2vec: hook the 24 block outputs; its `layer_results` are FFN teacher targets, not hidden states.
- BirdMAE input is a fixed 5 s window: for short clips pool only the patches that contain signal.
- Secondary: all-layer sweep and attentive pooling, reported separately. If we *select* a layer for the main
  result, select it **label-free** (e.g. lowest post-alignment Wasserstein / GW cost), never by eval accuracy.

## Paper-reproduction track: GeoWarP on audio (started 2026-11-29)

**Question:** does the method of Schnaus et al. 2026 (`papers/2610.09411v3.pdf`) work for audio ↔ text as it does for
images ↔ text? We follow the paper's protocol as closely as possible and run its own experiment code; code, commands
and the full list of differences: `pipeline/alignment/README.md` ("Paper reproduction on audio").

| | Setting |
|---|---|
| Encoders | X = **BEATs iter3** (last layer, 768-d), Y = **Qwen3-8B** with the paper's two poolings: generative token pooling (main; prompt "Imagine what it would sound like to hear: {}") and `qwen3-8b-mean` |
| Step 1 | **ESC-50**: training corpus folds 1–4 (1,600 clips → two disjoint halves of 800), validation + zero-shot set fold 5 (400). No captions: each clip gets one distinct text of its class from `llm_rich_v3` as its "caption"; zero-shot prompts = `templates_v1` averaged per class |
| Step 2 | **Clotho v2.1** (downloaded 2026-11-29, webdataset `~/datasets/wbs/clotho`; captions non-commercial): per-clip captions, the analogue of MS COCO. Training = development + validation (4,884), validation = evaluation (1,045); zero-shot on ESC-50 and UrbanSound8K (the CIFAR / ImageNet role). Text = the paper's three language models (Qwen3-8B gen, Qwen3-Embedding-8B, MPNet) + `qwen3-8b-mean`; audio grid starts with BEATs (AVES-bio, BirdMAE-L, EAT next) for the Sec. 4.3 geometry-vs-alignment analysis. Config `pipeline/alignment/configs/rosetta_clotho.yaml` |
| Study 1 | unpaired (Sec. 4.1): GeoWarP vs mini-vec2vec, 5 seeds, FOSCTTM / mean rank / zero-shot top-1, top-5 / label transfer; geometry scores (CKA, mutual k-NN, TSI, QSI) |
| Study 2 | few pairs (Sec. 4.4): p = 1 … 1000 known pairs, GeoWarP vs linear, orthogonal, ASIF, Local CKA (same pairs for all); supervised reference with all training pairs |
| Not reproducible here | cross-dataset setting (needs a second caption corpus, e.g. AudioCaps), Sec. 4.2 (non-audio domains), Sec. 4.5 (text-to-image) |
| Results so far (2026-11-29) | **ESC-50 done**: unpaired at chance (clip-level CKA 0.04, pseudo-captions); with pairs GeoWarP ≤ orthogonal Procrustes (e.g. 1000 pairs: 28.7 % vs 44.9 % zero-shot top-1). **Text–text control** on Clotho (MPNet vs Qwen3-Embedding): unpaired GeoWarP mean rank 1.3 / 1,045, so method and pipeline work at this size. **Clotho** BEATs vs text: CKA 0.32–0.38; runs in progress (`HANDOVER_rosetta_clotho.md`) |
| Status | `pipeline/alignment/reports/rosetta_esc50.md`, `rosetta_clotho_textctrl.md`; Clotho report in `~/embeddings/rosetta/out/reports/` |

## Phase 4 — Diagnostics, alignment, verification

**4a. Diagnostics before aligning** (null-calibrated with permutations): global CKA, local mutual-kNN overlap,
distance-spectrum agreement. If only *local* agreement is significant, a single orthogonal map is the wrong
hypothesis → weight GW / cluster-level methods. Also test whether these metrics predict final accuracy
(Rosetta's claim, untested on audio).

**4b. Method ladder** (same inputs: two unordered matrices; labels hidden):
1. identity / random rotation (floor)
2. class- or cluster-level QAP matching (Blind Match / mini-vec2vec style)
3. Gromov–Wasserstein (no shared coordinates needed)
4. **GeoWarP** (`unpaired_rosetta.WassersteinProcrustes`), sweep C, several seeds
5. MUSE / VecMap-style init + Procrustes refinement
6. few-pair Procrustes with 1, 5, 10, 50, 100, 500, 1,000 anchors — the steepness of this curve is a result
7. fully paired Procrustes (linear ceiling); CLAP / BioLingual native zero-shot (paired-training reference)

**4c. Verification with labels** — "better than random" is fixed in advance:
- Metrics at each label level: zero-shot / label-transfer accuracy, cluster↔class matching (Hungarian), FOSCTTM.
- Null: random orthogonal maps + shuffled text labels → empirical p-value (≥ 50 runs while iterating, ≥ 100 for
  reported numbers).
- Gate (decision 7): above chance *and* p < 0.05 vs null, consistent over ≥ 3 seeds, on ≥1 dataset at ≥1 label
  level. Note: with class-level alignment and ~10 classes, chance is ~10 % and the null is coarse — use enough null
  runs and report per-class matches, not just accuracy.
- **Report every run** (all seeds, failures included), not only the best.

**4d. Negative controls**: shuffled class frequencies; domain mismatch (e.g. text from a different taxon);
call-level vs species-centroid embeddings; whitening / PCA on vs off.

## Phase 5a — If it works: apply to unlabelled animals

- [ ] Natural targets: the unlabelled parts of **MeerKAT, OpenWhistle, U-AnuraSet, MarmAudio**, and the
      unannotated fruit-bat files — same domain as their labelled eval sets.
- [ ] Output per clip: top-k nearest descriptions; per cluster: dominant description.
- [ ] Label-free sanity checks: stability across seeds and C, agreement between the top encoder combos, listening
      to a few clips per cluster.

## Phase 5b — If it stays random: cheap fixes, then fine-tuning

Cheap first: pooling / whitening / PCA; more text variety; class-level instead of sample-level; GW instead of
orthogonal map; a few anchors (does a small seed set rescue it, as in word translation?).

Fine-tuning is **owned by a teammate and runs in parallel** as the deadline fallback (decision 9); this track only
does the training-free improvements above. For reference, the fine-tuning options:
1. **Audio, still label-free**: continue SSL pre-training on in-domain unlabelled audio (e.g. MeerKAT,
   OpenWhistle pretraining split), re-embed, retry — keeps the "no pairs" claim.
2. **Audio, light supervised**: small projection head trained on a *few* labelled clips; report pairs needed.
3. **Text**: domain prompting / descriptions (perceptual prompting raised audio–LLM agreement for BEATs ↔ Qwen3).
Each variant goes back through Phase 4 with the same gate.

**Fine-tuning track, decided 2026-11-28** (details, commands, smoke-test numbers and open questions:
[`docs/FINETUNE_EAT.md`](FINETUNE_EAT.md)): option 1 only — **one** run, one seed, one learning rate.
- Model: **ESP `esp-aves2-eat-all`** (EAT ViT-B, self-supervised only, AudioSet + ~12k h bioacoustics).
- Objective: **EAT's own objective** (EMA-teacher self-distillation, inverse block masking, frame + utterance loss),
  official code (`external/EAT`, fairseq), continued from ESP's weights. No labels, no text.
- Data: **unlabelled MeerKAT**, all 380,669 ten-second clips except the evaluation manifest's source clips.
- Compute: 4 × H100 on LRZ (`slurm/eat_continue_meerkat.sbatch`), 3.0 M clips (62.5k updates), < 6 h.
- Output: embeddings `~/embeddings/eat-all/meerkat/` (before) and `~/embeddings/eat-all-ft-meerkat/meerkat/` (after);
  evaluation is a separate step in the alignment pipeline.

## Phase 6 — Results and demo

- [ ] Heatmap: audio encoder × text encoder → accuracy over chance, per dataset and label level.
- [ ] Curve: accuracy vs number of anchors (0 = unpaired), CLAP / BioLingual zero-shot as reference lines.
- [ ] Scatter: diagnostic (CKA / mutual-kNN) vs alignment accuracy.
- [ ] Table: encoder provenance class vs result (does label/text exposure explain alignability?).
- [ ] Demo: play an unlabelled animal clip → show nearest descriptions.

## Suggested split (parallel tracks)

| Track | Owner | Depends on |
|---|---|---|
| Envs + audio embedding extraction, encoder manifests (Phase 0, 3) | | — |
| Datasets: download subsets, manifests, labels, splits, resampling (Phase 1) | | — |
| Text generation + text embeddings (Phase 2, 3 text) | | label lists from Phase 1 |
| Diagnostics + alignment ladder + null / gate harness (Phase 4) | | can start on toy embeddings |
| Plots + demo (Phase 6) | | Phase 4 output format |

## Next steps (delivery order, round 1)

1. **BEATs end-to-end on ESC-50**: manifest → cache → GeoWarP + shuffled-text / random-rotation baselines →
   results JSON → viewer.
2. Same path on **zebra finch**; freeze the prompts and the bird-disjoint split.
3. Add **BirdMAE-L** (and animal2vec once converted) only once the first route is stable; then the CLAP reference.
4. **MeerKAT** class-balanced subset → connect to the unlabelled-clip demo.
5. Then, if time: few-pair / full Procrustes curves, centroid oracle panel, more encoders, layer sweep.

## Still open

1. Exact template list and readable class names per dataset.
2. Time-expansion factor per dataset.
3. Label-free criterion for the secondary layer selection.
4. ~~Class-level vs sample-level~~ — decided: clip-level headline, centroid QAP as oracle panel.
5. ~~Start order~~ — decided: ESC-50 first (pipeline / positive control), then zebra finch, then MeerKAT.
