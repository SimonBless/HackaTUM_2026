# The story so far: can an animal-sound encoder and a text encoder be aligned without pairs?

*Written 28 Nov 2026 for people joining the project. It is a narrative version of the material in
[`PLAN.md`](PLAN.md), [`RESULTS.md`](RESULTS.md) and [`HANDOFF.md`](HANDOFF.md). Those remain the sources of record;
this file explains the reasoning in order. If a number here disagrees with `RESULTS.md`, `RESULTS.md` wins.*

> **Code paths deprecated (2026-11-28):** the alignment/classification pipeline described here (`align.py`, `evaluate.py`, `experiment.py`, `screen.py`, `run_experiment.py`, `run_queue.py`, `geometry_screen.py`, `summarize_*.py`) moved to `src/hackatum/deprecated/` and `deprecated/scripts/`. See [`deprecated/README.md`](../deprecated/README.md). New alignment work goes into `pipeline/alignment/`.

---

## 1. The question

Two kinds of neural networks exist that were never meant to talk to each other.

- **Animal-audio encoders** (BEATs, BirdMAE, animal2vec, AVES) turn a short recording into a vector. They were
  trained only on audio, mostly by self-supervision: predict masked parts of a spectrogram, no words involved.
- **Text encoders** (Qwen3-Embedding, the text tower of CLAP) turn a sentence into a vector. They were trained
  only on text.

The *Platonic Representation Hypothesis* and the 2026 "Rosetta Stone" paper by Schnaus et al. (TUM, vendored in
[`unpaired-rosetta/`](../unpaired-rosetta/)) claim that independently trained models converge on similar
**geometry**: the way points are arranged relative to each other looks alike across modalities, even though the
coordinate systems differ. If that is true for animal sounds and language, one could find a single rotation that
maps the audio space onto the text space **without ever seeing an audio–text pair**. Play an unlabelled meerkat
call, rotate its vector into text space, read off the nearest descriptions: "a loud, harsh call given when a
predator is detected".

That is the headline hypothesis of this hackathon project:

> Audio encoders and text encoders, trained separately, share enough geometry that an unlabelled animal call can be
> described by its nearest text, with labels used **only to score** the result, never to fit it.

The research surveys written at the start (`docs/*-deep-research*.md`) found that nobody had tried this for
animal sounds. They also found cautionary evidence: speech-to-text work finds robust *local* neighbourhood
agreement but no reliable *global* shared geometry, and one direct sound-to-text attempt found that a learned linear
map was worse than doing nothing. So the plan expected partial success at best: coarse structure (species, call
family) might align while individual calls do not.

## 2. What "unpaired" means here, precisely

This matters because it is easy to over-claim. The team settled the wording after an external review
([`PLAN_REVIEW.md`](PLAN_REVIEW.md)):

| Genuinely unpaired | Uses supervision, reported but labelled as such |
|---|---|
| The fit sees two unordered sets of vectors: all audio clips of the fit split, and all text descriptions. No row of one is tied to a row of the other. | **Paired Procrustes** (all pairs or a few pairs per class): the linear ceiling, needs clip–text pairs. |
| Labels are read in exactly one module, `evaluate.py`, and only to compute accuracy and p-values. The alignment API accepts plain numeric arrays only, so it *cannot* read labels. | **Class-centroid matching**: centroids are built from labels, so labels shape the fit. |
| Random-rotation and shuffled-text nulls. | **CLAP-based "bridge" methods**: CLAP itself was trained on web audio–text pairs. No *task-specific* pairs and no labels are used, but it is not supervision-free. |

The agreed claim boundary is: **"no task-specific audio–text pairs and no labels in fitting"**. Not "no supervision at
all". Class names do seed the text descriptions, and most "self-supervised" audio encoders saw labels indirectly
through how their training corpora were curated. Only the pretrained animal2vec checkpoint is fully label- and
text-free, and it was pretrained on MeerKAT audio, so it is in-domain for that dataset.

## 3. How the experiment was set up

### 3.1 The pipeline

Everything is one linear pipeline with a cache between every step, so the expensive parts (running encoders on GPU)
happen once and the cheap parts (alignment, scoring) can run thousands of times on CPU.

```
dataset zip ──► manifest ──► audio embeddings (all layers, cached) ─┐
                                                                    ├──► fit a map ──► score with labels ──► results JSON ──► viewer
class names ──► text sets ──► text embeddings (cached) ─────────────┘        │
                                                              nulls: random rotations + shuffled text
```

- **Manifest** (`src/hackatum/manifest.py`): one parquet per dataset, one row per clip: `clip_id`, path to a mono
  WAV, duration, labels at three levels (`species`, `call_type`, `caller_id`), and a frozen `split` of `fit`,
  `heldout` or `unlabelled`. Splits were frozen before any experiment. The zebra finch split is **bird-disjoint**:
  every bird is entirely in one split, so the held-out numbers are for birds never seen when fitting.
- **Audio embeddings** (`embed_audio.py`): every clip is resampled to the encoder's native rate (soxr), run through
  the encoder, and the residual-stream output of **every** transformer block is mean-pooled over time to one
  vector per clip per layer, stored as float16. The rule fixed in advance: the last layer is the primary result,
  other layers are a secondary sweep.
- **Text embeddings** (`embed_text.py`): every description is embedded as its own point. Nothing is averaged per
  class, because the unpaired method needs many distinct text points, not 7 to 11 class means.
- **Alignment** (`align.py`): `fit(method, X_audio, Y_text, seed, **params)` returns a `Mapper` holding a map
  `W` with orthonormal rows. Preprocessing follows the Rosetta paper: L2-normalise, optional PCA / whitening /
  all-but-the-top per side (fitted on each side separately, never jointly), then subtract each side's own mean and
  normalise again.
- **Scoring** (`evaluate.py`): see §3.4.
- **Results**: one JSON per run in `results/` (about 3,100 committed), summarised by `deprecated/scripts/summarize_results.py`
  into `results/summary.md`. A job-queue runner (`deprecated/scripts/run_queue.py`) ran hundreds of configurations overnight on
  20 CPU cores.
- **Viewer** (`scripts/make_viewer.py`): one self-contained HTML page per run with playable clips, their top-3
  descriptions, the true label marked "used only for scoring", and a PCA scatter of mapped audio against text.

### 3.2 Datasets

The plan started with three and grew to seven as the night went on.

| Dataset | Clips | Classes | Role |
|---|---|---|---|
| **ESC-50** | 2,000 | 50 everyday sound classes (dog, rain, siren, …) | Pipeline check and positive control. Not animal-specific. CLAP almost certainly trained on it (95% zero-shot), so it is excluded from bridge claims. |
| **Zebra finch** (Elie & Theunissen) | 3,384 | 11 call types | The clean, fast iteration set. Bird-disjoint held-out split makes it the best test set. |
| **MeerKAT** | 2,100 labelled + 2,000 unlabelled | 7 call types (cc, sn, soc, al, agg, mo, ld) | The hardest set and the intended demo target: the 2,000 unlabelled clips are what we would eventually describe. |
| Watkins marine mammals | 1,645 | 31 species | Added overnight for more classes. Accuracies inflated: cuts of one recording land in both splits. |
| animal_sounds | 2,923 | 27 (dog bark contexts, giant otter, macaque, orca) | Added overnight. |
| animal_mix | 4,650 | 84 "animal + call" classes pooled from the above | Built to test whether more classes help identifiability; random subsets of 5, 10, 20, 40 classes exist. |
| inat_mini | 1,227 | 120 bird species | Hard: encoders cluster by recording, not species. |

### 3.3 The two sides of the alignment

**Audio encoders**, all frozen, all layers cached:

| Encoder | Provenance | Notes |
|---|---|---|
| **animal2vec** (MeerKAT pretrained, 24 × 1024-d, 8 kHz) | Clean: no labels or text anywhere | The only fully label-free encoder, but in-domain for MeerKAT and truncates zebra finch audio above 4 kHz. |
| **BEATs** `iter3` (12 × 768-d, 16 kHz) | Label-assisted (AudioSet corpus curation) | Verified not to be the label-distilled `iter3+`. |
| **BirdMAE** Base and Large (32 kHz) | Label-assisted (Xeno-canto) | Fixed 5 s input; only signal-bearing patches are pooled. |
| **AVES-bio** (HuBERT, 16 kHz) | Label-assisted | Strongest on zebra finch together with BirdMAE. |
| **CLAP** (`larger_clap_general`) and **CLAP2** audio towers | Text-trained | References and bridge, never evidence for the unpaired claim. |
| Concatenations `cat_a2v_aves`, `cat_a2v_aves_beats` | | Whitened 256-d per encoder, tried late in the night. |

**Text encoders**: Qwen3-Embedding 0.6B, 4B and 8B (last-token pooling, no instruction, as in the Rosetta paper),
and the text towers of CLAP, CLAP2-small and CLAP2-large. Qwen3-Embedding-4B became the workhorse because the 8B
model did not fit the 12 GB GPU in bf16 and later showed no gain when run in 8-bit.

**Text sets**, the main design problem of the project. Each entry below is a different way to turn a class into
many text points (`configs/`, `src/hackatum/text_sets.py`):

| Text set | What it is | Example (meerkat close call) |
|---|---|---|
| `templates_v1` | 22 prompt templates × readable class name | "a field recording of meerkat close call" |
| `descriptions_v1` | 6–8 hand-written generic descriptions per class (acoustics, behaviour, context) | "Soft contact call given almost continuously while foraging…" |
| `combined_v1` | both of the above | |
| `acoustic_v2` | acoustic properties only, never naming the animal or call | "A soft, short, low-pitched note of about a tenth of a second, repeated every few seconds." |
| `context_v2` | behavioural context only, no acoustics | "Keeps the group together while the animals dig for prey with their heads down." |
| `names_v2` | bare class name plus synonyms | "close call", "cohesion call" |
| `rich_v2` | acoustic_v2 + context_v2 + descriptions_v1 | |
| `llm_v3` | 30 acoustic-only descriptions per class generated by a local Qwen3-8B, filtered for leaked class or animal words | |
| `llm_rich_v3` | llm_v3 + rich_v2 | |

Descriptions were written from the literature (Elie & Theunissen 2016 for zebra finch, Manser's meerkat work) but
several were written from memory by coding agents and still need a human check (Watkins dolphins, giant otter,
zebra finch thuk/tuck/whine).

### 3.4 How success is measured

The primary metric is **top-1 label transfer at clip level**: map each clip into text space, find its nearest text,
and predict that text's class. Because every class has several paraphrases, each class is scored by its *best*
text first, so repeated descriptions cannot inflate top-k. Also recorded: top-3, mean-over-texts accuracy, a
hubness-corrected variant (CSLS), a balanced-assignment variant (Sinkhorn), and cluster accuracy (k-means on the
mapped audio, Hungarian-matched to classes).

Accuracy alone is not enough, because with 7 classes chance is 14% and a lucky rotation can score 20%. Every run is
therefore compared against two **nulls**, each with 50 draws (20 while screening):

1. **Random rotations**: Haar-random maps with the same preprocessing. Answers "is this better than any rotation?"
2. **Shuffled text labels**: the same map, but the class attached to each text is permuted. Answers "does the
   map put clips near the *right* texts, or just near *some* texts?"

A run **passes the gate** (plan decision 7) if accuracy is above chance and the empirical one-sided p-value is below
0.05 against *both* nulls, consistently over at least 3 seeds. With 20 nulls the smallest possible p is 0.048, so 50
nulls are used for anything quoted. The whole programme is exploratory: configurations were chosen with labels on the
fit split, so only **held-out** numbers are quoted as results.

### 3.5 The method ladder

All methods share the same API and preprocessing, so they differ only in how `W` is found.

| Method | Supervision | What it does |
|---|---|---|
| `random_rotation` | none | The floor. |
| `geowarp` | none | The Rosetta method: k-means both sides into C clusters, match cluster centroids by a quadratic assignment problem on their centred kernels (several restarts, averaged), read out an orthogonal map, then refine by alternating Hungarian matching and Procrustes (Wasserstein Procrustes). Runs in 1.5–6 minutes per fit. |
| `cluster_qap` | none | Our simpler variant: k-means the audio into m × C clusters, match clusters to the C class text points by kernel agreement (exhaustive for small C, else a local search or Gromov–Wasserstein), every clip votes for its cluster's class, Procrustes on the votes. |
| `identity` | CLAP's own training | CLAP audio against CLAP text in the shared space: the zero-shot baseline. |
| `pivot` | CLAP as bridge | Map the animal encoder onto CLAP's **audio** tower using the same clips through both (free row-aligned pairs, no labels), then score against CLAP text. Optionally also map Qwen3 text into CLAP text through the same strings and ensemble. |
| `pseudo_procrustes` | CLAP as bridge | CLAP zero-shot labels the clips; the most confident 30–50% within each predicted class become (clip, class-mean text) pairs; orthogonal Procrustes from the animal encoder into the text space. Optional self-training rounds. |
| `procrustes_fewpair` | oracle: k pairs per class | Reference curve: how little supervision is enough? |
| `procrustes_full` | oracle: all pairs | The linear ceiling. |
| `centroid_qap` | oracle: class centroids | Does coarse class geometry even match? |

Runs that use anchors, pairs or centroids carry `"oracle": true` in their JSON and are never reported as unpaired.

## 4. What happened, in order

### 4.1 First light: the pipeline works, the hypothesis does not (03:00–04:30)

The first end-to-end runs were BEATs × Qwen3-Embedding-4B on ESC-50 with `combined_v1` text. The numbers set the tone
for the night:

| Setting (fit split) | Chance | Random rotation | GeoWarP | 5 pairs/class | All pairs |
|---|---|---|---|---|---|
| ESC-50, BEATs ↔ Qwen3-4B | 2.0% | 1.3% | 1.4–1.9% | 60.7% | 77.6% |
| Zebra finch, BEATs ↔ Qwen3-4B | 9.1% | 9.6% | 5.0–8.8% | 56.4% | 65.0% |
| Zebra finch, BirdMAE-L ↔ Qwen3-4B | 9.1% | | 8.8–9.5% | | 72.9% |
| Zebra finch, animal2vec ↔ Qwen3-4B | 9.1% | | 7.6% | | 69.3% |

Two things at once. **A linear map exists**: with pairs, one rotation gets 65–78%, and even 5 pairs per class get
near 60%. The encoders are not the bottleneck. **But the unpaired search does not find it**: GeoWarP sits at chance
on every animal-encoder × text-encoder pair, across seeds.

Was the pipeline broken? The **positive control** said no: CLAP audio ↔ CLAP text on ESC-50, which by construction
share a space, reached 19.1% with GeoWarP (chance 2%, p = 0.02). So the machinery can find structure when it is
there. But even in that favourable case it only reached 19%, and other cluster counts or text sets fell back to
chance. The search is weak in our regime: a few dozen texts per class against thousands of noisy clips.

### 4.2 Diagnosing the failure: the geometry screen (04:30–06:00)

Rather than sweep blindly, the team built an **oracle diagnostic** (`deprecated/scripts/geometry_screen.py`, package A of the
[overnight plan](OVERNIGHT_PLAN.md)) that uses labels to ask: *where could unpaired matching possibly work?* For every
dataset × audio encoder × layer × audio preprocessing × text encoder × text set × text preprocessing (about 160,000
rows) it computes, at class level:

- the correlation between the audio class-centroid kernel and the text class-centroid kernel under the **true**
  class matching, and a z-score / p-value of that against random permutations of the classes;
- the **rank of the true matching** among all permutations, and the accuracy of the *best-fitting* permutation;
- at clip level: k-means purity, 1-NN accuracy, and a cross-validated paired Procrustes accuracy.

The answer explains everything that followed. On zebra finch the true matching fits the geometry clearly better than
a random one (z ≈ 3–5, p ≈ 0.001); on ESC-50 overwhelmingly so (z ≈ 20–26); on MeerKAT weakly (z ≈ 2–3). **So the
shared geometry is real.** But a *wrong* permutation fits even better than the true one in 100% of zebra finch and
MeerKAT configurations and 97.5% of ESC-50 ones. With 7 to 11 classes the matching problem is under-determined: many
permutations explain the class geometry about equally well, and the truth is rarely the maximum.

Two more facts from the screen shaped the next steps. **Descriptions beat templates by a wide margin**: free-text
descriptions line up with audio geometry far better than "a sound of X". And **audio clusters are not call types**:
k-means purity is 0.40–0.52 on zebra finch and 0.29 on MeerKAT (0.90 for CLAP on ESC-50). GeoWarP starts from
k-means, so it starts from the wrong objects.

### 4.3 Does anything rescue the unpaired search? (05:00–08:00)

The overnight plan listed levers in order: make the problem identifiable, better text, better audio view, GeoWarP
settings. Each was tried:

- **Tuning on the positive control** (clusters 20/50/100, more restarts, PCA 64/128/256): the 19% did not move
  reliably.
- **Better text** (v2 acoustic / context / rich sets, then 30 LLM descriptions per class): clearly better in the
  screen, but GeoWarP stayed at chance.
- **Audio preprocessing** (centring, PCA, whitening, removing the top principal directions, middle layers): changed
  the screen rankings, not the unpaired outcome.
- **`cluster_qap`** with class-level text points: the best unpaired lead of the night, zebra finch with AVES layer 3
  ↔ Qwen3-4B at 16–17% (chance 9.1%) on both fit and held-out, but only 2 of 5–7 seeds passed the gate.
- **Anchors** (k known classes as pairs): they lift their own classes and nothing else; no transfer to unknown
  classes.
- **More classes**, the most direct test of identifiability, using random subsets of the 84-class `animal_mix`:

  | Classes | CLAP ↔ CLAP GeoWarP | BEATs ↔ Qwen3 GeoWarP | BEATs ↔ Qwen3 paired ceiling |
  |---|---|---|---|
  | 5 (chance 20%) | 52% | 1% | 91% |
  | 10 (10%) | 21% | 14% | 85% |
  | 20 (5%) | 8% | 5% | 81% |
  | 40 (2.5%) | 3% | 2% | 78% |

  More classes do not help. They hurt: even the positive control loses identifiability as the class count grows,
  while the paired ceiling stays high. The problem is not a lack of shared structure. It is that the structure
  does not identify the matching.

### 4.4 Changing the question: bridging through CLAP (05:00–09:00)

If unpaired alignment is unidentifiable in this regime, is there a route that still uses **no task-specific pairs
and no labels**? Yes: use a general-purpose audio–text model as a bridge. CLAP (`larger_clap_general`, LAION) was
trained on web audio with captions, nothing about meerkats or finches. Two bridge methods were built
(`BRIDGE_METHODS` in `align.py`):

1. **Pivot**: the same clips pass through the animal encoder and through CLAP's audio tower, which gives free
   row-aligned pairs. A ridge map from animal encoder to CLAP audio is fitted on them. Texts come from CLAP's text
   tower. Optionally Qwen3 text is mapped into CLAP text through the same strings and the two text views are
   ensembled.
2. **Pseudo-label Procrustes**: CLAP zero-shot assigns every clip a class; the most confident 30% per class become
   (clip, class-mean text) pairs; an orthogonal map from the animal encoder into the text space is fitted on them.

A critical detail found around 07:00: **centring both sides is essential**. Without subtracting each side's mean,
CLAP zero-shot and the pivot both sit around 11% on zebra finch. With centring, CLAP zero-shot jumps to 27%. The
earlier "CLAP zero-shot 12%" numbers were uncentred; centring is now the default (`--param center=true`).

Held-out results, 50 nulls each, methods deterministic so seeds agree:

| Dataset | Chance | CLAP zero-shot (centred) | Best bridge | Paired ceiling (fit split, whitened audio) |
|---|---|---|---|---|
| Zebra finch, 11 call types, held-out birds | 9.1% | 27.2% | **33.8%** pseudo-label Procrustes, animal2vec → CLAP text, `rich_v2` | 86% (BirdMAE-L) |
| MeerKAT, 7 call types | 14.3% | 18.1% | **25.0%** pivot, BEATs → CLAP audio → CLAP text, with Qwen3-4B text pivot | 70% (BirdMAE-L) |

Both pass the gate on held-out data. The gain over a fair CLAP baseline is about 7 points on both datasets. On
zebra finch the CLAP pseudo-labels are only 30% correct, yet the animal encoder fitted on them reaches 35% on the fit
split: the strong animal encoder cleans up the weak bridge. On Watkins (31 species) and the 84-class mix the
pseudo-label route also wins over CLAP zero-shot (20.0% vs 12.1%, 19.2% vs 16.1%, fit split).

What did **not** help the bridge: concatenating encoders, varying the pseudo-label fraction, self-training rounds
(lower on average), LLM-generated descriptions (39.6% fit but 28.6% held-out on zebra finch: overfits), Qwen3-Embedding-8B,
and CLAP2-large as the bridge model (weaker than LAION CLAP everywhere except animal_sounds).

A last question was whether one could **select a configuration without labels**. Label-free objectives (mutual
k-NN between mapped audio and texts, optimal-transport and Gromov–Wasserstein cost) correlate only weakly with
accuracy across bridge variants (mutual-kNN mean Spearman +0.24). Not strong enough to pick a model blind.

### 4.5 The parallel track: fine-tuning the audio side

Plan decision 9 kept fine-tuning out of the alignment track and gave it to a teammate as the deadline fallback.
The chosen route ([`FINETUNE_EAT.md`](FINETUNE_EAT.md)) keeps the "no pairs, no labels" claim intact: **continue
EAT's own self-supervised pretraining** of ESP's `eat-all` checkpoint (AudioSet + 12k h bioacoustics) on all
380,669 unlabelled 10 s MeerKAT clips, minus the evaluation clips. One run, one seed, one learning rate, 4 × H100 on
LRZ, under 6 hours. Everything was verified locally (data shards bit-identical, checkpoint conversion, normalisation
constants, smoke training with no collapse, resume). The before-fine-tuning embeddings exist
(`~/embeddings/eat-all/meerkat/`); the after ones arrive when the cluster job has run. Evaluation goes back through
the same alignment pipeline.

## 5. What we know now

1. **Pure unpaired alignment between animal-audio encoders and text encoders does not work in this regime.** About
   a thousand GeoWarP and cluster-matching runs, seven datasets, five audio encoders, six text encoders, nine text
   sets, many preprocessings: all at chance.
2. **The reason is identifiability, not absence of shared geometry.** The true class matching fits better than a
   random one, often much better, but a wrong matching fits better still in essentially every configuration, and
   more classes make it worse. This is a finding, not a failure, and it belongs in any write-up next to the
   negative result.
3. **A linear map between the spaces exists.** With pairs one orthogonal map reaches 70–86% (audio whitened after
   PCA to 64 dimensions); with one pair per class, 22–45%.
4. **Bridging through a general-purpose CLAP works modestly** and honestly: no task-specific pairs, no labels, 33.8%
   on held-out zebra finch birds and 25.0% on MeerKAT, about 7 points over CLAP alone. Centring is what makes it
   work.
5. **Text matters more than encoders**: descriptions beat templates, acoustic-only text works best for the pivot,
   and LLM-generated text overfits.
6. **MeerKAT is hard for everyone**: k-means purity 0.29 at chance 0.14; every method's weakest dataset.

## 6. Where to be careful when quoting

- Every configuration was chosen with labels on the fit split. Quote **held-out** numbers only, and say "exploratory".
- There was no single configuration frozen before seeing held-out results, which the plan originally called for.
- Say "no task-specific audio–text pairs and no labels in fitting". Do not say "no supervision at all".
- ESC-50 is contaminated for CLAP and must not be used for bridge claims.
- Watkins accuracies are inflated by recording overlap between splits; sample rate alone predicts species at 43%.
- Several hand-written and all LLM-written descriptions were produced without expert review.

## 7. What comes next

1. **Demo**: freeze one bridge configuration per dataset (zebra finch: pseudo-label Procrustes, animal2vec, `rich_v2`;
   MeerKAT: pivot, BEATs with Qwen3 text pivot), apply it to the 2,000 unlabelled MeerKAT clips, build viewer pages.
2. **Fine-tuning track**: start from the bridge's pseudo-labels instead of nothing; compare the EAT-continued encoder
   inside the same bridge.
3. **Human check** of the descriptions written from memory.
4. **Report** the unpaired negative result together with the identifiability analysis.

## 8. Where to look

| Need | Place |
|---|---|
| Current state, commands, storage paths | [`HANDOFF.md`](HANDOFF.md) |
| All numbers with tables | [`RESULTS.md`](RESULTS.md), `results/summary.md`, `results/summary/pivot.md` |
| The full plan and the decisions table | [`PLAN.md`](PLAN.md) |
| Why the scope was cut and how the claim was worded | [`PLAN_REVIEW.md`](PLAN_REVIEW.md), [`PLAN_REVIEW_UPDATE.md`](PLAN_REVIEW_UPDATE.md) |
| What was tried overnight and in which order | [`OVERNIGHT_PLAN.md`](OVERNIGHT_PLAN.md) |
| Background on methods, encoders, datasets | `docs/*-deep-research*.md` |
| Method implementations (**deprecated**) | `src/hackatum/deprecated/align.py` (methods), `evaluate.py` (scoring, nulls, gate), `experiment.py` (one run), `screen.py` (geometry screen); scripts in `deprecated/scripts/` |
| Text sets and class names | `configs/class_names.yaml`, `configs/descriptions*/`, `configs/templates.yaml`, `src/hackatum/text_sets.py` |
| Fine-tuning track | [`FINETUNE_EAT.md`](FINETUNE_EAT.md) |
