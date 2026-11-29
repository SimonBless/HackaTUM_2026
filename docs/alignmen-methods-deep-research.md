# Unpaired and Few-Pair Alignment of Independently Trained Embedding Spaces, with an Emphasis on Audio and Animal Vocalizations

*Merged 2026-11-28. **Part A** documents the vendored GeoWarP implementation in `unpaired-rosetta/`
(read line by line and compared with the paper, `papers/2610.09411v3.pdf`), including the paper's exact Qwen3 text-encoder
protocol and metrics. **Part B** is the original deep-research report on alignment methods, unchanged. Encoders: see the
[encoder doc](audio-encoders-deep-research.md); datasets: the [datasets doc](dataset-deep-research-report.md).*

**How Part A relates to the survey.** The survey describes GeoWarP as k-means/QAP (low-rank GW) initialisation, an
orthogonal read-out and Wasserstein-Procrustes refinement; the code matches that (§2.1). Points the survey does not
cover but that matter for us:
- With our dataset sizes (a few thousand clips per side) n < b = 10,000, so every initialisation restart clusters the
  whole set and restarts differ only by seed (§2.2).
- C = 30 clusters exceeds the number of call types (8–21), so C must be swept, as `PLAN.md` Phase 4b already says.
- The paper assumes d_X ≤ d_Y: audio (768–1280-d) must be X and Qwen3 text (4096-d) Y (§2.5).
- FOSCTTM assumes item-level pairs; with few distinct texts per class it is dominated by ties, so label-transfer /
  zero-shot accuracy is the better primary metric (§2.5, `PLAN.md` Phase 4c).

## Part A — The vendored `unpaired-rosetta` code (GeoWarP)

### 2. Rosetta repository (`unpaired-rosetta/`, vendored)

Upstream commit `fdfad84` ("Add progress bars to notebook"; the only commit before it is `caa1816` "Initial release").
Submodules (SUE, STRUCTURE, SOTAlign, RAE, Scale-RAE) were **not** initialised. GeoWarP does not need them; only the baselines and the text-to-image experiments do.
Paths in this section are relative to `unpaired-rosetta/`.
The paper is `papers/2610.09411v3.pdf` (v3); `pdftotext -layout` gives a greppable text version.

#### 2.1 Where GeoWarP lives (paper Algorithms 1 and 2 mapped to code)

The library is small: `unpaired_rosetta/` holds about 1,100 lines, and the method itself is in five files.
The public entry point is `from unpaired_rosetta import WassersteinProcrustes`.

| Paper step | File : function | Notes |
|---|---|---|
| Preprocessing (centre with the training mean, unit norm) | `linalg.py : center_and_normalize`, called in `wasserstein_procrustes.py : WassersteinProcrustes._fit` | Means are stored as `mean_x` and `mean_y`, and reused for pairs and validation |
| Alg. 2, lines 4–5: S restarts, random batches of b rows | `geometric_initialization.py : GeometricInitialization.__call__`, `.draw_restart` | **If a space has ≤ b rows, every restart uses all rows**, so restarts differ only in their k-means and solver seeds |
| Alg. 2, line 6: k-means into C centres | `geometric_initialization.py : kmeans_centers` | sklearn `KMeans(n_clusters=C, init="k-means++", random_state=seed)` with defaults, on 1 thread (`determinism.KMEANS_THREADS`) |
| Alg. 2, line 7: match centres by max CKA, a QAP | `geometric_initialization.py : cka_matching_costs` builds the costs (`centered_kernel`, and `jointly_centered_kernels` when there are pairs). `qap.py : MPOptQAPSolver.solve / .build / .graphical_model_costs` turns them into a `pylibmgm.GmModel` and runs `pylibmgm.QAPSolver` | Koopmans–Beckmann form `Tr(-K_A P K_B Pᵀ)`. Costs are shifted to be non-positive. The model is a dense graph with C² assignments and about C⁴ edges (810k for C = 30) |
| Alg. 2, line 8: average `M = 1/(SC) Σ A_sᵀ P_s B_s` | `geometric_initialization.py : solve_restart` (per-restart `(1/C) A_sᵀ P_s B_s`), then `torch.stack(...).mean(0)` in `__call__` | Restarts can run in parallel processes (`num_workers`, spawn context) with identical results |
| Alg. 2, line 9: batched Hungarian read-out on `X M Yᵀ` | `wasserstein_procrustes.py : WassersteinProcrustes.readout` → `assignment.py : batched_hungarian_matching` → `hungarian_matching` (SciPy `linear_sum_assignment`, float64) | Both sets are shuffled once, then block i of X is matched to block i of Y with blocks of b rows. This gives `min(n, m)` pseudo-pairs |
| Alg. 1, line 5: first Procrustes | `wasserstein_procrustes.py : procrustes` → `linalg.py : polar` (SVD `U Vᵀ`, falling back to float64) | |
| Alg. 1, lines 6–9: R refinement steps (Wasserstein Procrustes) | `wasserstein_procrustes.py : WassersteinProcrustes.refinement_step` (loop in `_fit`) | Each step draws a random batch of b rows per side, does one Hungarian match on `X_B W Y_Bᵀ`, then Procrustes |
| Apply the map | `.transform(x)` (centre, normalise, then `@ W`) and `.similarity(x, y)` (cosine after the map) | |

A line-by-line re-implementation is also in the notebook `unpaired_rosetta.ipynb`, cells 13–23.
`tests/test_notebook.py` checks that the notebook and the library are equivalent.
`unpaired_rosetta/ablation/` holds the alternative initialisations, read-outs, refinements and QAP solvers used in the appendix ablations.

#### 2.2 Hyperparameter defaults vs the paper

`WassersteinProcrustes.__init__` (`wasserstein_procrustes.py`, lines 52–60) and `GeometricInitialization.__init__` set these defaults:
`num_clusters=30` (C), `num_restarts=30` (S), `batch_size=10_000` (b), `num_iterations=100` (R).
They **match the paper** (Alg. 1 and 2 headers: C = 30, S = 30, b = 10⁴, R = 100).

The MPOpt settings in `qap.py : MPOptQAPSolver` also match paper App. A ("Reproducibility"):
- batch of 100 dual iterations, 10 greedy generations
- stopping rule p = 0.1 and k = 100, with at most 1000 batches

The other defaults: `num_workers=1`, `num_threads=1`, and 4 torch threads during `fit` (`determinism.FIT_THREADS`).

**Our data is small.** We expect about 5,000 clips or fewer per side after the disjoint split, so b = 10,000 > n. As a result:
- Each init restart clusters the *whole* set.
- Each refinement step is a full n×m assignment (`block_size = max(n_x, n_y)`). That is cheap at 5k, and the 100 refinement steps then see the same data each time.
- The paper's sensitivity sweep (App. A, Fig. 8) shows that more restarts help. With n < b, restart diversity comes only from the k-means seed.
- With only around 10 call types per species, C = 30 clusters is larger than the number of semantic classes. **C should be swept** (e.g. 5, 10, 20, 30).

#### 2.3 Preprocessing and the disjoint halves

1. **On load** (`embeddings.py : load_rows → reduce_texts`), every row is L2-normalised. A text file holding several texts per item (`[N, T, d]`, NaN-padded) is processed in three steps:
   - normalise each text
   - take the nan-mean over texts
   - normalise again

   Files are stored in bfloat16 and cast to float32.
2. **In the aligner** (`WassersteinProcrustes._fit`), the mean of each side's *own training set* is subtracted, and rows are normalised again (`center_and_normalize`, floor 1e-10). Known pairs and validation rows use the same training means.
3. **Disjoint halves** (`evaluation.py : disjoint_split`) take one random permutation of the paired corpus. The first ⌊N/2⌋ items go to X and the rest to Y; an optional `size` truncates each half, and an assertion checks they are disjoint. The cross-dataset setting uses `independent_split` instead. The experiment wrapper is `experiments/alignment.py : load_training_data`.
4. **Validation** (`evaluation.py : retrieval_metrics`) shuffles a *separate* paired set independently on each side, then computes FOSCTTM with mid-ranks for ties. The aligner only ever sees `similarity(queries, keys)`.

#### 2.4 Few known pairs

The API is `aligner.fit(samples_x, samples_y, paired_x, paired_y)`, with row-aligned pair tensors `[p, d_X]` and `[p, d_Y]` (or None).
The pairs are drawn by `evaluation.py : sample_pairs`, which is nested across p for a fixed seed.

Inside the aligner the pairs are used in three places:
- **Preprocessing.** Pairs are centred with the training means of the *unpaired* sets.
- **Initialisation (Lemma 3).** `cka_matching_costs` centres the centres and the pairs jointly (`jointly_centered_kernels`). The pairs then add only a *linear* term `-2 K₁₂ L₁₂ᵀ`, which MPOpt handles natively.
- **Procrustes (read-out and every refinement step).** `procrustes()` adds `(k/p) X̂ᵀŶ`, where k is the number of pseudo-pairs, so the known pairs together weigh as much as all pseudo-pairs.

`experiments/few_pair.py` sweeps p over 0, 1, 2, 5, 10, 20, 50, 100, 200, 500 and 1000. The pairs may be in the training halves (`pairs_dataset` defaults to the training corpus). For our project they must come from the *held-out* split.

#### 2.5 Input interface: arbitrary matrices are fine

The library is **not tied to their datasets**. `WassersteinProcrustes.fit` takes two plain `torch.Tensor`s of shape `[n, d_X]` and `[m, d_Y]` with **different n, m and d**.
Two constraints apply:
- The paper assumes **d_X ≤ d_Y**, with W in St(d_X, d_Y). `polar()` with `full_matrices=False` will run either way. With d_X > d_Y, however, W has orthonormal *columns*, not rows, and is not the paper's setting. **Put the audio as X (768–1280 dims) and Qwen3 text as Y (4096 dims).**
- It assumes nothing else about the data (no labels, no file layout).

The notebook already has an **"own embeddings"** mode (cell 4/8) that reads `.pt` files of shape `[n, d]` through `load_rows`.
The smallest code path is:

```python
import numpy as np, torch
from torch.nn.functional import normalize
from unpaired_rosetta import WassersteinProcrustes
from unpaired_rosetta.evaluation import retrieval_metrics, disjoint_split
from unpaired_rosetta.randomness import Randomness

A = torch.from_numpy(np.load("audio_layerK.npy")).float()   # [N, d_a], row i = clip i
T = torch.from_numpy(np.load("text.npy")).float()           # [N, d_t], row i = text of clip i (only for eval)
A, T = normalize(A, dim=-1), normalize(T, dim=-1)           # what load_rows does
rng = Randomness(0)
# hold out a paired validation set first, then split the rest into disjoint halves
perm = rng.permutation(len(A)); val, train = perm[:1000], perm[1000:]
ix, iy = disjoint_split(len(train), rng); ix, iy = train[ix], train[iy]
aligner = WassersteinProcrustes(num_clusters=30, verbose=True).fit(A[ix], T[iy], randomness=rng)
print(retrieval_metrics(aligner, A[val], T[val], Randomness(0)))   # {"foscttm": ..., "mean_rank": ...}
```

Optional: set `UNPAIRED_ROSETTA_ROOT=~/embeddings/rosetta_storage`. It is only needed if we reuse the `experiments/` runner, which expects `<root>/embeddings/<dataset>/<modality>/<model>.pt`.

**Important for us.** In the paper, the "paired corpus" is image ↔ caption at the *item* level. In our setting, one text side is only a handful of call-type descriptions per species, so many clips share a single text.
FOSCTTM against N clips with ~10 distinct text rows will have massive ties, which the midranks count as half. Ties are handled, but **the evaluation protocol needs rethinking**: per-clip text variation, or label-transfer accuracy via `evaluation.py : label_transfer_accuracy`, or zero-shot accuracy via `zero_shot_accuracy` with class prompts. See risks.

#### 2.6 Text encoders (exact) and metrics

Code: `modalities/image_captions/encoders.py` (`LANGUAGE_ENCODERS`, `SentenceEncoder`, `MeanPooling`), `modalities/image_captions/generative.py` (`GenerativePooling`, `GENERATIVE_ENCODERS`, `GENERATION_PROMPT`), `modalities/image_captions/embed.py` (`texts_of_rows` adds repeats), and the registry `modalities/image_captions/__init__.py`.

| Name in repo | HF model ID | Pooling | Prompt / prefix | Layer | Precision | Used in |
|---|---|---|---|---|---|---|
| `qwen3-8b-gen_6944…` ("Qwen3 gen") | `Qwen/Qwen3-8B` | **Generative token pooling** (Wang et al. 2026). It is the mean of the last-layer hidden states at the positions that *produce* each generated token, captured by a hook on vLLM's `GPUModelRunner.sample` | User message `"Imagine what it would look like to see: {caption}"`, chat template with `add_generation_prompt=True, enable_thinking=True` | last (the hidden state that feeds the LM head, i.e. after the final norm; inferred from vLLM, not verified) | vLLM `dtype="auto"` (bf16); stored as bf16 | Main text model (Sec. 4.1, few-pair Sec. 4.4) |
| | | `max_tokens=128`, **greedy** (`temperature=0`), seed 42, prefix caching off, `enforce_eager`, batches of 64 prompts, `max_model_len=32768` | **3 repeats** of the same prompt for 8B (`GENERATIVE_ENCODERS[...][1] = 3`), each normalised, then averaged | | `gpu_memory_utilization=0.92` | |
| `qwen3-1.7b-gen_1aa1…` | `Qwen/Qwen3-1.7B` | same as above | same prompt, **1 repeat** | last | bf16 | Caption-length ladder (App.) |
| `qwen3-embedding-8b` ("Qwen3 emb") | `Qwen/Qwen3-Embedding-8B` | sentence-transformers: **last-token pooling + L2 normalise** (from the HF `1_Pooling/config.json` and `modules.json`) | **No instruction.** The code passes no `prompt_name`, and the model's `default_prompt_name` is null, so the "document" (empty) style is used. The query instruction `"Instruct: Given a web search query…\nQuery:"` is *not* used | final | bf16 | Main grid |
| `qwen3-embedding-0.6b` | `Qwen/Qwen3-Embedding-0.6B` | same | none | final | bf16 | Ladder |
| `qwen3-8b-mean` | `Qwen/Qwen3-8B` | **Mean over all tokens** of `hidden_states[-1]` (HF transformers, `output_hidden_states=True`, `logits_to_keep=1`), with an attention mask and left padding with corrected `position_ids` | Text wrapped in the chat template (`[{"role":"user","content":text}]`, `add_generation_prompt=False`, `enable_thinking=True`), so the template tokens are included in the mean | last | bf16 autocast | Token-pooling appendix |
| `qwen3-1.7b-mean` | `Qwen/Qwen3-1.7B` | same | same | last | bf16 | Ladder |
| `mpnet` | `sentence-transformers/all-mpnet-base-v2` | ST mean pooling + normalise | none | final | | Main grid |

Sizes from the HF API: Qwen3-8B safetensors are 16.4 GB and Qwen3-Embedding-8B is 15.1 GB. Both are Apache-2.0.
In bf16, the 8B models fit on the 24 GB card. For vLLM, note `gpu_memory_utilization=0.92`, with nothing else running on the GPU.
The README's timings were measured on an **RTX 4500 Ada**, the same card as ours:
- generative pooling: 0.36–1.4 s per item
- Qwen3-Embedding-8B: about 0.02–0.05 s per item

**Metrics** (`unpaired_rosetta/geometry.py`, `unpaired_rosetta/evaluation.py`):
- **CKA** (`geometry.py : cka`) is *linear* CKA with the **unbiased HSIC estimator** (Song et al. 2012). It runs in float64, computed blockwise without storing n×n matrices, and needs n ≥ 4.
  - `experiments/shared_geometry.py : paired_sample` feeds it rows that were **L2-normalised (on load) and then mean-centred** per side.
  - The paper (App. B) uses 10,000 paired validation samples, or all of them if fewer.
  - There is also `clipped_cka` (the Wang et al. 2026 variant) and `cka_of_kernels`.
- **Mutual k-NN** (`geometry.py : mutual_knn`): inner-product kernel, self excluded, default **k = 10**. The granularity appendix also uses k = max(1, ⌊n/100⌋).
- **TSI / QSI**: 10⁵ sampled triplets or quadruplets.
- **FOSCTTM** (`evaluation.py : retrieval_metrics`): mean of (rank − 1)/(n − 1) of the true partner among all keys, with mid-ranks for ties. 0 is perfect and 0.5 is chance.
- **Other evaluations**: `zero_shot_accuracy` (top-1/top-5 against class prompts) and `label_transfer_accuracy` (nearest neighbour in Y has the same label). The latter is the most natural fit for call-type labels.

#### 2.7 Dependencies, Python, installability

- **Library only** (`pyproject.toml [project]`): Python ≥ 3.11, `torch>=2.2`, `numpy>=1.26`, `scipy>=1.11`, `scikit-learn>=1.4`, `pylibmgm>=1.1.2,<2`, `tqdm`. It also imports `threadpoolctl`, which comes with scikit-learn.
- **Their pinned env** (pixi, `pyproject.toml [tool.pixi.*]` + `pixi.lock`):
  - Python **3.14.7**, torch **2.14.0+cu130**, numpy 2.5.3, scipy 1.18.0, scikit-learn 1.9.1 with OpenBLAS
  - pylibmgm **1.1.2**, transformers **5.12.0**, sentence-transformers 5.7.0
  - The system requirement is **CUDA 13.0**. Our driver 580.178 reports CUDA 13.0, so cu130 wheels will run.
  - The vLLM env is separate: Python 3.12, vLLM 0.29.0, torch 2.13 cu130, plus a conda CUDA toolkit 13.0 for FlashInfer JIT.
- **pylibmgm** (MPOpt bindings, **GPL-3.0**). PyPI ships manylinux_2_28 x86_64 wheels for **cp310–cp314**, including 1.1.2. This machine is Ubuntu 24.04 with glibc 2.39, so **it will install from a wheel, with no compile step.** Two caveats:
  - There is **no cp39 wheel for 1.1.x**, so it cannot go into a Python 3.9 fairseq env.
  - The code seeds libc `rand()` through `ctypes.CDLL(None).srand`. That is fine on Linux/glibc.
- **pixi is not installed** on this machine (conda 25.x is). Options:
  - Install pixi (a single static binary in `~/.pixi/bin`) and use their lockfile. This is the most faithful option.
  - Pip-install the library into our own conda env. The library pins are loose, so this works.
- **Nothing in the library needs a GPU.** k-means, MPOpt, Hungarian and SVD all run on CPU. The machine has 32 cores and 125 GB RAM.
- The paper reports bit-reproducibility with `MKL_CBWR=AVX2,STRICT` and `ATEN_CPU_CAPABILITY=avx2`. `unpaired_rosetta/__init__.py` sets both via `os.environ.setdefault` *before* torch is imported, but only if `unpaired_rosetta` is imported before torch.

#### 2.8 Differences between code and paper (and ambiguities)

1. **Generative pooling, "hidden states of the generated tokens".** The code averages the hidden states at the positions whose logits *produced* each generated token. That is the last prompt token plus generated tokens 1 to (L−1), shifted by one from a literal reading of the paper. The docstring is explicit about this.
2. **Thinking mode is on** (`enable_thinking=True`) for generation. With a 128-token budget, Qwen3-8B typically spends most or all of it inside `<think>…`, so the pooled tokens are mostly "reasoning" text. The paper does not mention thinking mode. Copy it as-is for comparability, but be aware of it.
3. **"The prompt is repeated three times and averaged"** (App. B). Decoding is greedy with temperature 0, so the three repeats differ only through batch numerics. In effect the three repeats are one sample. The repeats are real in code but add almost no information; for 1.7B it is 1 repeat.
4. **Mean pooling "with no prompt"** (App. D/E). The code wraps the caption in the Qwen chat template (`<|im_start|>user … <|im_end|>`) and averages over *all* tokens, template tokens included. There is no instruction prefix, but it is not the bare caption either.
5. **Procrustes pair weight.** The paper's Alg. 1, line 9 writes `b/p`; the code uses `k/p` with k = the number of matched rows. These are equal when batches are full and differ when n < b, which is our case. The code's version is the sensible one.
6. **k-means "labels reassigned to the nearest centre"** (App. A). The code only uses `cluster_centers_`, so this has no effect.
7. **Readme vs paper.** The README says "tested with Python 3.14 and PyTorch 2.14"; the paper says PyTorch 2.14, sklearn 1.9 and SciPy 1.18. These are consistent.
8. **d_X ≤ d_Y.** The paper requires it, but the code does not assert it (see 2.5).
9. **Mutual k-NN k.** The main text uses k = 10; the granularity appendix uses k = max(1, ⌊n/100⌋). Report which one we use.

---

## Part B — Literature survey (deep research, unchanged)

*Original title: Unpaired and Few-Pair Alignment of Independently Trained Embedding Spaces, with an Emphasis on Audio and Animal Vocalizations*

### Scope and bottom line

The literature separates into three materially different regimes that are easy to conflate. **Strict zero-pair alignment** receives two independently trained embedding clouds and no cross-modal correspondences at all; Wasserstein Procrustes, Gromov–Wasserstein, unsupervised bilingual-lexicon methods, mini-vec2vec, and Schnaus et al.'s GeoWarP/Rosetta approach belong here. **Few-pair alignment** uses a small dictionary or anchor set to fix the otherwise ambiguous correspondence or coordinate system. A third group is often described as “unpaired” even though it relies on a pretrained multimodal teacher, paired samples in another modality, or paired identities solely for evaluation; those methods are useful comparators but do **not** test the hypothesis in your project. citeturn853164search0turn853164search1turn256404view0

For your specific question—whether independently trained animal-audio and text encoders possess enough common geometry for a correspondence-free orthogonal alignment—the strongest precedent is still indirect. Schnaus et al. demonstrate that the problem is solvable for image–text and several non-visual scientific domains, and explicitly make geometry similarity the predictor of success, but they do not experimentally align audio and text. The most recent speech–language evidence is also cautionary: Ferreira et al. find statistically robust **local-neighborhood** agreement between nine speech and ten text encoders but no reliable evidence for a shared **global** geometry; Gröger et al.'s broader recalibration of the Platonic Representation Hypothesis reaches a similar conclusion across modalities. That distinction matters because an orthogonal Wasserstein-Procrustes map assumes substantially more global regularity than mutual-neighborhood agreement alone. citeturn256404view0turn456397view0turn535264search2

I found **no primary paper, through November 28, 2026, that applies strict zero-pair Procrustes/Wasserstein-Procrustes/Gromov–Wasserstein/MUSE/VecMap-style alignment directly between an independently trained animal-vocalization encoder and an independently trained text encoder**. The bioacoustic audio-language literature I found instead trains on audio–text pairs, distills from already aligned multimodal models, or removes pairing only between a different pair of modalities. This is an absence-of-evidence claim based on the literature search, not proof that no unpublished or obscure work exists. citeturn550008academia49turn550008academia48turn550008academia50turn550008academia47

#### A taxonomy of the main methods

| Method / paper | Supervision regime | Modalities and encoders | Data | Cross-modal pairs used | Evaluation | Main result | Code |
|---|---|---|---|---:|---|---|---|
| **Orthogonal Procrustes** (classical; ubiquitous bilingual-map baseline) | Few-pair unless correspondences are inferred separately | Any equal/compatible-dimensional embeddings | Commonly bilingual word vectors; also multimodal embeddings | A seed dictionary, from tiny to full | Retrieval P@k, cosine/CSLS; downstream classification/retrieval in multimodal work | Closed-form SVD gives the least-squares orthogonal map once correspondences are known; very strong refinement step but cannot itself discover the permutation | Widely implemented; used in MUSE, fastText alignment, GeoWarP |
| **MUSE — Conneau et al., 2018** | **0 pairs** in unsupervised version | Word embeddings, usually independently trained fastText spaces | Multiple bilingual lexicons/languages | 0 for training; bilingual lexicons for evaluation | Bilingual lexicon induction, usually P@1 with CSLS | Adversarially learns an initial linear map, builds a synthetic dictionary, then iterates Procrustes. Strong on many language pairs, but later work showed instability on structurally dissimilar spaces | Yes, official Meta/Facebook repository. citeturn915352academia25turn437463search19 |
| **VecMap — Artetxe et al., 2018** | **0 pairs** | Monolingual word embeddings | Standard cross-lingual word-translation benchmarks | 0 | Bilingual lexicon induction accuracy | Replaces adversarial initialization with similarity-distribution/structural initialization followed by robust self-learning and orthogonal mapping; considerably more stable than early adversarial methods | Yes, authors' VecMap implementation. citeturn853164search2 |
| **ICP / non-adversarial UWT — Hoshen & Wolf, 2018** | **0 pairs** | Word embeddings | Bilingual word-vector benchmarks | 0 | Translation retrieval | Alternates nearest-neighbor correspondence and a linear/orthogonal map, essentially an ICP procedure. Attractive conceptually, but initialization/local minima are serious issues—the same failure mode seen later in audio experiments | Implementations/references distributed with UWT tooling; MUSE documents the method. citeturn437463search18 |
| **Wasserstein Procrustes — Grave, Joulin & Berthet, 2019** | **0 pairs** | Independently trained word embeddings | Standard bilingual lexicon benchmarks | 0 | Word translation P@1 | Jointly optimizes a permutation/transport correspondence and orthogonal transformation; combines a graph/convex-style initialization with stochastic optimization and reached state-of-the-art unsupervised word translation at the time | Yes, official fastText alignment implementation. citeturn853164search0turn437463search4 |
| **Gromov–Wasserstein word alignment — Alvarez-Melis & Jaakkola, 2018** | **0 pairs** | Word embeddings, dimensions need not share coordinates | Cross-lingual word embeddings | 0 | Bilingual lexicon induction | Matches **intra-space distance structure** rather than coordinates, avoiding the need for a common basis. Performance was competitive with contemporary unsupervised BLI and provides the cleanest OT formulation when dimensions differ | Yes, authors' `otalign`. citeturn853164search1turn437463search0 |
| **Quadratic assignment / graph matching** | **0 pairs** when applied to relational matrices | Any two spaces represented by pairwise similarities/distances | Word, vision–language and synthetic/scientific datasets | 0 | Correspondence accuracy, GW/QAP cost, downstream retrieval/classification | Solves for a permutation preserving pairwise geometry. It is combinatorial and initialization/solver quality matters strongly; practical methods usually cluster or relax the problem | Multiple solvers; central component of Blind Match and GeoWarP. citeturn256404view3 |
| **Blind Match — Schnaus et al., 2025** | **0 pairs** | Vision and language representations, chiefly class-level/aggregated | Four vision–language datasets | 0 | Matching and zero-shot classification | Showed that QAP matching of pairwise geometry can recover nontrivial vision–language correspondences without parallel data, but at relatively small/class-aggregated scale | Yes; official code is also used in the Rosetta paper's solver comparisons. citeturn256404view0turn256404view3 |
| **mini-vec2vec — Dar, 2025** | **0 pairs** | Primarily text embedding spaces | Multiple text embedding models/datasets | 0 | Retrieval/alignment measures | Clusters both spaces, solves a QAP over cluster centers, reads out a linear map, then refines it. This is the most direct algorithmic ancestor of GeoWarP's geometric initialization | Code reported with the work; GeoWarP reproduces/compares its refinements. citeturn256404view0turn256404view1 |
| **GeoWarP / “Shared Geometry as a Rosetta Stone” — Schnaus et al., 2026** | **0 pairs**, with optional few-pair extension | Independently trained vision and language encoders; also text–text and scientific/biomedical spaces | MS COCO, Stanford Paragraph Captions, DCI, DOCCI; NQ; SNARE-seq/PBMC; NSD and other domains | **0** main setting; optional anchors | FOSCTTM, zero-shot classification, generation/retrieval; CKA as predictor | k-means → QAP matching of cluster geometry → approximate low-rank GW correspondence → Procrustes readout → Wasserstein-Procrustes alternating refinement. On COCO, average FOSCTTM was about 0.154 versus 0.223 for mini-vec2vec; recovered coarse semantic alignment even between disjoint image and caption datasets | **Yes**, official `dominik-schnaus/unpaired-rosetta`. citeturn256404view0turn256404view1turn437463search1 |
| **Neural Gromov–Monge Alignment — Syrota et al., 2026** | **0 pairs** | Independently learned image and single-cell representations | Image-model and single-cell benchmarks | 0 | Alignment/matching and downstream metrics | Replaces naive ambient Euclidean geometry with a learned/pullback data metric and gives identifiability conditions under which a GW-type solution is unique; relevant if animal/text spaces are not approximately Euclidean-isomorphic | Official code released with paper. |
| **ASIF — Norelli et al., 2023** | **Few-pair** | Independent vision and text encoders | Standard zero-shot vision benchmarks | Typically hundreds to much larger anchor sets; performance scales with anchors | Zero-shot classification | Does not fit a global map: each sample is represented by its similarities to paired anchors, turning the anchor set into a common coordinate system. Highly data-efficient but fundamentally requires paired reference points | Code released with paper. citeturn341281search0 |
| **Latent Space Translation / semantic alignment — Maiorca et al., 2023** | **Paired / few-pair** | CNN/ResNet/ViT/text and other pretrained modules | Classification and reconstruction settings | Corresponding semantic examples required to estimate transform | Classification, reconstruction, stitching | Shows surprisingly simple affine/linear transformations can stitch independently trained latent spaces, including vision↔language; useful supervised upper bound for your experiment | Code accompanies project/paper. citeturn341281search1 |
| **STRUCTURE — Gröger et al., 2025** | **Few-pair** | Frozen unimodal vision/text foundation models | 24 classification and retrieval benchmarks | Tested down to **1,000 pairs**; main regime tens of thousands | Zero-shot classification and cross-modal retrieval | Adds neighborhood-preservation regularization and selects layers with high representational similarity; reported average relative gains of 51.6% classification and 91.8% retrieval over alignment baselines | Yes, official EPFL repository. citeturn341281search2turn189575search3turn189575search5 |
| **SOTAlign — Roschmann et al., 2026** | **Few-pair + lots of unpaired data** | Frozen vision/text models, e.g. modern DINO/NV-Embed-type combinations | CC3M plus unpaired image/text corpora; COCO/Flickr-style evaluation | Main setup **10,000 paired examples** plus up to 1M unpaired examples; pair-count ablations | Image↔text R@1, zero-shot classification | Fits a linear teacher on the few pairs, then uses entropic OT to filter/transfer relational affinities to students on unpaired data. Significantly outperforms supervised/semi-supervised baselines in its low-data regime, but is not pair-free | Yes, official repository; its config explicitly defaults to 10,000 supervised pairs. citeturn341281search3turn341281search6turn189575search1 |

The conceptual progression is useful for your project. Classical Procrustes assumes the correspondence is known. MUSE/VecMap infer an initial dictionary from distributional regularities and then exploit Procrustes. Wasserstein Procrustes turns “find the dictionary + find the rotation” into a joint matching/map problem. Gromov–Wasserstein discards the coordinate systems entirely and aligns relational geometry. QAP methods make the permutation-preserving-geometry view explicit. GeoWarP combines these ideas: a coarse QAP/GW-style structural solution is used to initialize a much more precise Wasserstein-Procrustes map. citeturn853164search0turn853164search1turn256404view0

### What the audio literature actually shows

Audio offers both unusually encouraging evidence and unusually strong warnings. The closest historical precedent to your experiment is **Chung et al., “Unsupervised Cross-Modal Alignment of Speech and Text Embedding Spaces” (NeurIPS 2018)**. They independently trained Speech2Vec representations and Word2Vec text representations and transferred the MUSE-style recipe to speech: adversarial initialization, linear mapping, and refinement. English/French LibriSpeech and English/German Spoken Wikipedia were used, with no cross-modal dictionary for the unsupervised alignment itself. Their evaluations included spoken-word classification, synonym retrieval, and bilingual spoken-word translation measured with accuracy and P@1/P@5. The best zero-cross-modal-pair configuration came surprisingly close to a supervised dictionary condition—for example, one reported translation P@1 comparison is roughly 40.5% unsupervised versus 47.9% supervised—but performance collapsed when the speech side itself had to rely on unsupervised segmentation/clustering rather than word boundaries. Cross-corpus alignment was also worse than same-corpus alignment. This is arguably the most informative negative result for animal vocalizations: **geometry can be alignable when the acoustic units already correspond to semantic units, yet unit discovery can destroy that isomorphism.** citeturn153124search0turn564304view0turn564304view1

There is also a direct modern **negative audio–text mapping result**. Dzwonczyk and Cella's 2025 *Unsupervised Text-to-Sound Mapping via Embedding Space Alignment* aligns independently obtained MuQ sound embeddings against Word2Vec, fastText, and RoBERTa text representations, with no paired audio–text examples. They compare identity/no transformation, k-means cluster alignment, and a mini-batch cycle/ICP linear map across thousands of configurations. Their quantitative criteria include pairwise-relational discrepancy, Wasserstein distance between distance distributions, CLAP-space distance, and clustering scores. Averaged over their tested configurations, the learned ICP transformation was **worse** than simply leaving the spaces untransformed: reported Euclidean-style aggregate values were 5.40/3.80/0.411 for identity, 5.53/3.84/0.426 for cluster matching, and 5.86/4.08/0.417 for ICP on their pairwise/Wasserstein/CLAP criteria. Cluster matching sometimes helped at larger cluster counts, but there was no robust win for the global linear ICP alignment. That is strong evidence against assuming that arbitrary audio and lexical embedding spaces will already differ only by a rotation. citeturn263315view0

Two newer lines probe **shared audio–language geometry without actually solving your zero-pair mapping problem**. Ngo and Kim train a contrastive **linear probe** between pretrained audio representations and language-model representations for sound-producing concepts. Their visualizations include Procrustes alignment between BERT and PaSST, and their probe generalizes above chance to held-out object concepts across several audio/LM combinations. But the probe is trained on paired concepts, so it demonstrates latent auditory structure in language models rather than unsupervised recoverability of the correspondence. citeturn456397view1turn535264search5

More decisively, **Ferreira et al. (2026), “Echoes in Plato's Cave,”** compare every layer of **nine independently trained speech encoders and ten text encoders** on a controlled corpus where sentence content is fixed while speakers and emotional/prosodic realization vary. After permutation-based null calibration, **local neighborhood agreement remains significant**, strongest between late speech layers and early text layers. But their global similarity measures do **not** provide reliable evidence that speech and text share a single common geometry, and alignment does not increase with model capability. Speaker and prosody variation barely affect the common component, suggesting the surviving agreement is lexical/content-related rather than acoustic style. For an orthogonal-map project this is a central negative result: the right invariant may be neighborhoods, not the full metric space. citeturn456397view0

The same caution appears in the broader 2026 re-evaluation of the Platonic Representation Hypothesis. Gröger, Wen and Brbić show that some previously reported global similarity trends are inflated by model scale; after permutation-null calibration, global spectral agreement largely disappears, whereas local-neighborhood similarity survives. They therefore propose an “Aristotelian” version of the hypothesis: different models may preserve similar **local relations** without sharing one global coordinate geometry. citeturn535264search2

Koepke et al.'s *Back into Plato's Cave* reaches a complementary negative conclusion for vision–language: the original PRH evidence weakens when evaluation expands beyond roughly 1,024 one-to-one pairs to large and many-to-many data, and the residual alignment is predominantly coarse categorical structure rather than stable fine-grained geometry. While it does not establish an audio failure, it explains why a zero-pair method may recover species/taxon-level structure but fail at individual-call semantics. citeturn535264search3turn535264search4

A separate PRH follow-up, **Wang, Isola and Cheung's “Words That Make Language Models Perceive” (2025)**, directly includes audio. It compares BEATs-Iter3 audio representations with Qwen3 language-model representations on AudioCaps using mutual-k-nearest-neighbor geometry. Prompting the LLM with perceptual cues and, especially, using representations induced while generating perceptual descriptions increases audio–language neighborhood agreement. The important methodological caveat is that the rows correspond to known AudioCaps audio-caption pairs: no alignment map or hidden permutation is recovered. It is therefore evidence that useful relational geometry exists, not a solution to correspondence-free alignment. citeturn597554academia2turn597554search0

Likewise, **Indra Representation Hypothesis** work evaluates TIMIT speech with wav2vec, WavLM and HuBERT against RoBERTa-style text representations and reports gains in CLAPScore/top-k matching when examples are represented by their vectors of pairwise angular distances. The audio gains are explicitly described as smaller than vision–language gains, with larger audio models helping. More importantly for classification of supervision, the construction begins with a paired dataset and gives each representation a coordinate for its distance to every *same-index* example. It is training-free, but **not correspondence-free**: paired indexing supplies the landmark correspondence. citeturn393095academia5turn731950view0turn731950view1

#### Audio methods and their supervision status

| Audio-relevant work | Encoders / data | Pairs actually required | Metrics | Finding | Code |
|---|---|---:|---|---|---|
| **Chung et al. 2018** | Speech2Vec ↔ Word2Vec; LibriSpeech EN/FR, Spoken Wikipedia EN/DE | **0 cross-modal pairs** for unsupervised alignment; strongest speech preprocessing nevertheless uses word segmentation/identity information | Spoken-word classification, synonym retrieval, translation P@1/P@5 | MUSE-style linear alignment works surprisingly well when acoustic units are good; fully unsupervised speech segmentation causes a large drop; domain/corpus mismatch hurts | I did not locate a clearly maintained official repository in this search. citeturn153124search0turn564304view1 |
| **Dzwonczyk & Cella 2025** | MuQ-large sound ↔ Word2Vec/fastText/RoBERTa; six sound corpora | **0** | Pairwise geometry, Wasserstein discrepancy, CLAP distance, clustering metrics | **Negative:** learned cycle-ICP was worse on average than identity; cluster geometry occasionally helped | No official public repository located in the search; uncertain. citeturn263315view0 |
| **Ngo & Kim 2024** | PaSST/other pretrained audio encoders ↔ BERT/other LMs; FSD50K-derived sound concepts | Paired concept examples used to train the linear contrastive probe | Retrieval/generalization to unseen concepts; Procrustes visualizations | Above-chance held-out concept transfer, so text LMs encode some auditory relational structure; **not zero-pair** | No code claim made here unless separately verified. citeturn456397view1turn535264search5 |
| **Words That Make LMs Perceive, 2025** | BEATs-Iter3 ↔ Qwen3 family; AudioCaps | **0 pairs to fit a map**, but known paired audio-caption identities are required to calculate cross-modal geometry | mutual-kNN neighborhood overlap | Sensory/generative prompting raises audio–language alignment; tests geometry, not correspondence recovery | Yes, official code. citeturn597554academia2turn597554search0 |
| **Indra, 2026** | wav2vec/WavLM/HuBERT ↔ RoBERTa; TIMIT | **Paired sample indexing required**, although no map is trained | CLAPScore; top-5/10/30/50 matching | Improves matching, but audio effects are **modest compared with vision–language** | Yes, official code. citeturn393095academia5turn393095search0turn731950view1 |
| **Echoes in Plato's Cave, 2026** | 9 speech encoders ↔ 10 text encoders; controlled same-sentence speech corpus | Paired sentence identity is needed for representational-similarity evaluation, not map training | Local-neighborhood and global-similarity measures with permutation calibration | **Negative for global-map assumption:** robust local agreement, no reliable common global space | Code availability was not evident from the ACL landing page I verified. citeturn456397view0 |
| **VIP-ANT — Zhao et al. 2022** | Audio, CLIP-like image/text representations | **0 direct audio–text pairs**, but paired image–text and image–audio supervision acts as a bridge | ESC-50/UrbanSound8K zero-shot accuracy; Clotho retrieval R@1 etc. | Strong zero-shot audio classification/retrieval; adding only hundreds of A–T pairs can help substantially. Not evidence for geometry-only audio↔text alignment | Code released by authors/project. citeturn736176search0turn736176academia4 |
| **Wang et al. 2023, Unsupervised Improvement of Audio–Text Representations** | Existing CLAP teacher/student; ESC-50, UrbanSound8K, TUT acoustic scenes | Unpaired data in improvement stage, **but initial teacher was trained with paired audio–text** | Zero-shot sound/acoustic-scene classification | Uses teacher similarity to curate pseudo-pairs and soft contrastive targets; useful semi-supervised recipe, not independently trained-space alignment | Yes, official repository. citeturn455166search1 |

The most transferable lesson is that **“zero paired samples during the alignment stage” is not the same as “no multimodal correspondence has entered the system.”** VIP-ANT uses an image pivot; CLAP self-training starts with an aligned CLAP teacher; Indra and representational-similarity studies know which audio corresponds to which text at evaluation time. Those methods would contaminate a strict test of spontaneous shared geometry if used to initialize your map. citeturn736176academia4turn455166search1turn731950view0

### What unsupervised word translation contributes—and where it breaks

The bilingual-word literature is more than historical background; it provides the closest mature theory of your failure modes. MUSE assumes that two independently trained languages have distributions similar enough for a discriminator to learn an approximately orthogonal transformation. Its later synthetic-dictionary/Procrustes stage is robust **only if initialization reaches the right basin**. VecMap was designed precisely because adversarial initialization could fail, replacing it with structural cues and robust self-learning. Wasserstein Procrustes makes matching and rotation a single OT-flavored optimization, while GW uses pairwise relational structure and is invariant to separate rotations of the two spaces. citeturn915352academia25turn853164search0turn853164search1turn853164search2

The negative literature is especially relevant to animal audio. Vulić et al. tested unsupervised bilingual lexicon induction across **210 language pairs** and found zero BLI performance in **87/210** cases for unsupervised methods; weakly supervised mappings with only roughly **500–1,000 seed pairs** were consistently more robust. Søgaard et al. similarly found that unsupervised alignment deteriorates with domain mismatch, morphological/structural differences and independently different embedding algorithms. Follow-up work on the “isomorphism assumption” showed that resource size and training conditions can alter geometry enough that even semantically equivalent spaces cease to be approximately orthogonally alignable. citeturn444413search0turn444413search3turn444413search2

This suggests a useful interpretation of your animal-vocalization problem. A “language pair” such as English–Spanish has a relatively strong object-level semantic bijection and comparable granularity; animal vocalization and written human descriptions may not. An audio encoder can devote substantial geometry to caller identity, recording channel, habitat, pitch contour, temporal syntax or species-specific distinctions for which the text encoder has no analogous axis. Conversely, a general text encoder may organize phrases by lexical and world-knowledge associations absent from the acoustics. The observed local-but-not-global speech/text agreement and the poor ICP sound/text result are exactly what one would expect under such partial isomorphism. citeturn456397view0turn263315view0

This is also why GW/QAP-style initialization is arguably more defensible than adversarial MUSE for your setting. An orthogonal map assumes the two clouds are related globally by a near-isometry after dimension adjustment; GW asks the weaker question of whether relational distances can be matched under some correspondence. GeoWarP further weakens the requirement at initialization by matching **clusters**, effectively solving a low-rank GW-like problem, before committing to an orthogonal readout. Its ablations show that k-means-plus-QAP provides substantially better GW initial solutions on structured data than random, trivial or k-means-only initialization, while the Wasserstein-Procrustes refinement improves the final sample-level map. citeturn256404view3turn256404view1

### Bioacoustics and animal sounds

The bioacoustic literature is now rich in **audio-language models**, but almost all of it answers a different question from yours. **BioLingual** trains a contrastive language–audio model using *AnimalSpeak*, a large collection of paired bioacoustic recordings and textual metadata/captions spanning more than a thousand species. It demonstrates natural-language retrieval, zero-shot classification and strong transfer on BEANS tasks, and its models/code are public. Because the text and audio representations are trained to align from the outset, BioLingual is an excellent aligned upper bound or evaluation teacher, but cannot establish spontaneous geometry in independently trained encoders. citeturn550008academia49turn550008search5

**NatureLM-audio** goes further toward an audio-language foundation model for bioacoustics, training on curated audio-language data across animal sounds, speech and music and evaluating zero-shot generalization to new bioacoustic tasks/species. The project and code are open. Again, however, the language connection is learned using cross-modal supervision; it is not a post-hoc unpaired-space alignment experiment. citeturn550008academia48turn550008search4turn550008search20

**AnimalCLAP (2026)** is the strongest recent paired comparator specific to animal vocalization. Its corpus contains about **4,225 hours**, **6,823 species**, and **22 ecological traits** and uses taxonomy-aware language–audio pretraining for zero-shot species/trait inference. Dataset, code and models are public. Its existence is valuable for your project because it gives you a domain-matched supervised ceiling and a text vocabulary grounded in taxonomy/ecological descriptions, but its success says nothing about whether an independently trained animal audio encoder can be orthogonally aligned to an independently trained language model. citeturn550008academia50turn550008search21turn550008search29

The most interesting neighboring result is **Moummad et al. 2026, “Audio-to-Image Bird Species Retrieval without Audio-Image Pairs via Text Distillation.”** It genuinely uses **zero audio–image pairs**, but it starts from *already paired* BioLingual audio–text and BioCLIP-2 image–text models. Text is the bridge: BioCLIP-2's text geometry is distilled into the BioLingual audio encoder, producing emergent audio-image retrieval and strong results on SSW60 without ever seeing a paired bird image and sound. This is highly relevant operationally but is not evidence for spontaneous audio–text isomorphism—the shared text anchor is explicitly pretrained into both systems. citeturn550008academia47

I found no bioacoustic analogue of Chung et al.'s speech experiment, no animal-vocalization implementation of Wasserstein Procrustes or VecMap, and no study that takes something like a self-supervised bird/whale/primate encoder plus a generic independently trained text encoder, hides all species/call correspondences, and asks whether GW/QAP can recover them. That gap appears substantive. Existing animal audio–language work overwhelmingly solves alignment by **learning it from paired metadata/text** rather than testing whether it was already latent in the independently trained spaces. citeturn550008academia49turn550008academia48turn550008academia50

### Implications for an animal-vocalization experiment

A clean experiment should preserve the distinction between **evaluation correspondence** and **alignment supervision**. You can retain species/call labels privately to score FOSCTTM, retrieval, cluster matching and downstream zero-shot classification, while the alignment algorithm receives only two unordered matrices. This mirrors the strict GeoWarP setup and avoids the hidden-pair problem in Indra-style relative representations. citeturn256404view0turn731950view0

The evidence suggests benchmarking more than one structural assumption rather than only asking whether GeoWarP succeeds. A natural ladder is: random/identity; direct structural/QAP matching; GW; GeoWarP; MUSE/VecMap-style initialization plus Procrustes; and then supervised orthogonal Procrustes with 1, 5, 10, 50, 100, 500 and perhaps 1,000 anchors. The steepness of that few-pair curve is itself scientifically meaningful: unsupervised BLI shows that a tiny seed dictionary can rescue geometries that are insufficiently isomorphic for pure zero-pair methods, while GeoWarP reports very large sample-efficiency gains from adding only a small number of anchors. citeturn444413search0turn189575search19

The **most important pre-alignment diagnostic is geometry similarity**, preferably with null calibration. GeoWarP reports a strong association between CKA similarity and eventual alignment quality, but Ferreira and Gröger show why raw global similarity scores can be misleading. I would therefore measure global CKA/Procrustes-style similarity, local mutual-kNN overlap, distance-spectrum agreement and a permutation-calibrated null before running alignment. If only local-neighborhood agreement is significant, a single orthogonal map may be the wrong hypothesis even if cluster-level correspondence is recoverable. citeturn256404view0turn456397view0turn535264search2

For animal vocalizations, evaluation should also be hierarchical. Species identity is a relatively coarse semantic variable; call type, behavior, individual identity and context are progressively harder correspondences. Koepke et al.'s finding that cross-modal agreement can reduce to coarse categorical structure, together with Chung et al.'s segmentation failure and Ferreira et al.'s local/global distinction, predicts a plausible result in which species/taxon clusters align while individual vocalizations do not. Such an outcome should count as a positive result for **shared coarse geometry** and a negative result for **sample-level global isometry**, rather than being collapsed into one retrieval score. citeturn535264search3turn564304view1turn456397view0

The strongest negative controls would deliberately break the assumptions: shuffle species frequencies between spaces; compare different geographic/domain distributions; change audio encoders while holding data fixed; compare call-level versus species-centroid embeddings; and repeat after whitening/PCA. The word-translation literature shows that domain imbalance and different embedding-learning algorithms can turn an apparently semantic problem into a geometric mismatch, while GeoWarP's results indicate that structured cluster-level geometry can still supply a useful initialization even when exact sample-level pairing is unrecoverable. citeturn444413search3turn444413search2turn256404view3

### The most relevant papers for this project

1. **Schnaus et al. (2026), “Shared Geometry as a Rosetta Stone: Cross-Modal Alignment Without Paired Data.”** This is the closest methodological template: strict zero-pair inputs, k-means/QAP low-rank-GW initialization, an orthogonal readout, and Wasserstein-Procrustes refinement. It also gives you the most useful hypothesis test—whether measurable geometric similarity predicts recoverability—and a public implementation that can be applied directly to animal-audio/text matrices. citeturn256404view0turn437463search1

2. **Chung et al. (2018), “Unsupervised Cross-Modal Alignment of Speech and Text Embedding Spaces.”** This is the closest **audio precedent**. It demonstrates that independently trained speech and word spaces can sometimes be aligned without a cross-modal dictionary, while simultaneously showing the most relevant failure mode for animals: performance deteriorates sharply when meaningful acoustic segmentation itself is unsupervised. citeturn153124search0turn564304view1

3. **Ferreira et al. (2026), “Echoes in Plato's Cave: Measuring Global and Local Alignment Between Speech and Language Representations.”** This is the strongest recent warning against assuming the conclusion you want to test. Across 9×10 independently trained speech/text encoders, robust common structure is primarily **local**, while evidence for one global shared geometry fails calibration. It directly motivates testing GW/neighborhood-based alternatives alongside a single orthogonal map. citeturn456397view0

4. **Alvarez-Melis & Jaakkola (2018), “Gromov-Wasserstein Alignment of Word Embedding Spaces.”** GW is the key conceptual alternative if animal and text embeddings share relational structure but not a common globally orthogonal coordinate system. It requires no pairs, naturally accommodates differing dimensions/coordinate frames, and has official code, making it the cleanest non-Procrustes baseline. citeturn853164search1turn437463search0

5. **Dzwonczyk & Cella (2025), “Unsupervised Text-to-Sound Mapping via Embedding Space Alignment.”** Despite being less mature than the others, it is unusually important because it is a **direct negative result for zero-pair sound–text alignment**: iterative linear ICP mapping generally made alignment worse than doing nothing, while coarse cluster matching was more promising. That result makes it essential to report failures—not merely best-performing seeds—in an animal-vocalization study. citeturn263315view0
