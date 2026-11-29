# Audio encoders: verified panel, setup, and literature survey

*Merged 2026-11-28. **Parts A–C** are our own verification of the checkpoints we use (official code, model
cards, small config files, HF/PyPI metadata), the environment layout, install commands and smoke tests, and the risks.
**Part D** is the original deep-research report on encoders, unchanged. The section below lists where they disagree.
Storage is outside the repo: weights in `~/models` (pinned and checksum-verified, see `~/models/MANIFEST.md`, written by
`scripts/download_models.py`), datasets in `~/datasets`, embeddings in `~/embeddings`. Code paths are relative to the
repo root. Environments are not created yet. Rosetta/GeoWarP code and the text-encoder protocol are in the
[alignment doc](alignmen-methods-deep-research.md) Part A; datasets in the [datasets doc](dataset-deep-research-report.md).*

## Where the survey (Part D) and our verification (Parts A–C) differ

| Topic | Survey says | Verified / decided | Consequence |
|---|---|---|---|
| animal2vec hidden states | "Use `layer_results` from the pretrained Transformer; start with the last layer." | In `nn/data2vec2.py` (and the `a2v2` port) `layer_results` are the **FFN-branch outputs before the residual add**, i.e. the data2vec teacher targets, and they cover only the 16 main blocks, not the 8 prenet blocks. | Hook the block outputs (`out[0]`) of all 24 blocks to get the residual stream (§1, §4.4). |
| animal2vec width | "review reports 768-d representation" | The released MeerKAT checkpoint is the *large* model: 8 prenet + 16 main blocks, **1024-d**, about 315 M params (repo recipe `a2v_large_pretrain_best.yaml`, paper). 768-d is the base recipe (only a config for xeno-canto, no released weights). | Expect `[B, T, 1024]`; read the dimension from the checkpoint in the smoke test. |
| animal2vec loading | Fairseq `.pt` from Edmond | The fairseq stack needs Python ≤ 3.10 and old torch. We use `a2v2`, the first author's pure-PyTorch port with a reported parity check, after a one-time plain export. | Extra conversion step (§3.2). |
| animal2vec as "clean anchor" | Strictly label- and text-free (pretrained checkpoint). | Agreed. But it was pretrained on the MeerKAT corpus, which is very likely the same recordings as our `~/datasets/meerkat` evaluation set, and it runs at 8 kHz only (zebra finch truncated above 4 kHz; bat calls lose > 99.9 % of their energy). The xeno-canto checkpoint is not public. | Report in-domain status; animal2vec is meaningful mainly for MeerKAT. |
| BEATs checkpoint | Prefer a pretrained, non-fine-tuned iteration; `iter3+` uses an AS20K tokenizer. | We have **`BEATs_iter3.pt`** (sha256 `8d1b2340…`, HF mirror `lpepino/beats_ckpts`, separate from the `iter3_plus_*` files). Per the BEATs paper (§4.2, Table 2) the iter2/iter3 tokenizers are distilled from the *pretrained* previous iteration; only iter3+ uses a label-fine-tuned teacher. | Resolves `PLAN.md`'s "verify it is not iter3+". Official OneDrive links return 403; mirror files can't be checked against official hashes (none published). |
| BEATs extraction | "Extract final sequence embeddings." | The official `extract_features` returns only the last layer; per-layer outputs need forward hooks. A 1 s clip gives 48 patch tokens (6 time × 8 frequency); the padding mask is wrong for the 2-D patch layout. Checkpoint config has 12 heads (the paper says 8). | Equal-length clips, `padding_mask=None`, hooks (§4.2). |
| BirdMAE size | Recommends BirdMAE-L. | We have Base **and** Large. Base card says "there might be some error in the models"; the Base feature extractor skips the DC removal used in pretraining; `BirdMAE-XCL` is a supervised fine-tune (do not use). Input is fixed at 5 s, so a 1 s clip uses 7 of 32 time patches. | Run both sizes; pool only signal-bearing patches; subtract the mean ourselves. |
| AVES / BirdAVES | Panel uses **BirdAVES-biox-large**. | We downloaded **AVES-bio** (base). BirdAVES adds Xeno-canto, which biases it towards birds. The new ESP-AVES2 models are BEATs/EAT/EfficientNet (not HuBERT) and CC-BY-NC-SA; `avex`'s model named `aves_bio` actually loads birdaves-biox-base weights. | BirdAVES-biox-large is still "to get" (`PLAN.md`); keep AVES-bio as the base-size HuBERT. |
| EAT, OpenBEATs, Perch 2.0, BioLingual | In the recommended panel or as controls. | Not checked or downloaded yet. | Verify checkpoints the same way before use. |
| Bandwidth | Generic warning that 16/32 kHz encoders discard ultrasonic content. | Measured on fruit-bat calls: energy peaks at a median of 11.6 kHz; 32 kHz keeps 85–90 %. | BirdMAE is fine for bats; 16 kHz encoders need 2–4× time-expansion. |
| Extraction rule | Primary = last layer + mean pool; layer sweeps secondary. | Same rule. We extract *all* layers once (cheap) and treat everything but the last layer as secondary. | Consistent with `PLAN.md` Phase 3. |

## Part A — Verified encoder panel

**Machine, checked, not assumed:**
- **OS:** Ubuntu 24.04.5 LTS, glibc 2.39.
- **GPU:** NVIDIA RTX 4500 Ada, 24 GB, sm_89. Driver 580.178.04, which reports **CUDA 13.0**. There is no system `nvcc`.
- **CPU/RAM:** 32 cores, 125 GB RAM.
- **Tools:** conda (miniconda in `~/miniconda3`) is installed. pixi, uv and gh are **not** installed. apptainer and rootless docker are available.
- **Disk:**
  - `/` (local) has 30 GB free.
  - `/home` is NFS: 110 TB total, 94 % used, **6.5 TB free**.
  - Model weights, Hugging Face caches and conda envs therefore have to live on the NFS home.
- **Data:** everything in `~/datasets` (12 datasets, mostly still zipped) is measured in the [datasets doc](dataset-deep-research-report.md) Part A.

**Headline findings, in order of importance:**
1. **The text side is the biggest open design problem, not the software.** GeoWarP and the paper's metrics assume one text embedding *per item*. If our text is one description per call type (about 11 per species), the text "space" is about 11 distinct points. Then k-means with C = 30, FOSCTTM and per-sample mutual k-NN all degenerate. See §5, risk 1, and `PLAN.md` Phase 2.
2. **animal2vec: only the MeerKAT (8 kHz) pretrained checkpoint is public.** No xeno-canto (32 kHz) checkpoint was ever released on Edmond, GitHub or Hugging Face. The least painful route avoids fairseq at runtime by using the first author's new pure-PyTorch port `a2v2`, plus a one-time checkpoint export.
3. **BEATs: use `BEATs_iter3.pt` (or `BEATs_iter1.pt`), never `iter3+`.** The "iter3+" checkpoints were pre-trained with a tokenizer distilled from an *AudioSet-label fine-tuned* teacher. The official OneDrive links return HTTP 403; a Hugging Face mirror works.
4. **No encoder handles 250 kHz bat audio natively.** The native rates are 16 kHz (AVES, BEATs), 32 kHz (BirdMAE) and 8 kHz (animal2vec). *Measured since:* bat call energy peaks at about 11.6 kHz, so BirdMAE at 32 kHz keeps 85–90 % of it while the 16 kHz and 8 kHz encoders keep about 9 % and under 0.1 % ([datasets doc](dataset-deep-research-report.md) Part A §2.3; §5, risk 2).
5. **Rosetta installs cleanly on this machine.** pylibmgm 1.1.2 has manylinux_2_28 wheels for cp310–cp314, and the library takes arbitrary `[n, d]` tensors (details in the [alignment doc](alignmen-methods-deep-research.md) Part A). **However, its transformers 5.12 pin conflicts with BirdMAE's remote code** (written for transformers 4.4x–4.5x), so audio and text must run in separate environments.


### 1. Audio encoders

All four were checked against official repositories and model cards. Sizes come from HTTP headers or the HF API, not from downloads.
"Layers" means transformer blocks whose outputs we would pool. GPU and time figures are **estimates** from parameter counts and FLOPs, not measurements; the smoke tests in §4 will measure them.

| | **AVES** | **BEATs** | **BirdMAE** | **animal2vec** |
|---|---|---|---|---|
| **Checkpoint to use** | `aves-base-bio.torchaudio.pt` + `aves-base-bio.torchaudio.model_config.json` (TorchAudio port of AVES-bio) | `BEATs_iter3.pt` (SSL only). Fallback/purest: `BEATs_iter1.pt` | `DBD-research-group/Bird-MAE-Base` (main); `-Large` as a second size | `animal2vec_large_pretrained_MeerKAT_240507.pt` |
| **Source** | `https://storage.googleapis.com/esp-public-files/ported_aves/` (all URLs return 200) | Official OneDrive links in `microsoft/unilm/beats/README.md` return **403**. Mirror: `huggingface.co/lpepino/beats_ckpts` (`resolve/main/BEATs_iter3.pt`) | Hugging Face, custom code (`trust_remote_code=True`) | Edmond, DOI `10.17617/3.ETPUKU`, file id 253220 (`https://edmond.mpg.de/api/access/datafile/253220`) |
| **Size on disk** | 377.6 MB | 361.5 MB (361,499,833 B) | 342 MB (Base), 1.21 GB (Large), 2.52 GB (Huge) | **5.02 GB** raw file, which includes the EMA teacher. About 1.3 GB student weights after conversion |
| **License** | Code MIT. **No separate weights license stated**; assume MIT (unverified) | Code MIT. No separate weights license stated; the mirror is tagged MIT | **None declared** (no tag on the HF cards, no LICENSE file in the GitHub repo) | **MIT** for code and weights (Edmond record and paper). The MeerKAT *data* is CC BY-NC |
| **Trained with text or labels?** | No. HuBERT SSL. The "bio" subset was *selected* using AudioSet/VGGSound labels (data selection only) | iter1/2/3: no. **iter3+ (AS20K/AS2M): yes**, via a label-distilled tokenizer. All `*_finetuned_*` (cpt1/cpt2): yes, with a 527-class head | Base/L/H: no (MAE on XCL; `fc_norm` is untrained identity). **`BirdMAE-XCL`: yes** (9,736 species labels); do not use | Pretrained: no (`task.with_labels: false`). The fine-tuned file (22.9 GB): yes, 12 MeerKAT classes; do not use |
| **Architecture** | HuBERT-base: CNN front end (stride 320) + 12 × 768, about 95 M params | ViT on fbank patches 16×16, 12 × 768, 12 heads (checkpoint config; the paper says 8), post-LN/DeepNorm, about 90 M params | ViT-MAE, patch 16 on a 512×128 mel spectrogram. B: 12 × 768 (85 M); L: 24 × 1024 (303 M); H: 32 × 1280 (630 M) | data2vec 2.0: SincNet + CNN front end (stride 40, 200 Hz frames), 8 "prenet" blocks + 16 main blocks = **24 × 1024**, about 315 M params |
| **Sample rate** | 16 kHz mono raw waveform, float in [-1, 1], no normalisation | 16 kHz mono; internally ×2¹⁵, Kaldi fbank 128 mel, 25/10 ms, `(fbank − 15.41663)/(2·6.55582)` | 32 kHz mono; Kaldi fbank 128 mel (htk_compat, hanning, 25/10 ms), `(fbank + 7.2)/(2·4.43)`, per-clip DC removal | **8 kHz only**; per-clip layer-norm of the waveform (`a2v2.data.normalize_waveform`) |
| **Native clip length** | Any length ≥ 400 samples | Any length ≥ 0.175 s (16 frames) | **Fixed 5 s** (512 frames); the model asserts 512×128 input | Trained on 10 s; variable length via ALiBi + conv positions |
| **A 1 s clip gives** | 49 frames × 768 per layer | 98 fbank frames → 6 × 8 = **48 patch tokens** × 768 per layer | Zero-padded to 5 s: 1 CLS + 256 patches, of which only time patches 0–6 (7 × 8 = 56) carry signal | About 200 frames × 1024 per layer; **do not pad to 10 s** |
| **All-layer extraction (official code)** | `aves/aves.py : AVESTorchaudioWrapper.extract_features` → `torchaudio.models.wav2vec2_model(**cfg, aux_num_out=None).extract_features(x)`, which returns a list of 12 layer outputs | `BEATs.py : BEATs.extract_features` returns **only the last layer**. `backbone.py : TransformerEncoder.forward(..., layer=…)` fills `layer_results` only if `layer` is set. **Use forward hooks on `model.encoder.layers[i]`** (`out[0]`, T×B×C) | `modeling_bird_mae.py : BirdMAEModel.forward(x, output_hidden_states=True)` returns depth + 1 tensors `[B, 257, D]`. Index 0 is the embedding; the rest are pre-final-norm block outputs. `last_hidden_state` is a **pooled** vector, not tokens | Original: `nn/data2vec2.py : Data2VecMultiModel.extract_features`. Its `layer_results` are **FFN-branch teacher targets, not the residual stream**, and cover only the 16 main blocks. **Use forward hooks** (`out[0]`) on `enc.prenet.blocks` + `enc.transformer.blocks` (a2v2, `a2v2/model.py : AudioEncoder`) |
| **Dependencies** | torch + torchaudio (`wav2vec2_model` still exists in torchaudio 2.9–2.11). The official `aves.utils.load_audio` needs torchcodec from torchaudio 2.9 on, so load audio with soundfile instead | torch, torchaudio (`compliance.kaldi.fbank`), numpy. **No fairseq.** Top-level module names `backbone`, `modules` and `quantizer` can shadow other repos on `sys.path` | torch, torchaudio (kaldi fbank), **transformers 4.44–4.57** (the remote code is untested on 5.x), safetensors, Python ≥ 3.10 | Original: fairseq 0.12.x / git, Python ≤ 3.10, omegaconf 2.0.6, hydra 1.0.7, pip < 24.1, numpy < 2, TensorFlow (imported by `nn`). **a2v2 port:** torch ≥ 2.3, numpy, soundfile, h5py, PyYAML, tensorboard, Python ≥ 3.10 |
| **Conflicts** | None | Module-name shadowing only. Load it from its own `sys.path` entry or vendor it | **Conflicts with Rosetta's transformers 5.12 pin**, so it needs the audio env | fairseq conflicts with everything modern; avoided via a2v2. The one-time export needs a throwaway legacy env |
| **GPU memory (inference, est.)** | < 1.5 GB at batch 64 | 1–2 GB at batch 256 | B < 3 GB, L about 6 GB, H about 10 GB at batch 64 with all hidden states | 3–6 GB at batch 64 with 24 hooks (fp32 weights 1.3 GB) |
| **5,000 × 1 s clips (est.)** | GPU < 30 s; **1–3 min end to end** (I/O and resampling dominate) | GPU a few s; **0.5–2 min** (the per-clip Python fbank loop dominates) | GPU 10–20 s (B) to 1–2 min (H); **< 5 min end to end** (each clip is processed as 5 s) | GPU < 1 min (fp16) / 1–2 min (fp32); **5–10 min end to end**, including loading the 5 GB checkpoint |
| **Notes** | Batching zero-padded clips changes outputs (README warning); keep all clips exactly 16,000 samples. Call `.eval()` (layerdrop 0.05). Alternatives: BirdAVES-biox-base (xeno-canto-heavy). ESP-AVES2 SSL models (`esp-aves2-eat-bio`) are CC-BY-NC-SA and pad to 10 s | `torch.load(weights_only=True)` should work (dicts and tensors only; untested). `forward_padding_mask` is wrong for 2-D patch layouts, so use equal-length clips and `padding_mask=None`. Pretrained on AudioSet audio. Mirror files cannot be checked against official hashes (none published) | Pool only the 56 real-signal patch tokens (or test CLS vs mean). The Base feature extractor (Jan 2026 update) **skips DC removal**, unlike pretraining and L/H, so subtract the mean ourselves. Pin the HF `revision`. The model card says "There might be some error in the models, we have to check it." XCL pretraining appears to contain no zebra finch (no `zebfin`/`taeniopygia` code) | **The xeno-canto 32 kHz checkpoint is not public.** Getting it means emailing the authors. The MeerKAT checkpoint was pretrained on the MeerKAT data, which is very likely the same recordings as `~/datasets/meerkat`, so it is **in-domain for meerkat only** |

**Common to all encoders:**
- Standardise on the **residual-stream output of every transformer block, mean-pooled over time** (and over frequency for the patch models), giving one vector per clip per layer.
- Keep the pre-transformer embedding as an optional "layer 0".
- **Storage:** keeping every token is expensive. For example, animal2vec at fp16 is about 50 GB and BirdMAE-H about 108 GB. Store pooled per-layer vectors instead: about 0.1–0.9 GB per model in fp32.

**Sample-rate consequences for our data:**

| Dataset (native rate) | AVES / BEATs (16 kHz) | BirdMAE (32 kHz) | animal2vec (8 kHz) |
|---|---|---|---|
| Zebra finch (44.1 kHz, some stereo) | Drops content > 8 kHz | Drops content > 16 kHz | Drops content > 4 kHz (heavy truncation) |
| MeerKAT (8 kHz) | Empty band 4–8 kHz | Empty band 4–16 kHz (the paper's App. G did the same) | Native |
| Fruit bat (250 kHz) | Drops content > 8 kHz | Drops content > 16 kHz | Drops content > 4 kHz |

**Update 2026-11-28 (measured, [datasets doc](dataset-deep-research-report.md) Part A §2.3):** fruit-bat call energy peaks at a median of 11.6 kHz (91 % above 8 kHz, 12 % above 16 kHz). A 32 kHz encoder therefore keeps about 85–90 % of it, 16 kHz encoders keep about 9 %, and animal2vec (8 kHz) keeps under 0.1 %. The "drops most energy" statements below apply to the 16 and 8 kHz encoders, not to BirdMAE.

Time-expansion (relabelling the rate) is the alternative to resampling. It lengthens 1 s clips, e.g. ×31 for animal2vec, which gives about 6,250 tokens.

---

## Part B — Environments, install commands and smoke tests

### 3. Proposed environment layout and install commands (not run)

#### 3.1 Layout and reasons

| Env | Purpose | Python / torch | Why separate |
|---|---|---|---|
| **`align`** | Rosetta library (GeoWarP, CKA, mutual k-NN, FOSCTTM); text encoders Qwen3-Embedding-8B and Qwen3-8B mean pooling; analysis and notebooks | 3.14 / **torch 2.14.0 + cu130**, transformers **5.12.0**, sentence-transformers 5.7.0, pylibmgm 1.1.2: the versions in their `pyproject.toml`, which produced the paper's numbers | Matches the paper's stack exactly. transformers 5.x is incompatible with BirdMAE's remote code |
| **`audio`** | AVES, BEATs, BirdMAE, animal2vec (via a2v2): every audio encoder in **one** env | 3.11 / **torch 2.8.0 + torchaudio 2.8.0, cu128**, transformers **4.56.2** | All four need only torch, torchaudio and (BirdMAE) transformers 4.5x. torchaudio 2.8 still ships the old `torchaudio.load`, `compliance.kaldi` and `wav2vec2_model` before the 2.9 torchcodec migration, so it is the safest pin. The cu128 wheels run on driver 580 |
| `rosetta-vllm` *(optional)* | Qwen3-8B **generative** token pooling ("Qwen3 gen", the paper's main text model) | 3.12 / torch 2.13.0 cu130, vLLM 0.29.0 + conda `cuda-toolkit` 13.0 (FlashInfer JIT) | vLLM pins its own torch; this is their `vllm` pixi feature. Only needed if we use generative pooling |
| `a2v-export` *(one-off, throwaway)* | Convert the raw fairseq-era animal2vec `.pt` into a plain dict once | 3.10 / torch 2.6.0 cu126 + omegaconf 2.0.6 (+ fairseq git `3d262bb` only if needed) | The raw checkpoint pickles OmegaConf/fairseq objects. Delete the env after export |

Shared settings for all envs:
- **Datasets in `~/datasets`, weights in `~/models/<model>/`** (downloaded 2026-11-28, pinned and verified; see `~/models/MANIFEST.md`), **embeddings in `~/embeddings/`** (format in `docs/PLAN.md` Phase 0). None of these live inside the repo.
- No custom `HF_HOME`: every model is loaded from its local folder in `~/models`, so the default Hugging Face cache (`~/.cache/huggingface`, on the NFS home) is only a fallback.
- Code and docs live in this repo; third-party code in `unpaired-rosetta/` (vendored) and `external/`.

**Containers are not worth it.** No upstream image exists for the legacy animal2vec stack, a2v2 removes the need for one, and everything else is plain pip.
**Rosetta is used from the vendored `unpaired-rosetta/` via `PYTHONPATH`, not `pip install -e`.** This keeps the vendored copy untouched. The alternative is pixi with their lockfile, but `pixi install` writes `.pixi/` into that folder, so only do it in a separate copy.

#### 3.2 Exact commands

```bash
# ---------- common ----------
REPO=$HOME/HackaTUM2026          # run everything from the repo root
mkdir -p ~/embeddings/rosetta_storage

# ---------- env: align (Rosetta + text encoders) ----------
conda create -n align -c conda-forge python=3.14.7 -y
conda activate align
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
pip install numpy==2.5.3 scipy==1.18.0 scikit-learn==1.9.1 pylibmgm==1.1.2 pot==0.9.7.post1 \
            transformers==5.12.0 sentence-transformers==5.7.0 huggingface-hub==1.31.0 accelerate==1.15.0 \
            sentencepiece==0.2.2 einops==0.8.2 tqdm pandas matplotlib seaborn==0.13.2 pyarrow \
            jupyter ipywidgets pytest threadpoolctl
conda env config vars set -n align \
    PYTHONPATH=$REPO/unpaired-rosetta \
    MKL_CBWR=AVX2,STRICT ATEN_CPU_CAPABILITY=avx2 \
    UNPAIRED_ROSETTA_ROOT=$HOME/embeddings/rosetta_storage
# Text weights are already in ~/models/qwen3/{Qwen3-8B,Qwen3-Embedding-8B} (16.4 + 15.1 GB, Apache-2.0).
# Their encoders.py loads by HF id; pass the local folder in ~/models instead.

# ---------- env: audio (all four audio encoders) ----------
conda create -n audio -c conda-forge python=3.11 -y
conda activate audio
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install "transformers==4.56.2" safetensors huggingface-hub soundfile librosa soxr \
            "numpy<2.3" scipy h5py pyyaml tensorboard tqdm

# Third-party encoder code lives in the repo under external/ (commit it via a PR):
# BEATs: vendor the 4 MIT-licensed files of microsoft/unilm/beats (BEATs.py, backbone.py, modules.py, quantizer.py)
#   into external/beats/ and record the unilm commit in external/beats/SOURCE.md (unilm is too large for a submodule).
git clone --depth 1 --filter=blob:none --sparse https://github.com/microsoft/unilm /tmp/unilm && git -C /tmp/unilm sparse-checkout set beats
mkdir -p external/beats && cp /tmp/unilm/beats/*.py external/beats/ && git -C /tmp/unilm rev-parse HEAD > external/beats/SOURCE.md
# a2v2 (pure-PyTorch animal2vec): git submodule pinned to the reviewed commit
git submodule add https://github.com/julian-carpenter/a2v2 external/a2v2
git -C external/a2v2 checkout 3ed55ac8e2d867cf089c1f5bae7ca3fa16cc7495
pip install --no-deps -e external/a2v2   # its deps are already installed above
# AVES needs no package: the loader is ~10 lines of torchaudio (see §4)

# ---------- weights: DONE (2026-11-28) into ~/models by scripts/download_models.py ----------
# Pinned HF commits + sha256/md5 checks; see ~/models/MANIFEST.md. Layout:
#   ~/models/aves/aves-base-bio.torchaudio.{pt,model_config.json}
#   ~/models/beats/BEATs_iter3.pt
#   ~/models/birdmae/Bird-MAE-{Base,Large}/          (HF repo as a local folder, incl. remote code)
#   ~/models/animal2vec/animal2vec_large_pretrained_MeerKAT_240507.pt
#   ~/models/qwen3/{Qwen3-8B,Qwen3-Embedding-8B}/    (HF repos as local folders)
# Load HF models from the local folder, e.g. AutoModel.from_pretrained(os.path.expanduser("~/models/birdmae/Bird-MAE-Base"), ...) (a bare "~" is not expanded).

# ---------- animal2vec: one-time checkpoint conversion ----------
# Step A: try the plain export WITHOUT fairseq (only omegaconf is needed to unpickle the cfg, if no fairseq classes are pickled)
conda create -n a2v-export python=3.10 -y && conda activate a2v-export
pip install "pip<24.1"
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
pip install omegaconf==2.0.6 "numpy<2"
python - <<'PY'
import torch
from omegaconf import OmegaConf
import os; src = os.path.expanduser("~/models/animal2vec/animal2vec_large_pretrained_MeerKAT_240507.pt")
s = torch.load(src, map_location="cpu", weights_only=False)
torch.save({"model": s["model"], "cfg": OmegaConf.to_container(s["cfg"], resolve=True),
            "num_updates": s.get("num_updates", 0)}, src.replace(".pt", ".plain.pt"))
PY
# Step B, only if Step A fails with ModuleNotFoundError: fairseq...:
#   pip install hydra-core==1.0.7 cython && pip install --no-build-isolation \
#     "git+https://github.com/facebookresearch/fairseq.git@3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99"
#   and rerun the export.
# Step C (env: audio): convert to the native a2v2 format
conda activate audio
cd external/a2v2
a2v2-convert-checkpoint ~/models/animal2vec/animal2vec_large_pretrained_MeerKAT_240507.plain.pt \
                        ~/models/animal2vec/animal2vec_large_pretrained_MeerKAT_240507.native.pt \
                        --stage pretrain --config configs/MeerKAT/a2v_large_pretrain_best.yaml
conda env remove -n a2v-export

# ---------- optional env: rosetta-vllm (generative pooling, as in their pixi 'vllm' feature) ----------
conda create -n rosetta-vllm -c conda-forge python=3.12 "cuda-version=13.0" "cuda-toolkit=13.0" -y
conda activate rosetta-vllm
pip install vllm==0.29.0 torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 datasets==4.8.5 \
            --extra-index-url https://download.pytorch.org/whl/cu130
conda env config vars set -n rosetta-vllm CUDA_HOME='$CONDA_PREFIX' VLLM_ENABLE_V1_MULTIPROCESSING=0 \
    PYTHONPATH=$REPO/unpaired-rosetta
```

Notes on the commands:
- The `align` pins copy their `[tool.pixi.pypi-dependencies]` and `[tool.pixi.dependencies]`. Their numpy/scipy came from conda-forge with OpenBLAS; ours come from PyPI wheels (also OpenBLAS). That is fine for us, but bit-for-bit identity with the paper's numbers is not guaranteed.
- `torchaudio==2.11.0` alongside `torch==2.13.0` in `rosetta-vllm` is copied verbatim from their `pyproject.toml`. If pip refuses the combination, drop torchaudio; generative pooling does not need it.
- `a2v2` declares `torch>=2.3`. Torch 2.8 is inside that range but was not the version its authors verified on (they used 2.6 in the legacy env and an NGC 26.07 image natively). The smoke test covers this.

### 4. Smoke-test plan (next step)

Put the scripts in `scripts/smoke/` and run them from the repo root. Each one should:
- load the model on the GPU in `eval()` mode;
- embed **one 1 s clip**: a synthetic 0.5→2.5 kHz chirp by default (below every model's Nyquist), or `--wav <file>` for one real clip extracted from the zebra finch zip;
- assert the number of layers and the tensor shapes, and check for NaN/inf;
- print `torch.cuda.max_memory_allocated()` and the mean time over 50 forward passes at batch 32. Multiplying by 5000/32 gives a measured version of the estimates in §1.

**Pass criteria for every audio model:**
- the shapes below are exactly as listed;
- every layer is finite;
- two runs give identical output;
- a chirp and silence give different embeddings.

```python
# clip.py: shared helper (env: audio)
import numpy as np, soundfile as sf, torch, torchaudio.functional as AF
def clip(sr, path=None, seconds=1.0):
    n = int(sr * seconds)
    if path is None:
        t = np.arange(n) / sr
        return torch.tensor(0.3 * np.sin(2 * np.pi * (500 * t + 1000 * t**2)), dtype=torch.float32)[None]
    x, s = sf.read(path, dtype="float32", always_2d=True)
    x = AF.resample(torch.from_numpy(x.mean(1)), s, sr)[:n]
    return torch.nn.functional.pad(x, (0, n - x.numel()))[None]          # [1, n]
```

**4.1 AVES** (`smoke_aves.py`, env `audio`). Expected: 12 layers, each `[1, 49, 768]`.
```python
import json, torch; from torchaudio.models import wav2vec2_model; from clip import clip
W = __import__("os").path.expanduser("~/models/aves/aves-base-bio.torchaudio")
m = wav2vec2_model(**json.load(open(W + ".model_config.json")), aux_num_out=None)
m.load_state_dict(torch.load(W + ".pt", weights_only=True)); m = m.eval().cuda()
with torch.inference_mode(): layers, _ = m.extract_features(clip(16000).cuda())
assert len(layers) == 12 and layers[0].shape == (1, 49, 768)
```

**4.2 BEATs** (`smoke_beats.py`, env `audio`). Expected: 12 hooked layers, each `[1, 48, 768]` after the transpose.
```python
import os, sys, torch; sys.path.insert(0, "external/beats")
from BEATs import BEATs, BEATsConfig; from clip import clip
ck = torch.load(os.path.expanduser("~/models/beats/BEATs_iter3.pt"), map_location="cpu", weights_only=True)
m = BEATs(BEATsConfig(ck["cfg"])); m.load_state_dict(ck["model"]); m = m.eval().cuda()
H = {}
for i, blk in enumerate(m.encoder.layers):
    blk.register_forward_hook(lambda mod, inp, out, i=i: H.__setitem__(i, out[0].transpose(0, 1)))
with torch.inference_mode(): m.extract_features(clip(16000).cuda(), padding_mask=None)
assert len(H) == 12 and H[0].shape == (1, 48, 768)
```

**4.3 BirdMAE** (`smoke_birdmae.py`, env `audio`). Expected: 13 hidden states, each `[1, 257, 768]`. Pool time patches 0–6.
```python
import numpy as np, torch; from transformers import AutoModel, AutoFeatureExtractor; from clip import clip
repo = __import__("os").path.expanduser("~/models/birdmae/Bird-MAE-Base")   # local copy of HF commit 6cc416d1a7
fe = AutoFeatureExtractor.from_pretrained(repo, trust_remote_code=True)
m = AutoModel.from_pretrained(repo, trust_remote_code=True).eval().cuda()
w = clip(32000).numpy(); w = (w - w.mean(axis=-1, keepdims=True)).astype(np.float32)   # DC removal ourselves
x = fe(w).float().cuda()                                     # [1, 1, 512, 128]
with torch.inference_mode(): hs = m(x, output_hidden_states=True, return_dict=True).hidden_states
assert len(hs) == 13 and hs[0].shape == (1, 257, 768)
pooled = torch.stack([h[:, 1:].reshape(1, 32, 8, -1)[:, :7].mean((1, 2)) for h in hs], 1)   # [1, 13, 768]
```

**4.4 animal2vec via a2v2** (`smoke_animal2vec.py`, env `audio`, after the conversion in §3.2). Expected: 24 hooked blocks (8 prenet + 16 main), each `[1, ~200(+1 if CLS), 1024]`.
```python
import torch; from a2v2.workflows import InferenceRunner; from a2v2.data import normalize_waveform; from clip import clip
r = InferenceRunner(__import__("os").path.expanduser("~/models/animal2vec/animal2vec_large_pretrained_MeerKAT_240507.native.pt"))
enc, H = r.model, {}                                         # AudioEncoder, student weights, eval(), on GPU
for i, blk in enumerate([*enc.prenet.blocks, *enc.transformer.blocks]):
    blk.register_forward_hook(lambda mod, inp, out, i=i: H.__setitem__(i, out[0]))   # residual output, not FFN target
x = normalize_waveform(clip(8000)).to(r.device)
with torch.inference_mode(): enc(x)
assert len(H) == 24 and H[0].shape[-1] == 1024; print({k: tuple(v.shape) for k, v in H.items()})
```
Also confirm that the conversion report printed `missing: 0`. If possible, compare against `r.embeddings`, the mean of the top-K layers, to check the hook placement.

**4.5 Text and Rosetta** (`smoke_text.py`, `smoke_rosetta.py`, env `align`).
- **Qwen3-Embedding-8B.** Use `modalities.image_captions.encoders.language_encoder("qwen3-embedding-8b", torch.bfloat16, "cuda")` on two strings. Expect `[2, 4096]` with unit norm. Then do the same with `"qwen3-8b-mean"` and expect `[2, 4096]`. Run the two in separate processes: each needs about 16 GB in bf16, so both together will not fit on 24 GB.
- **GeoWarP on synthetic data**, to check pylibmgm, k-means and the Hungarian step on the CPU:

```python
import torch; from unpaired_rosetta import WassersteinProcrustes
from unpaired_rosetta.evaluation import retrieval_metrics; from unpaired_rosetta.randomness import Randomness
from unpaired_rosetta.geometry import cka, mutual_knn
g = torch.Generator().manual_seed(0)
centers = torch.randn(10, 64, generator=g) * 3; lab = torch.randint(0, 10, (4000,), generator=g)
X = centers[lab] + torch.randn(4000, 64, generator=g)                     # "audio" 64-d
Q = torch.linalg.qr(torch.randn(256, 64, generator=g))[0]                # 64 -> 256 isometry
Y = X @ Q.T + 0.1 * torch.randn(4000, 256, generator=g)                  # "text" 256-d (d_X <= d_Y)
a = WassersteinProcrustes(num_clusters=10, num_restarts=5, num_iterations=20, verbose=True)
a.fit(X[:1500], Y[1500:3000], randomness=Randomness(0))                  # disjoint halves
print(retrieval_metrics(a, X[3000:], Y[3000:], Randomness(0)))           # expect FOSCTTM well below 0.5
print(cka(X[3000:] - X[3000:].mean(0), Y[3000:] - Y[3000:].mean(0)), mutual_knn(X[3000:], Y[3000:]))
```
Run `pytest -m "not official and not embeddings and not gpu and not slow" tests` from the clone root (read-only). Also time one MPOpt solve at C = 30 to confirm the paper's "seconds".

- **Optional: vLLM generative pooling** (env `rosetta-vllm`). Use `GenerativePooling("Qwen/Qwen3-8B", 0.92)` on two prompts and expect `[2, 4096]`. Run it alone on the GPU.

---

## Part C — Open questions and risks

### 5. Open questions and risks (most blocking first)

1. **What is the text side, and what is an "item"?** This blocks the alignment design.
   - GeoWarP, FOSCTTM and per-sample mutual k-NN need many distinct text embeddings, ideally one per audio clip. With one description per call type (about 11 per species, about 30 in total), the text set has about 30 distinct points:
     - k-means with C = 30 degenerates, and sklearn warns when it finds fewer distinct clusters;
     - the QAP becomes trivial or ill-posed;
     - FOSCTTM is dominated by ties.
   - **Options:**
     - (a) Class-level alignment: average the audio per call type and match class means to class texts. This is a QAP on about 10–30 points, as in the authors' earlier "itsamatch" work.
     - (b) Many text samples per class (several paraphrases or descriptions per call type, generated or written), so both sides have hundreds to thousands of points with a shared label structure.
     - (c) Evaluate with `label_transfer_accuracy` / `zero_shot_accuracy` instead of FOSCTTM.
   - CKA and mutual k-NN also need *paired* rows (clip i ↔ text i). With class-level text, every clip of a class pairs with the same text vector, which inflates CKA.
   - **Decide this before computing any text embeddings.** It also determines C, which should be swept, not fixed at 30.
2. **Sample rate, especially for bats.**
   - At 250 kHz, every encoder discards most bat call energy when resampling (cut-offs at 4, 8 and 16 kHz).
   - Meerkat at 8 kHz leaves the upper bands empty for AVES, BEATs and BirdMAE.
   - We need to choose resampling vs time-expansion (and by which factor) per dataset, and apply the choice consistently across encoders.
   - Comparisons between encoders are confounded by the bandwidth each one sees.
3. **animal2vec has a single, in-domain checkpoint.**
   - Only the MeerKAT 8 kHz pretrained model is public. If the xeno-canto checkpoint matters, email the authors (Schäfer-Zimmermann et al., MPI of Animal Behavior).
   - The MeerKAT checkpoint was pretrained on (very likely) the very recordings in `~/datasets/meerkat`. That is a train/test overlap for the meerkat analysis, so report it.
4. **The animal2vec conversion path is untested.**
   - a2v2 is new (pushed 2026-11-12, 1 star), though it is by the original first author and comes with an A100 parity report.
   - The plain export may need full fairseq (Step B).
   - Fallback: run the original repo in a Python 3.10 / torch 2.6 / fairseq `3d262bb` env, which a2v2's authors report working.
5. **BirdMAE stability and licensing.**
   - Its remote code is pinned to transformers 4.5x.
   - The Base card carries a "might be some error" disclaimer, and the Base feature extractor differs from L/H in DC removal.
   - No license is declared. Pin the HF revision, and ask the authors before redistributing anything derived from it.
   - Each 1 s clip is processed inside a 5 s window, of which about 80 % is padding.
6. **Licenses to note in the paper or README:**
   - pylibmgm is **GPL-3.0**. This matters only if we redistribute code that links it.
   - MeerKAT data is **CC BY-NC**.
   - AVES and BEATs weights have no explicit weights license.
   - BirdMAE has none at all.
   - ESP-AVES2 (if added later) is CC-BY-NC-SA.
7. **Label and text exposure in the "audio-only" encoders.**
   - None of the chosen checkpoints use text or label *objectives*. Two use label-based *data selection*: AVES-bio (AudioSet/VGGSound labels) and BirdMAE (xeno-canto species metadata).
   - BEATs iter2/iter3 tokenizers are distilled from SSL teachers. Only iter3+ involves labels, which is why we avoid it.
   - Worth one sentence in the methods.
8. **Matching the paper's text protocol.**
   - Generative pooling needs a separate vLLM env.
   - It runs Qwen3 with **thinking mode on** and a 128-token budget, so most pooled tokens are likely `<think>` text (expected, not verified).
   - Its "3 repeats" are effectively identical, because decoding is greedy.
   - Decide whether to copy this exactly (comparability) or use Qwen3-Embedding-8B and mean pooling, which are simpler and run in `align`. See the [alignment doc](alignmen-methods-deep-research.md) Part A §2.8.
9. **Disk and caching.**
   - The local `/` has 30 GB free, so the weights are on NFS in `~/models` (about 39 GB in total; slower first loads).
   - The animal2vec raw file is 5 GB; it can be deleted after conversion.
   - Keep only pooled per-layer embeddings.
10. **Reproducibility details.**
    - Bit-identical GeoWarP needs `MKL_CBWR`/`ATEN_CPU_CAPABILITY` set *before* torch is imported (set in the env vars above), plus the fixed thread counts in `determinism.py`.
    - When n < b = 10,000 (our case), restarts differ only by seed. Report S and C explicitly.
11. **Small items to verify during the smoke tests:**
    - `torch.load(weights_only=True)` on BEATs;
    - whether a2v2's encoder output includes a CLS token;
    - BirdMAE fp32 vs bf16 differences;
    - BEATs mirror integrity (no official hashes exist);
    - the receptive-field mismatch for animal2vec (38 ms computed vs 46 ms in the paper; cosmetic).

#### Provenance of Parts A–C
- **Read directly:**
  - the Rosetta clone (all of `unpaired_rosetta/`, `modalities/image_captions/{encoders,generative}.py`, the relevant parts of `experiments/`, `pyproject.toml`, `pixi.lock`, the notebook);
  - the paper PDF (`HackaTUM2026/papers/2610.09411v3.pdf`);
  - PyPI metadata for pylibmgm, vllm and torch;
  - HF API metadata and the small config files for Qwen3;
  - the Edmond dataset API;
  - the a2v2 code.
- **Researched through delegated reading** of official repos, model cards and papers (sources are listed in the session):
  - AVES: `earthspecies/aves`, `earthspecies/avex`, arXiv 2210.14493
  - BEATs: `microsoft/unilm/beats`, arXiv 2212.09058
  - BirdMAE: `DBD-research-group/Bird-MAE*` (HF and GitHub), arXiv 2504.12880
  - animal2vec: `livingingroups/animal2vec`, arXiv 2406.01253, `julian-carpenter/a2v2`
- **Header-only checkpoint reads:** to confirm configs, the BEATs research read the first 256 KB of two checkpoint files and the BirdMAE research read safetensors headers (plus a few small norm tensors) via HTTP range requests. No full weight file was downloaded.

---

## Part D — Literature survey (deep research, unchanged)

*Original title: Audio encoders for unpaired animal-vocalization–text alignment: provenance, embeddings, and benchmarks through 2026*

### Validity criterion and main conclusion

For your study, the key distinction is not “self-supervised” versus “supervised.” A model can have a purely audio self-supervised loss yet still be inappropriate if class labels, taxonomy, metadata, or text were used to choose which audio entered pretraining. AVES is a good example: its HuBERT objective is annotation-free, but AVES-bio explicitly selects AudioSet and VGGSound clips through animal class labels; the AVES paper itself says pretraining uses no annotation “besides choosing which instances to include.” citeturn366572view0 BirdMAE similarly uses a reconstruction objective, but its BirdSet/Xeno-Canto training material is assembled from species-annotated archives and event-selected focal recordings. citeturn978329view2turn133544search8

I therefore use three strict provenance classes:

| Class | Criterion for this report |
|---|---|
| **Fully text- and label-free** | No human text, semantic labels, taxonomy, or label-trained selector is used in the pretraining objective **or** to select/curate the audio examples used for the checkpoint. |
| **Label-assisted** | No natural-language supervision is used in the representation-learning objective, but labels/taxonomy/metadata affect the objective, tokenizer/teacher, class balancing, filtering, corpus construction, or supervised pretraining. |
| **Text-trained** | Text/audio pairs, captions, language-model losses, or gradients from a text-conditioned model directly train the audio representation. |

Under this strict definition, **the released animal2vec pretraining checkpoint is the clearest candidate in the requested set for “fully text- and label-free” use**, provided you use the **pretrained** rather than MeerKAT-finetuned checkpoint. Its pretraining consumes the continuous MeerKAT recordings as 10-s 8-kHz chunks; labels are available for a subset of the released dataset, but they are used in the later supervised refinement stage rather than the SSL pretraining objective. The repository separately distributes pretrained and finetuned weights. citeturn366572view2turn272983view0turn272983view1

Most other attractive encoders fall into the **label-assisted** category once corpus provenance is considered. BEATs and EAT are trained on AudioSet, which is explicitly an ontology-based, human-labeled collection; AVES-bio and BirdAVES use semantic filtering of AudioSet/VGGSound/Xeno-Canto/iNaturalist material; BirdMAE uses BirdSet/Xeno-Canto event-selected recordings; Perch and SurfPerch are trained directly on species/source labels. citeturn366572view0turn119964view0turn133544search8turn122989search3turn978329view1 BioLingual and NatureLM-audio are unequivocally **text-trained** and should be excluded from a “no text seen by the audio encoder” primary analysis. citeturn978329view3turn366572view3turn133544search6

### Model-by-model comparison

The table focuses on the checkpoint that is most relevant for representation extraction rather than downstream fine-tuned classifiers. Parameter counts occasionally differ by a few percent across implementations because papers count frontends/projection heads differently; I use the authors’ or 2026 comparative-review figure where available. citeturn746592academia7turn133544search8

| Model | Architecture / parameters | Pretraining data; native input | Text/label provenance | Checkpoint and license status | Clip-level embedding recommendation | Strict class |
|---|---|---|---|---|---|---|
| **AVES-bio** | HuBERT-style CNN waveform frontend + Transformer; about **95M**, 768-d hidden states. citeturn366572view0turn122989search9 | FSD50K + AudioSet balanced core, then animal subsets of AudioSet/VGGSound; **16 kHz**, waveform, variable duration. citeturn366572view0turn122989search9 | SSL HuBERT target prediction itself uses acoustic pseudo-labels, not text; however AVES-bio explicitly selects clips whose labels descend from AudioSet “Animal” and VGGSound animal classes. citeturn366572view0 | Official ESP weights in AVES/AVEX; TorchAudio/ONNX variants. AVEX code is MIT; the current AVES weight table does not clearly restate a separate weight license, so verify checkpoint-specific terms before redistribution. citeturn232375search0turn625788search34 | Use final Transformer frame states and **masked temporal mean pooling** as the conservative baseline. Avoid zero-padding interactions; ESP warns that AVES embeddings change under padding and recommends `batch_size=1` when precomputing features. citeturn232375search0 | **Label-assisted** |
| **BirdAVES** | HuBERT; base about **95M/768-d**, large about **316–317M/1024-d**. citeturn122989search9turn133544search11 | AVES-bio plus Xeno-Canto; `bioxn` additionally iNaturalist; 2,570–3,076 h. **16 kHz**, waveform, variable duration. citeturn122989search9 | No text objective, but bird-domain inclusion derives from labeled/taxonomic archives; AVES-bio component already contains explicit class-label filtering. citeturn366572view0turn122989search9 | Official ESP AVES/AVEX TorchAudio and ONNX checkpoints. Code MIT; verify exact weight terms for the selected checkpoint. citeturn122989search9turn625788search34 | Final hidden layer + temporal mean is the published/simple probe convention; for maximum transfer, an attention pool over frame embeddings is worth evaluating because the 2026 review found attentive pooling strongly helps Transformer encoders. citeturn133544search11turn114278search0 | **Label-assisted** |
| **BEATs** | Spectrogram patch embedding + 12-layer Transformer; about **90M**, hidden size 768. citeturn119964view1turn625788search10 | AudioSet, about 5.8k h; typically **16 kHz, 10 s**, 128-bin fbank/log-mel-style frontend. citeturn119964view1turn746592search3 | Masked acoustic-token prediction. Iteration 1 uses random-projection tokens; later tokenizers are distilled from previous BEATs teachers, and the released `iter3+` tokenizer is associated with AS20K. Regardless, AudioSet itself is ontology/human-label curated. citeturn133544search0turn133544search1turn119964view1 | Official Microsoft UniLM checkpoints; source is MIT. The repo distributes pretrained and AudioSet-finetuned variants separately. citeturn232375search2turn625788search5 | Prefer **pretrained**, not AudioSet-finetuned, checkpoint. Extract final sequence embeddings and use mask-aware mean pooling; for strongest bioacoustic probing, attentive pooling is empirically much better than simple linear pooling. citeturn114278search0 | **Label-assisted** |
| **EAT** | Efficient Audio Transformer, ViT-B **88–90M** or ViT-L **309M**. citeturn366572view1turn708776search17 | AudioSet-2M; **16 kHz, 10 s**, 128-bin fbank padded to 1024 time frames for patch alignment. citeturn366572view1turn133544search3 | Teacher/student SSL without text, but training corpus is AudioSet and is therefore label-curated. Do not use the authors’ AudioSet-finetuned checkpoint if minimizing label exposure. citeturn366572view1turn119964view3 | Official GitHub plus HF `worstchan/EAT-*`; repository is MIT. Both pure pretraining and AS-2M fine-tuned weights are offered. citeturn366572view1turn708776search0 | Authors’ extraction script uses the **last encoder layer**. Mean-pool patch/time tokens as a fixed embedding; an attention pool is a useful secondary analysis. citeturn366572view1 | **Label-assisted** |
| **BirdMAE** | Audio-MAE-derived **ViT-B/L/H**; about **86M / 307M / 632M**; main paper emphasizes ViT-L. citeturn133544search11turn708776search20 | BirdSet/Xeno-Canto training material; **32 kHz**, 128-bin log-fbank, approximately **5 s** in the native BirdMAE pipeline. citeturn133544search11turn133544search8 | MAE reconstruction objective is audio-only. However BirdSet/Xeno-Canto focal data are species-annotated and BirdSet’s training event selection uses a bird detector, so the corpus is not label-independent under your definition. citeturn978329view2turn133544search8 | Author checkpoints on Hugging Face for Base/Large/Huge. No clear license statement is surfaced on the model pages/repository search results, so treat model-weight licensing as **ambiguous pending explicit confirmation**. citeturn708776search7turn708776search28 | Do **not** rely only on a CLS token. The BirdMAE paper uses patch embeddings with prototypical pooling; the 2026 comparison found attentive probing especially effective for MAE/Transformer features. citeturn133544search11turn713717search9 | **Label-assisted** |
| **animal2vec** | SincNet-style waveform frontend + large Transformer; about **315M**, review reports 768-d representation. citeturn133544search8 | MeerKAT continuous field audio, **1,068 h**, standardized to **8 kHz**; released as **10-s** chunks. citeturn366572view2turn796654view0 | The SSL stage learns from unlabeled audio; later fine-tuning uses the 184 h annotated subset. The important distinction is therefore checkpoint identity: use the **pretrained** checkpoint, not `*_finetuned_MeerKAT_*`. citeturn366572view2turn272983view1 | Pretrained and finetuned Fairseq `.pt` weights at the Max Planck Edmond repository; code is MIT. citeturn272983view1turn796654view0 | Use `layer_results` from the pretrained Transformer; start with the last layer and temporal mean. Because animal2vec exposes all layer outputs, layer sweeps are practical and desirable. citeturn272983view1 | **Fully text- and label-free** for the SSL checkpoint; **label-assisted** for finetuned weights |
| **Perch 1 / Perch 2.0** | Perch 1 EfficientNet-B1, about **8M**, 1280-d; Perch 2.0 EfficientNet-B3 about **12M**, 1536-d, plus a large classification head. citeturn133544search8turn831107search2 | P1: Xeno-Canto bird recordings. P2: Xeno-Canto + iNaturalist + Animal Sound Archive + FSD50K, multi-taxa. **32 kHz, 5 s**. citeturn122989search8turn831107search2 | Directly trained for fine-grained species classification; P2 also uses self-distillation/prototype learning and source-prediction. Labels/taxonomy are central to the objective. citeturn978329view1 | Current Perch 2.0 on Google Kaggle Models; **Apache-2.0**. citeturn831107search2 | Use the exported **1536-d pooled `embedding`**. If experimenting with spatial pooling, P2 also exposes a `(5,3,1536)` pre-pooling tensor, but the official pooled embedding is the most reproducible choice. citeturn831107search2 | **Label-assisted** |
| **SurfPerch** | Perch/EfficientNet-B1 family, about **8M**, 1280-d. citeturn133544search8 | Coral-reef recordings + Xeno-Canto + Freesound; **32 kHz, 5 s**. citeturn122989search3 | Supervised multi-task outputs include 38 reef classes, 200 FSD50K classes and 10,932 bird species plus taxonomy heads. citeturn122989search3 | Google Kaggle/Zenodo; **Apache-2.0** model card. citeturn122989search3turn122989search4 | Use the official 1280-d `embedding`, which is already spatially pooled. citeturn122989search3 | **Label-assisted** |
| **BioLingual** | CLAP-style dual encoder: **HTS-AT audio encoder ≈31M** plus RoBERTa text encoder; whole system about **191M** in the 2026 review. citeturn133544search10turn133544search8 | AnimalSpeak, >1M audio-caption pairs assembled from Xeno-Canto, iNaturalist and other bioacoustic archives; native clips padded/cropped to **10 s**. The original HTS-AT frontend is commonly run at **48 kHz**. citeturn831107search6turn133544search10turn133544search8 | **Direct audio–text contrastive supervision**. Captions encode species, behavior and context and are derived from archive metadata. citeturn831107search8turn978329view3 | HF `davidrrobinson/BioLingual`; official code/model are public, but the model card does not surface a clear license in the retrieved metadata, so verify before redistribution. citeturn978329view3 | For reproduction use the model’s projected audio embedding; for your proposed validity criterion, exclude it from the primary encoder set because that representation is explicitly text-aligned. | **Text-trained** |
| **NatureLM-audio / BEATs-NLM** | BEATs audio encoder (~90M) + audio adaptor/U-Former + Llama 3.1 8B system; the relevant frozen audio representation in comparative work is **BEATs-NLM**, 768-d. citeturn133544search6turn713717search1 | Paired bioacoustics, speech and music data; **16 kHz mono, up to 10 s**. citeturn366572view3turn133544search7 | Audio-text pairs directly train the multimodal model. The audio encoder is described as **fine-tuned**, so BEATs-NLM is not merely the original audio-only BEATs initialization; it has received gradients in an audio-language training setup. citeturn133544search6 | HF `EarthSpeciesProject/NatureLM-audio`; **CC-BY-NC-SA-4.0**. The BioFoundation repo documents extraction/conversion of the BEATs-NLM encoder weights. citeturn708776search8turn713717search1 | For benchmark reproduction use the extracted final BEATs sequence and attentive pooling; **do not use it in the no-text primary analysis**. | **Text-trained** |
| **OpenBEATs** (2025) | BEATs-compatible masked-token Transformer: Base **90M**, Large **300M**. citeturn119964view1 | About **20k h / 7.3M examples** from AudioSet, FreeSound, BBC Sound Effects, iNaturalist and other domains. BEATs-compatible front end is effectively **16 kHz, 10-s** framing for standard use. citeturn119964view0turn119964view1 | No text loss in encoder pretraining, but the corpus contains strongly metadata/label-curated sources including AudioSet and iNaturalist. Thus it is not “label-free” under your provenance requirement. citeturn119964view0 | Official ESPnet HF collection and PyPI/GitHub; current HF checkpoints are marked **CC-BY-4.0**. citeturn122989search1turn708776search33 | Use patch-level final encoder outputs with temporal/patch mean; if downstream probing is allowed, attention pooling is worth testing. | **Label-assisted** |

Two additional recent models are scientifically relevant but less useful for your clean-primary set. **ProtoCLR** uses CvT-13, about 20M parameters, six-second bird clips and contrastive/prototypical learning; its method explicitly exploits class identity/prototypes, so it is label-assisted. The authors provide HF checkpoints. citeturn122989search5turn122989search6 The 2026 comparative review also evaluates BirdSet-trained ConvNeXt models, but these are directly species-supervised and therefore do not help with your validity constraint. citeturn114278search0

### Provenance audit: where labels or text enter

The distinction is sharpest for the models that are usually described simply as “SSL.”

**AVES/BirdAVES.** AVES uses HuBERT acoustic-unit pseudo-labels generated from the audio itself, so its optimization target is not a human annotation. Nevertheless, AVES-bio was built by taking all AudioSet examples falling under the “Animal” ontology node and the VGGSound animal class group. The paper explicitly acknowledges instance selection as the one annotation-dependent step. citeturn366572view0 BirdAVES then adds Xeno-Canto and, for `bioxn`, iNaturalist. Those archives are organized around species/taxonomic metadata, so a claim that BirdAVES is fully label-independent would be too strong. citeturn122989search9

**BEATs/OpenBEATs.** BEATs predicts discrete acoustic tokens, not class names. Its tokenizer is trained by distillation from earlier audio encoders, making the core mechanism self-supervised; however the entire pretraining corpus is AudioSet, an ontology/human-labeled collection. citeturn133544search1turn119964view1 The later `iter3+` variant also explicitly names an AS20K tokenizer, making provenance even less suitable for a strict “no label involvement” definition. citeturn133544search0 OpenBEATs broadens the corpus to FreeSound, iNaturalist, BBC and other sources, but this does not eliminate label/metadata-based dataset construction. citeturn119964view0

**EAT.** EAT is cleaner at the objective level: it is teacher-student/self-distillation audio SSL. The problem for your study is still AudioSet corpus provenance, not the loss. The official repository provides both pure-pretraining and explicitly AudioSet-finetuned checkpoints; the former is the only defensible variant if EAT is retained as a secondary comparison. citeturn366572view1

**BirdMAE.** Mask-and-reconstruct itself is label-free. The ambiguity is data selection. BirdMAE trains on the BirdSet/Xeno-Canto training collection, and the 2026 review notes that BirdSet’s Xeno-Canto segments are chosen from detected events using a bird detector. That means a label-trained model contributes to selecting what the MAE sees, even though species labels are absent from the reconstruction loss. citeturn133544search8 I would explicitly disclose this as **label-assisted through corpus construction**, not describe it as clean SSL.

**animal2vec.** MeerKAT is an unusually useful contrast case because the release contains a much larger body of field audio than the fully annotated subset: 1,068 h total versus 184 h fully labeled. The repository distinguishes the SSL pretraining stage from supervised refinement and separately provides pretrained and finetuned model files. citeturn366572view2turn272983view1 This is why animal2vec can reasonably occupy your cleanest provenance category—provided the exact pretrained checkpoint hash is recorded and no finetuned classifier weights are loaded.

**Perch family.** Perch is not ambiguous: species classification is the pretraining task. Perch 2.0 adds self-distillation and source prediction but remains label/taxonomy trained. citeturn978329view1 SurfPerch exposes reef, FSD50K, species, genus, family and order heads, making its supervisory provenance explicit. citeturn122989search3 These models remain valuable controls because their embeddings are exceptionally strong, but they cannot support a claim that semantic labels played no role.

**BioLingual and NatureLM-audio.** Both fail the “no text seen during audio training” criterion directly. BioLingual learns audio–caption alignment with a CLAP-like contrastive objective. citeturn133544search10turn978329view3 NatureLM-audio combines a fine-tuned BEATs encoder with Llama and trains on carefully constructed audio–text pairs spanning bioacoustics, speech and music. citeturn366572view3turn133544search6 They are useful *positive text-exposure controls*, not admissible primary encoders.

### Clip-level embedding extraction

For a fair unpaired-alignment experiment, I would avoid comparing whatever “default embedding” each downstream package happens to return. Instead standardize extraction according to architecture and freeze every encoder.

For **HuBERT-like waveform models**—AVES, BirdAVES and animal2vec—extract hidden states before any task classifier. Use the **final Transformer layer as the preregistered primary representation**, mask padded time steps, then average across time. animal2vec exposes all Transformer `layer_results`, so a secondary layer sweep is straightforward. citeturn272983view1 For AVES/BirdAVES, either process one clip per batch or enforce identical waveform lengths: ESP warns that zero padding itself changes their hidden representations, even when lengths are passed, and specifically recommends `batch_size=1` for embedding precomputation. citeturn232375search0

For **BEATs, EAT, OpenBEATs and BirdMAE**, retain the full final patch/token sequence before a classification head. A simple mask-aware mean is the least assumption-heavy fixed representation. However, the 2026 standardized bioacoustic comparison shows that Transformer models improve substantially under attentive pooling: BEATs, for example, rose from 94.10 to 97.98 mean AUROC on BEANS and from 72.70 to 82.28 on BirdSet; BirdMAE reached 98.18 and 86.54 respectively with attentive probing. citeturn114278search0turn713717search0 For your study I would therefore distinguish two conditions: **fixed mean-pool embeddings** for the actual audio–text alignment, and **attentive/prototypical probes only as a representation-quality diagnostic**, because a learned attention pool introduces downstream labels.

BirdMAE deserves special treatment. The authors’ frozen-representation experiments use **prototypical pooling over patch embeddings**, rather than treating a single CLS vector as the canonical clip representation. citeturn133544search11turn713717search9 If your alignment algorithm itself must remain unsupervised, use mean-pooled patch embeddings as the primary representation and report prototypical/attentive pooling only in an auxiliary supervised benchmark.

For **Perch 2.0**, no custom pooling is necessary for the main analysis: the released model directly emits a 1536-dimensional pooled `embedding`; it also exposes the `(5,3,1536)` tensor before spatial pooling if you want a controlled pooling ablation. citeturn831107search2 SurfPerch similarly emits a 1280-dimensional clip embedding. citeturn122989search3

I would also normalize all clip embeddings with L2 normalization **after** pooling and before the unpaired alignment stage. That is not a property of the pretrained models; it is an experimental standardization choice, and should therefore be applied identically across encoders rather than inherited from model-specific classification heads.

### Bioacoustic benchmark evidence

Benchmark scores require care because published papers use different adaptation regimes and metrics. The cleanest cross-model evidence as of 2026 is the standardized **Foundation Models for Bioacoustics** evaluation, which evaluates frozen encoders under common linear and attentive probes on BEANS and BirdSet. It reports mean AUROC across the selected tasks, excluding BirdSet’s POW validation task. citeturn114278search0turn746592search0 These numbers should not be conflated with the original BEANS leaderboard averages or Perch’s native benchmark protocols.

| Model | BEANS evidence | BirdSet evidence | Interpretation |
|---|---|---|---|
| **AVES-bio** | Original AVES/BirdAVES repo reports BEANS average **0.643** for AVES-bio. citeturn122989search9 Perch 2.0 paper’s transfer comparison reports BEANS mean classification accuracy **0.817** and detection mAP **0.398** after AVES fine-tuning. citeturn713717search2 | Evaluated in later comparative work; performance is markedly below specialized bird encoders. citeturn746592search0 | Solid historical bioacoustic SSL baseline; no longer top-tier. |
| **BirdAVES-biox-base / large** | ESP reports average BEANS **0.678** for biox-base, **0.686** for biox-large; bird-only BEANS averages **0.476** and **0.511**. citeturn122989search9 The 2026 common-probe study reports **87.89 AUROC linear / 97.11 attentive** on its BEANS subset. citeturn713717search0 | **65.58 linear / 78.87 attentive AUROC** in the same standardized study. citeturn713717search0 | Stronger than AVES but still sensitive to pooling/probe design. |
| **BEATs** | **94.10 linear / 97.98 attentive AUROC** in the 2026 standardized comparison. citeturn114278search0turn713717search0 | **72.70 linear / 82.28 attentive AUROC**. citeturn114278search0 | Very strong cross-taxa general-audio SSL baseline despite no bioacoustic specialization. |
| **EAT** | Included in the BioFoundation evaluation framework and relevant as an AudioSet SSL comparator; the authors’ repository provides the exact checkpoint used by the framework. citeturn713717search1 | Evaluated in contemporary BirdSet work, but I would avoid quoting a single cross-paper number without matching checkpoint/probe protocol. | Include as a methodological contrast to BEATs rather than because it dominates bioacoustic benchmarks. |
| **BirdMAE** | **94.37 linear / 98.18 attentive AUROC** in the common-probe evaluation, second only to BEATs-NLM under attentive probing. citeturn713717search0 Perch 2.0 paper reports mean BEANS classification accuracy about **0.800** for BirdMAE attentive probing on the subset it evaluated. citeturn978329view4 | **77.66 linear / 86.54 attentive AUROC**, the best probing-based result in the 2026 comparative review. citeturn713717search0 | Best self-reconstruction bird-specialized representation among the broadly compared models. |
| **animal2vec** | No standard BEANS result reported in the original work; evaluation is on MeerKAT and NIPS4Bplus. citeturn831107search0 | No canonical BirdSet score in the primary paper. | Benchmark gap is a disadvantage, but provenance is a major advantage for your study. |
| **Perch 2.0** | Perch paper reports mean BEANS classification accuracy **0.835–0.839** with linear probing depending on checkpoint, and detection mAP up to **0.504** with prototypical probing. citeturn713717search2turn978329view4 | Perch 2.0 reports BirdSet AUROC **0.902–0.908**, depending on model-selection strategy, without tuning the embedding backbone. citeturn713717search2 | Outstanding representation quality, but semantically supervised and therefore unsuitable as a clean primary encoder. |
| **BioLingual** | Original/OpenBEATs comparison reports strong BEANS transfer; Perch 2.0 paper gives detection mAP **0.479** for the fine-tuned BioLingual baseline. citeturn119964view3turn713717search2 | Not a central BirdSet baseline in the standardized comparison. | Useful text-supervised upper/control condition. |
| **BEATs-NLM / NatureLM-audio encoder** | **98.57 mean AUROC** under attentive probing in the 2026 standardized review, the best reported there. citeturn114278search0 | Also evaluated strongly in BioFoundation; the model’s advantage is consistent with additional bioacoustic audio-language training. citeturn746592search0 | Excellent representation, but text contamination is intrinsic. |
| **OpenBEATs** | Paper reports state of the art among its SSL comparisons on **6 of 10 BEANS datasets** and gives full per-task results; e.g. it is competitive with or better than BioLingual on several tasks. citeturn119964view3turn451994search7 | No canonical BirdSet result in the original OpenBEATs paper. | Strong newer audio-only objective; provenance still label-assisted through its data sources. |
| **ProtoCLR** | 2026 review: about **97.21 linear / 97.17 attentive AUROC** on its BEANS subset. citeturn713717search0 | **75.93 linear / 78.95 attentive AUROC**. citeturn713717search0 | Interesting domain-invariance control, but it explicitly exploits class structure. |

The headline benchmarking result is therefore not that bioacoustic specialization always wins. The 2026 peer-reviewed comparison finds that **general AudioSet SSL such as BEATs can beat several bird-specific models on the diverse BEANS tasks once representations are pooled appropriately**, while **BirdMAE and Perch dominate on BirdSet**, where training-domain match matters much more. citeturn746592search0turn114278search0

### Recommended encoder panel for this study

I would use a **five-model primary/secondary panel plus two contamination controls**, rather than simply selecting the highest benchmark scores.

1. **animal2vec pretrained-only — primary clean anchor.** It is the strongest candidate here for your literal validity requirement: raw-waveform SSL on field bioacoustics with a released pretraining checkpoint distinct from supervised refinement. It also gives you a mammalian, sparse-event domain and a very different frontend from spectrogram MAEs. The cost is narrow taxonomy and 8-kHz bandwidth. citeturn366572view2turn272983view1

2. **BirdMAE-L — domain-specific reconstruction SSL, labeled-data-curation sensitivity analysis.** It provides the strongest BirdSet transfer among the self-supervised bird encoders in the standardized comparison, and its masked-reconstruction objective is conceptually very different from animal2vec. Treat it explicitly as **label-assisted through corpus construction**, not as a clean encoder. citeturn133544search11turn713717search0

3. **BEATs pretrained, preferably a non-finetuned iteration — general-audio masked-token baseline.** This gives you a general-domain encoder with very strong BEANS performance and a discrete-token predictive objective. Because AudioSet is label-curated, it belongs in a secondary rather than strict-primary analysis. citeturn133544search1turn114278search0

4. **EAT-base pretrained — teacher-student/general-audio contrast to BEATs.** EAT has similar domain coverage but a distinct efficient teacher-student SSL recipe and is lighter to run. Use the `*_pretrain` checkpoint, not AS-2M-finetuned. citeturn366572view1turn708776search0

5. **BirdAVES-biox-large — raw-waveform HuBERT bird model.** It provides the bird-specialized raw-waveform counterpart to BirdMAE’s spectrogram reconstruction, making the panel cover two distinct bird SSL paradigms. It must be labeled-assisted in the provenance table because of AVES-bio’s label-filtered core and the Xeno-Canto corpus. citeturn366572view0turn122989search9

6. **OpenBEATs-Base or Large — optional newer robustness check.** If compute permits a sixth encoder, OpenBEATs is the most useful 2025 addition: it broadens BEATs-style masked-token learning from AudioSet to roughly 20k hours across environmental, music and bioacoustic data, and it performs strongly on BEANS. It remains label-assisted because the source corpora are metadata/class curated. citeturn119964view0turn119964view3

I would keep **Perch 2.0** as a **supervised semantic upper bound** and **BioLingual or BEATs-NLM** as a **text-exposure positive control**, but not include either in the principal claim about language-naïve audio encoders. Perch tells you how much species supervision can buy; BioLingual/NatureLM-audio tells you what happens when audio has already been explicitly aligned to language. citeturn978329view1turn978329view3turn133544search6 SurfPerch is useful only if marine/reef sounds are a major part of your target data, because its strongest reason for inclusion is domain rather than provenance diversity. citeturn122989search3

For the paper’s principal validity statement, I would therefore phrase the design conservatively: **animal2vec-pretrain is the strict label/text-free condition; BirdMAE, BEATs, EAT, BirdAVES and OpenBEATs are audio-objective models with varying degrees of label-assisted corpus provenance; Perch is supervised-label-trained; BioLingual and NatureLM-audio are text-trained.** That wording matches the primary-source record and avoids equating “self-supervised objective” with “no semantic information entered training.” citeturn366572view0turn366572view2turn119964view0turn366572view3

### Reproducibility and preregistration implications

The study should record the **exact checkpoint filename, repository revision/hash, and whether the checkpoint is pretraining-only or downstream-finetuned**. This is especially important for BEATs, EAT and animal2vec because their official releases contain both pretrained and semantically fine-tuned weights. citeturn232375search2turn366572view1turn272983view1 For NatureLM-audio, extracting “just the BEATs encoder” does not make it text-naïve if that BEATs encoder comes from the NatureLM checkpoint, because the project explicitly describes it as a fine-tuned audio encoder. citeturn133544search6

A defensible preregistration would also distinguish **objective provenance** from **corpus provenance** in two separate columns rather than collapsing them into a single SSL/supervised flag. AVES is probably the clearest demonstration of why: its objective is genuinely self-supervised, but the authors explicitly use human class labels to construct the animal subset. citeturn366572view0 BirdMAE poses the subtler version, where a label-trained event detector influences clip selection even though no species target appears in the MAE loss. citeturn133544search8

Finally, benchmark-driven layer selection can itself leak supervision if you choose the “best layer” using BEANS/BirdSet labels. For your core alignment experiment, preregister **last hidden layer + fixed mean pooling** as the architecture-neutral primary extraction rule. Report supervised layer sweeps or attentive pooling only as a separate representation-quality analysis. This matters because the common 2026 benchmark shows that pooling choice alone can shift BEATs by nearly four AUROC points on BEANS and almost ten on BirdSet, and BirdAVES by roughly nine and thirteen points respectively. citeturn114278search0turn713717search0 A fixed extraction rule therefore protects the unpaired-alignment claim from inadvertently turning benchmark labels into an encoder-selection signal.
