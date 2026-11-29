"""WhAM, the Whale Acoustics Model (Project CETI, NeurIPS 2025, arXiv 2512.02206): VampNet (masked acoustic token
model over a neural codec) fine-tuned on sperm-whale codas. 44.1 kHz raw waveform, 20 blocks x 1280. Env: hk-wham.

Weights: Zenodo record 17633708 (CC-BY-NC-ND-4.0), `coarse.pth` (the 20-block transformer over the first 4 codebooks,
LoRA weights included) and `codec.pth` (LAC/DAC codec, 44.1 kHz, hop 768 = 57.4 tokens per second, 14 codebooks) in
`$HK_MODELS/wham/`, md5 checked at download (`scripts/download_models.py wham`, rows in `MANIFEST.md`). The record's
`c2f.pth` and `wavebeat.pth` are only for generation and are not downloaded.

Code: github.com/Project-CETI/wham at commit 00a8b787c0 (its VampNet fork in `vampnet/`), installed into the env
with `--no-deps` (`environments/install_hk_wham.sh`); a reference checkout of the same commit is in
`$HK_MODELS/wham/code/`. The model is built by the authors' own `vampnet.interface.Interface` (codec + coarse only).

Embedding = the authors' recipe, `VampNetWrapper.vampnet_embed` in `wham/embedding/models.py`:
    sig = interface.preprocess(sig)                       # mono, -24 LUFS, peak <= 1 (resampling is a no-op here)
    z = interface.encode(sig)[:, :4]                      # codec tokens of the 4 coarse codebooks (preprocesses again)
    z_latents = coarse.embedding.from_codes(z, codec)     # codebook vectors, [B, 4 * 8, T]
    _, activations = coarse(z_latents, return_activations=True)   # [20, B, T, 1280], output of every block
The authors take `activations[10]` and average over time. Here every block is returned, mean over the T tokens:

    key 0        input to block 1 (the 1x1 projection of the codebook vectors)
    key k        output of block k, k = 1..20  (the authors' `activations[k - 1]`)

so the authors' layer, 0-based index 10, is KEY 11 = `info["default_layer"]`. The classifier head after the last
block is not run (it does not change the activations).

Differences from how the authors use it:
  * Sample rate. The authors hand the model 16 kHz audio and `interface.preprocess` resamples it to 44.1 kHz (julius
    sinc). `sample_rate` here is 44 100, the rate the codec consumes, so the pipeline resamples once from the native
    rate. For sources recorded above 16 kHz the model then also sees the band above 8 kHz, which the authors'
    downstream runs never fed it (the codec and the generative training run at 44.1 kHz). To reproduce the authors'
    downstream numbers, band-limit the audio to 8 kHz first.
  * Padding. The authors zero-pad every batch to its longest clip and average over the padding too. Here clips run
    in groups of exactly equal length, so no padding enters a mean. The codec itself right-pads a clip to a multiple
    of 768 samples; the last token (< 17 ms of zeros) is kept.
  * Batching. Tokens are discrete, so the embedding is not continuous in the input: cuDNN picks its convolution
    algorithm by batch size, the codec latents then differ by ~1e-3 (TF32) and a few tokens per thousand flip, which
    moves a clip's mean by up to a few percent. Every convolution (the codec, and the 1x1 projection in front of
    block 1) therefore runs one clip at a time, which costs nothing (they scale linearly with the batch) and makes
    a clip's tokens and block-1 input those of the authors' recipe on that clip alone, whatever else is in the
    batch. Loudness normalisation and the transformer blocks (linear layers and attention only) run batched.
  * Long clips. The transformer has relative positions and takes any length, and the authors' recipe has no limit,
    but the model was trained on 10 s excerpts (575 tokens) and attention memory grows with length squared. Clips
    longer than 575 tokens (441 600 samples, 10.01 s) are split into chunks of that length; each chunk goes through
    the recipe on its own (own loudness normalisation, as in training) and the chunk means are averaged, weighted by
    chunk length. A trailing remainder under 1 s is dropped unless it is the only chunk (same rule as CLAP2).

Verified with `pipeline/preprocessing/scripts/verify_wham.py` on 8 DSWP codas and 8 DogSpeak barks (A40 and
RTX 4500 Ada; reports in `pipeline/preprocessing/runs/2026-11-28_wham-verify/`):
  * every key k+1 against the time-mean of the authors' `vampnet_embed(sig, layer=k)` (their function, compiled
    from the checkout) on the same 44.1 kHz audio: relative error 0.0 for all 20 layers and 16 clips (bit-identical);
    key 10 against the authors' layer 10 is 0.19 off, which confirms the index shift.
  * one call with batches of 16 against one call per clip: relative error at key 11 median 5e-7, max 5e-6.
  * the authors' 16 kHz route (julius 16 -> 44.1 kHz) against soxr 16 -> 44.1 kHz of the same 16 kHz clip: cosine at
    key 11 0.972 to 0.9998 (relative error 0.02 to 0.24, worst for a 0.13 s bark): the tokens react to the resampler.
    Against the same DSWP recordings resampled once from their native 44.1 / 48 kHz: cosine 0.58 to 0.76, the effect
    of the band above 8 kHz.
  * a 27.3 s clip: equal to the weighted mean of its three chunks (4e-8); cosine 0.989 to the authors' recipe on the
    whole clip without chunking.
  * empty, one-sample, 0.1 s and silent clips give finite vectors.
"""

import importlib.metadata
import json
from collections import defaultdict

import numpy as np
import torch

from hackatum.encoders.audio._common import as_mono_f32, pad_to
from hackatum.paths import MODELS

DIR = MODELS / "wham"
COARSE = DIR / "coarse.pth"
CODEC = DIR / "codec.pth"
MD5 = {"coarse.pth": "0c1194ac517cd969aee295a362f60761", "codec.pth": "478875644e1591ea771903c18e8b71c7"}
URL = "https://zenodo.org/records/17633708 (coarse.pth, codec.pth)"
CODE_REPO = "https://github.com/Project-CETI/wham"
CODE_COMMIT = "00a8b787c040db23cd51ac4417481a09ac354985"
CODE_CHECKOUT = DIR / "code"

SR = 44100  # codec sample rate
HOP = 768  # codec hop: one token per 768 samples
CHUNK_TOKENS = 575  # = Interface.s2t(10 s), the training excerpt length
CHUNK = CHUNK_TOKENS * HOP  # 441 600 samples
AUTHORS_LAYER = 10  # 0-based index into the authors' activations = key 11 here


def installed_commit() -> str | None:
    """Commit of the installed `vampnet` package when pip installed it from git, else None."""
    try:
        text = importlib.metadata.distribution("vampnet").read_text("direct_url.json")
        return json.loads(text or "{}").get("vcs_info", {}).get("commit_id")
    except importlib.metadata.PackageNotFoundError:
        return None


def check_keys(model: torch.nn.Module, path) -> None:
    """The authors load with strict=False, which hides missing weights: require the checkpoint to cover the model."""
    saved = set(torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"])
    own = set(model.state_dict())
    if saved != own:
        raise RuntimeError(f"{path}: checkpoint and model differ: missing {sorted(own - saved)[:5]}, "
                           f"unexpected {sorted(saved - own)[:5]}")


class WhAMEncoder:
    name = "wham"
    sample_rate = SR

    def __init__(self, device: str = "cuda", max_batch: int = 16, max_tokens: int = 2400):
        """One transformer pass holds at most max_batch chunks and at most max_tokens tokens (attention memory is
        20 heads x batch x tokens^2; 10 s chunks gain nothing from larger batches, 1 s clips about 3x)."""
        from audiotools import AudioSignal
        from vampnet.interface import Interface

        commit = installed_commit()
        if commit is not None and commit != CODE_COMMIT:
            raise RuntimeError(f"vampnet is installed from commit {commit}, this wrapper was verified on {CODE_COMMIT}")
        self._signal = AudioSignal
        self.interface = Interface(codec_ckpt=str(CODEC), coarse_ckpt=str(COARSE), device=device)  # eval mode
        codec, coarse = self.interface.codec, self.interface.coarse
        check_keys(codec, CODEC)
        check_keys(coarse, COARSE)
        assert codec.sample_rate == SR and codec.hop_length == HOP, (codec.sample_rate, codec.hop_length)
        assert self.interface.s2t(coarse.chunk_size_s) == CHUNK_TOKENS, coarse.chunk_size_s
        assert not coarse.training and not codec.training
        self.device = device
        self.max_batch = max_batch
        self.max_tokens = max_tokens
        self.num_layers = coarse.n_layers
        self.info = {
            "encoder": self.name,
            "checkpoint": str(COARSE),
            "codec_checkpoint": str(CODEC),
            "md5": MD5,
            "revision": URL,
            "license": "CC-BY-NC-ND-4.0",
            "code": f"{CODE_REPO} @ {CODE_COMMIT} (vampnet fork; recipe: wham/embedding/models.py "
                    "VampNetWrapper.vampnet_embed)",
            "code_commit": CODE_COMMIT,
            "code_installed_commit": commit or "unknown (vampnet not installed from git)",
            "code_checkout": str(CODE_CHECKOUT),
            "provenance": "self-supervised (masked acoustic token modelling; VampNet pretrained on music, adapted to "
                          "animal sounds, fine-tuned on sperm-whale codas)",
            "sample_rate": SR,
            "num_layers": self.num_layers,
            "dim": coarse.embedding_dim,
            "n_codebooks": coarse.n_codebooks,
            "tokens_per_second": SR / HOP,
            "default_layer": AUTHORS_LAYER + 1,
            "authors_layer": f"activations[{AUTHORS_LAYER}] (0-based) in the authors' code = key {AUTHORS_LAYER + 1} "
                             "here (output of block 11)",
            "pooling": "mean over codec tokens (17.4 ms) of each block output; layer 0 = input to block 1; "
                       "chunks of a long clip averaged weighted by chunk length",
            "preprocessing": "authors' Interface.preprocess per chunk (mono, -24 LUFS, peak <= 1), codec tokens of "
                             f"the first {coarse.n_codebooks} codebooks (codec run one clip at a time); "
                             "equal-length groups, no batch padding; "
                             f"clips longer than {CHUNK} samples ({CHUNK / SR:.2f} s, the training length) are split "
                             "into chunks of that length (a trailing chunk < 1 s is dropped unless it is the only "
                             "one), embedded separately and averaged, weighted by chunk length",
            "chunk_seconds": CHUNK / SR,
        }

    @torch.inference_mode()
    def _layer_means(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, n] at 44.1 kHz, equal lengths -> [num_layers + 1, B, dim]: token mean of the input to block 1
        and of every block output. Same operations as the authors' vampnet_embed."""
        interface, coarse, codec = self.interface, self.interface.coarse, self.interface.codec
        sig = self._signal(x[:, None, :], sample_rate=SR)
        sig = interface.preprocess(sig)
        # interface.encode(sig) = preprocess once more, then codec.encode; the codec one clip at a time (docstring)
        samples = interface.preprocess(sig).to(self.device).samples
        z = torch.cat([codec.encode(samples[i : i + 1], SR)["codes"] for i in range(len(samples))])
        z = z[:, : coarse.n_codebooks, :]
        z_latents = coarse.embedding.from_codes(z, codec)
        # VampNet.forward(z_latents, return_activations=True) without its classifier head
        h = torch.cat([coarse.embedding(z_latents[i : i + 1]) for i in range(len(z_latents))])  # [B, dim, T]
        mask = torch.ones_like(h, dtype=torch.bool)[:, :1, :].squeeze(1)
        h = h.transpose(1, 2)  # [B, T, dim]
        _, activations = coarse.transformer(x=h, x_mask=mask, return_activations=True)  # [L, B, T, dim]
        return torch.cat([h.mean(1)[None], activations.mean(2)])

    def embed(self, waveforms: list[np.ndarray]) -> dict[int, np.ndarray]:
        chunks, owner, weight = [], [], []
        for i, w in enumerate(waveforms):
            w = as_mono_f32(w)
            for s in range(0, max(len(w), 1), CHUNK):
                seg = w[s : s + CHUNK]
                if s > 0 and len(seg) < SR:  # drop a trailing remainder < 1 s of a longer clip
                    continue
                chunks.append(pad_to(seg, 1))  # an empty clip becomes one zero sample (one token of silence)
                owner.append(i)
                weight.append(len(chunks[-1]))
        per_chunk = np.zeros((len(chunks), self.num_layers + 1, self.info["dim"]), np.float64)
        groups = defaultdict(list)  # exact length -> chunk indices
        for i, c in enumerate(chunks):
            groups[len(c)].append(i)
        for n, members in groups.items():
            step = max(1, min(self.max_batch, self.max_tokens // -(-n // HOP)))
            for j in range(0, len(members), step):
                idx = members[j : j + step]
                x = torch.from_numpy(np.stack([chunks[i] for i in idx])).to(self.device)
                per_chunk[idx] = self._layer_means(x).float().transpose(0, 1).cpu().numpy()
        owner, weight = np.array(owner), np.array(weight, np.float64)
        acc = np.zeros((len(waveforms),) + per_chunk.shape[1:])
        np.add.at(acc, owner, per_chunk * weight[:, None, None])
        acc /= np.bincount(owner, weights=weight, minlength=len(waveforms))[:, None, None]
        return {k: acc[:, k].astype(np.float32) for k in range(self.num_layers + 1)}


def load(device: str = "cuda") -> WhAMEncoder:
    return WhAMEncoder(device)
