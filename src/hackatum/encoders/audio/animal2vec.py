"""animal2vec (large, MeerKAT, *pretrained SSL only*) as a frozen audio encoder, via the a2v2 PyTorch port.

Usage (env `hk-a2v`):

    from hackatum.encoders.audio import animal2vec
    enc = animal2vec.load("cuda")
    layers = enc.embed([wave_8khz_float32, ...])   # {0: [B,1024], 1: [B,1024], ..., 24: [B,1024]}

Layer indexing (see `hackatum.cache`): 0 = input to the first transformer block (conv features + conv positional
encoding), 1..8 = the 8 prenet blocks, 9..24 = the 16 main blocks. Each layer is the *residual-stream* block output
(`out[0]` of the block forward, captured with forward hooks), mean-pooled over time. We deliberately do not use
a2v2's `layer_outputs`/`prenet_layers`: those are the FFN-branch data2vec teacher targets, not the residual stream.
Layer 24 is before the main stack's optional final LayerNorm (the MeerKAT large config has none: post-norm blocks).

Preprocessing: mono float32 at 8 kHz, a2v2's per-clip waveform layer-norm (`normalize_waveform`), no padding to
10 s. Clips are batched only with clips of *exactly* the same length, so no padding mask is ever needed and the
result for a clip does not depend on what else is in the batch. Clips shorter than `MIN_SAMPLES` are zero-padded
to that length after normalisation (documented in `info`).

Weights: the raw Edmond checkpoint is converted once with `scripts/convert_animal2vec.py` into a2v2's native
format; `load()` reads the converted file (path overridable with HK_A2V_CHECKPOINT). The converted file lives in
MODELS/animal2vec_converted/ (MODELS/animal2vec/ is not writable for the team) next to a .json with sha256s.

Numerics: fp32 with TF32 cuDNN convolutions disabled inside `embed()`; with TF32 the pooled vectors changed by
~1e-4 depending on batch size, without it reruns are bit-identical and batch dependence is ~1e-6.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from hackatum.paths import MODELS

RAW_CHECKPOINT = MODELS / "animal2vec" / "animal2vec_large_pretrained_MeerKAT_240507.pt"
CONVERTED_DIR = MODELS / "animal2vec_converted"
CONVERTED_CHECKPOINT = CONVERTED_DIR / "animal2vec_large_pretrained_MeerKAT_240507.native.pt"
A2V2_REPO = "https://github.com/julian-carpenter/a2v2"
A2V2_COMMIT = "3ed55ac8e2d867cf089c1f5bae7ca3fa16cc7495"
SAMPLE_RATE = 8000
MIN_SAMPLES = 400  # 50 ms; shorter clips are zero-padded (after normalisation) to this length
DEFAULT_MAX_BATCH_SAMPLES = 8000 * 30  # per forward pass (30 s of audio, ~2.5 GiB peak GPU in fp32)


# ----------------------------------------------------------------------------------------------------------------
# Pure helpers (no checkpoint / GPU needed; unit-tested on CPU)
# ----------------------------------------------------------------------------------------------------------------

def masked_time_mean(x, valid=None):
    """Mean over the time axis of `x` [B, T, D], counting only frames where `valid` [B, T] is True.

    Works for numpy arrays and torch tensors. `valid=None` means all frames are valid.
    """
    if valid is None:
        return x.mean(1)
    if hasattr(x, "new_zeros"):  # torch
        w = valid.to(x.dtype).unsqueeze(-1)
        return (x * w).sum(1) / w.sum(1).clamp_min(1)
    w = valid.astype(x.dtype)[..., None]
    return (x * w).sum(1) / np.maximum(w.sum(1), 1)


def length_buckets(lengths: list[int], max_batch_samples: int = DEFAULT_MAX_BATCH_SAMPLES) -> list[list[int]]:
    """Group indices into batches of *equal-length* clips, each with at most `max_batch_samples` total samples
    (but always at least one clip). Deterministic: ordered by (length, index)."""
    by_len: dict[int, list[int]] = {}
    for i, n in enumerate(lengths):
        by_len.setdefault(int(n), []).append(i)
    batches = []
    for n in sorted(by_len):
        per = max(1, max_batch_samples // max(n, 1))
        idx = by_len[n]
        batches += [idx[j : j + per] for j in range(0, len(idx), per)]
    return batches


def as_mono_float32(w) -> np.ndarray:
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 1:
        raise ValueError(f"expected a mono 1-D waveform, got shape {w.shape}")
    if w.size == 0:
        raise ValueError("empty waveform")
    return w


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------------------------------------------------

CHUNK_S = 30.0  # longer inputs are embedded in 30 s chunks and averaged (memory; pretraining used 10 s clips)


class Animal2VecEncoder:
    name = "animal2vec"
    sample_rate = SAMPLE_RATE
    num_layers = 24

    def __init__(self, model, device: str, info: dict, max_batch_samples: int = DEFAULT_MAX_BATCH_SAMPLES):
        import torch

        self.torch = torch
        self.model = model
        self.device = torch.device(device)
        self.info = info
        self.max_batch_samples = max_batch_samples
        self.dim = int(info["dim"])
        self.use_cls = bool(getattr(model, "use_cls_token", False))
        self._pooled: dict[int, "torch.Tensor"] = {}
        blocks = [*model.prenet.blocks, *model.transformer.blocks]
        if len(blocks) != self.num_layers:
            raise RuntimeError(f"expected {self.num_layers} blocks, found {len(blocks)}")
        self._hooks = [model.prenet.register_forward_pre_hook(self._pre_hook)]
        for k, blk in enumerate(blocks, start=1):
            self._hooks.append(blk.register_forward_hook(self._make_hook(k)))

    def _pool(self, x):
        if self.use_cls:
            x = x[:, 1:]
        return masked_time_mean(x.float(), None)

    def _pre_hook(self, module, args):
        self._pooled[0] = self._pool(args[0])

    def _make_hook(self, k: int):
        def hook(module, args, out):
            self._pooled[k] = self._pool(out[0])  # residual stream, NOT out[1] (FFN teacher target)

        return hook

    def embed(self, waveforms: list[np.ndarray]) -> dict[int, np.ndarray]:
        """Clips up to CHUNK_S run whole; longer clips (e.g. 60-120 s DOLPHINFREE recordings, whose full attention
        needs > 40 GB) are split into CHUNK_S chunks whose pooled layers are averaged, weighted by chunk length
        (a trailing remainder < 1 s is dropped unless it is the only chunk)."""
        torch = self.torch
        from a2v2.data import normalize_waveform

        waves = [as_mono_float32(w) for w in waveforms]
        step = int(CHUNK_S * SAMPLE_RATE)
        chunks, owner, weight = [], [], []
        for i, w in enumerate(waves):
            for s in range(0, max(w.size, 1), step):
                seg = w[s:s + step]
                if s > 0 and seg.size < SAMPLE_RATE:
                    continue
                chunks.append(seg)
                owner.append(i)
                weight.append(max(seg.size, 1))
        acc = {k: np.zeros((len(waves), self.dim), dtype=np.float64) for k in range(self.num_layers + 1)}
        for idx in length_buckets([c.size for c in chunks], self.max_batch_samples):
            x = normalize_waveform(torch.from_numpy(np.stack([chunks[i] for i in idx])).to(self.device))
            if x.shape[-1] < MIN_SAMPLES:
                x = torch.nn.functional.pad(x, (0, MIN_SAMPLES - x.shape[-1]))
            self._pooled.clear()
            # TF32 cuDNN convs make results depend on batch size (~1e-4 abs); full fp32 keeps it at ~1e-6.
            cudnn = torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False)
            with cudnn, torch.inference_mode():
                self.model(x)
            for k, v in self._pooled.items():
                v = v.cpu().numpy().astype(np.float64)
                for b, i in enumerate(idx):
                    acc[k][owner[i]] += v[b] * weight[i]
        total = np.bincount(owner, weights=weight, minlength=len(waves))[:, None]
        return {k: (a / total).astype(np.float32) for k, a in acc.items()}


def load(device: str = "cuda", checkpoint: str | os.PathLike | None = None, check_hash: bool = False):
    """Load the converted pretrained student encoder. Requires a2v2 (pinned commit) to be importable."""
    import torch
    from a2v2.workflows import InferenceRunner

    ckpt = Path(checkpoint or os.environ.get("HK_A2V_CHECKPOINT", CONVERTED_CHECKPOINT))
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} missing; run scripts/convert_animal2vec.py first")
    meta_path = ckpt.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    sha = meta.get("sha256")
    if check_hash or sha is None:
        sha = sha256_file(ckpt)
    runner = InferenceRunner(ckpt, device=torch.device(device))
    if not runner.is_pretrain:
        raise RuntimeError("refusing to use a fine-tuned animal2vec checkpoint (label-trained)")
    model = runner.model.eval()
    cfg = runner.config
    info = {
        "encoder": "animal2vec",
        "checkpoint": str(meta.get("source", RAW_CHECKPOINT)),
        "checkpoint_sha256": meta.get("source_sha256"),
        "converted_checkpoint": str(ckpt),
        "converted_sha256": sha,
        "a2v2_repo": A2V2_REPO,
        "a2v2_commit": meta.get("a2v2_commit", A2V2_COMMIT),
        "provenance": "clean (pretrained SSL only)",
        "pretraining_data": "MeerKAT 1068 h (in-domain for the meerkat dataset)",
        "sample_rate": SAMPLE_RATE,
        "dim": int(cfg.model.embed_dim),
        "num_layers": 24,
        "layers": "0=prenet input (conv feats + conv pos), 1-8=prenet blocks, 9-24=main blocks; residual stream",
        "pooling": "time-mean of block residual output over all frames (equal-length batches, no padding); clips "
                   f"longer than {CHUNK_S:g} s: {CHUNK_S:g} s chunks pooled separately, averaged weighted by length",
        "chunk_seconds": CHUNK_S,
        "preprocessing": f"mono, per-clip waveform layer-norm (a2v2 normalize_waveform), zero-pad to >= {MIN_SAMPLES}"
        " samples, no 10 s padding",
        "use_cls_token": bool(model.use_cls_token),
        "precision": "fp32 (TF32 off, deterministic cuDNN)",
    }
    return Animal2VecEncoder(model, device, info)
