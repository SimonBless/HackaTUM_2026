"""Bird-MAE (Base / Large / Huge), ViT-MAE on a fixed 5 s, 512 x 128 mel spectrogram at 32 kHz.

Preprocessing re-implements the checkpoint's `feature_extractor.py` per clip (so results do not depend on the
batch: the HF extractor pads the spectrogram with the *batch* minimum):
  1. remove DC on the clip's real samples (Large's extractor does it, Base's skips it; pretraining did it),
  2. zero-pad / cut into 5 s windows (160,000 samples),
  3. kaldi fbank: 128 mel, 25/10 ms, hanning, htk_compat, no energy, dither 0 -> 498 frames,
  4. pad to 512 frames with the clip's own minimum, normalise (fbank + 7.2) / (2 * 4.43).

Pooling: `output_hidden_states` gives depth + 1 tensors [B, 257, D] (index 0 = patch + position embedding, the
rest = pre-final-norm block outputs). The CLS token is dropped; patch tokens are laid out [32 time x 8 freq]
and only the time patches that contain signal are averaged. Clips longer than 5 s are cut into consecutive
5 s windows (a trailing remainder < 1 s is dropped) and the signal patches of all windows are averaged together.
"""

import math
from pathlib import Path

import numpy as np
import torch

from hackatum.encoders.audio._common import as_mono_f32, kaldi_num_frames
from hackatum.paths import MODELS

SR = 32000
WINDOW = 5 * SR
TARGET_FRAMES = 512
T_PATCHES, F_PATCHES = 32, 8
MEAN, STD = -7.2, 4.43

VARIANTS = {
    "birdmae_base": dict(
        folder="Bird-MAE-Base",
        revision="hf:DBD-research-group/Bird-MAE-Base@6cc416d1a7",
        sha256="402103ecc81787ca6317ad78377fb38a912b3548f23a18f424d7a0dc31f754c5",
    ),
    "birdmae_large": dict(
        folder="Bird-MAE-Large",
        revision="hf:DBD-research-group/Bird-MAE-Large@38e413a068",
        sha256="2c4952e0ea1e9341c4edddc59d5155fcc75de64edce597ca1e509c8c318fc25d",
    ),
    # same feature extractor / preprocessor config as Large (checked 28 Nov); 32 x 1280, ~630 M params
    "birdmae_huge": dict(
        folder="Bird-MAE-Huge",
        root="birdmae-huge",
        revision="hf:DBD-research-group/Bird-MAE-Huge@61106f4d15",
        sha256="see models/MANIFEST.md",
    ),
}


def fbank_window(w: np.ndarray) -> torch.Tensor:
    """One <= 5 s window (DC already removed) -> normalised [512, 128] spectrogram."""
    from torchaudio.compliance.kaldi import fbank

    x = torch.zeros(WINDOW)
    x[: len(w)] = torch.from_numpy(w[:WINDOW])
    f = fbank(x[None], htk_compat=True, sample_frequency=SR, use_energy=False, window_type="hanning",
              num_mel_bins=128, dither=0.0, frame_shift=10)
    f = torch.nn.functional.pad(f, (0, 0, 0, TARGET_FRAMES - f.shape[0]), value=f.min().item())
    return (f - MEAN) / (STD * 2)


def signal_time_patches(n_samples: int) -> int:
    return min(T_PATCHES, max(1, math.ceil(kaldi_num_frames(max(n_samples, 800), SR) / 16)))


class BirdMAEEncoder:
    sample_rate = SR

    def __init__(self, name: str, device: str = "cuda", max_batch: int = 8):
        from transformers import AutoModel

        v = VARIANTS[name]
        self.name = name
        self.path = Path(MODELS / v.get("root", "birdmae") / v["folder"])
        model = AutoModel.from_pretrained(str(self.path), trust_remote_code=True, local_files_only=True)
        self.model = model.eval().to(device)
        self.device = device
        self.max_batch = max_batch
        self.num_layers = model.config.depth
        self.info = {
            "encoder": name,
            "checkpoint": str(self.path / "model.safetensors"),
            "sha256": v["sha256"],
            "revision": v["revision"],
            "provenance": "label-assisted",
            "sample_rate": SR,
            "num_layers": self.num_layers,
            "dim": model.config.embed_dim,
            "pooling": "mean over signal-carrying patch tokens (time patches with signal x 8 freq), CLS dropped; "
            "hidden_states[0] = patch+pos embedding; blocks are pre-final-norm",
            "preprocessing": "DC removal on real samples, 5 s windows zero-padded, kaldi fbank 128 mel hanning "
            "htk_compat, pad to 512 frames with per-clip min, (f+7.2)/(2*4.43); >5 s: windows pooled together",
        }

    @torch.inference_mode()
    def embed(self, waveforms: list[np.ndarray]) -> dict[int, np.ndarray]:
        # expand clips into 5 s windows: (clip index, spectrogram, number of signal time patches)
        items = []
        for i, w in enumerate(waveforms):
            w = as_mono_f32(w)
            w = w - w.mean() if len(w) else w
            for s in range(0, max(len(w), 1), WINDOW):
                seg = w[s : s + WINDOW]
                if s > 0 and len(seg) < SR:  # drop a trailing remainder < 1 s of a longer clip
                    continue
                items.append((i, seg, signal_time_patches(len(seg))))
        sums: dict[int, np.ndarray] = {}
        counts = np.zeros(len(waveforms), np.float64)
        for j in range(0, len(items), self.max_batch):
            chunk = items[j : j + self.max_batch]
            x = torch.stack([fbank_window(seg) for _, seg, _ in chunk])[:, None].to(self.device)
            hs = self.model(x, output_hidden_states=True, return_dict=True).hidden_states
            t_sig = torch.tensor([t for _, _, t in chunk], device=self.device)
            mask = (torch.arange(T_PATCHES, device=self.device)[None] < t_sig[:, None]).float()  # [B, 32]
            for k, h in enumerate(hs):
                p = h[:, 1:].reshape(h.shape[0], T_PATCHES, F_PATCHES, -1)
                s = (p * mask[:, :, None, None]).sum((1, 2)).double().cpu().numpy()  # [B, D]
                if k not in sums:
                    sums[k] = np.zeros((len(waveforms), s.shape[-1]), np.float64)
                for b, (i, _, _) in enumerate(chunk):
                    sums[k][i] += s[b]
            for i, _, t in chunk:
                counts[i] += t * F_PATCHES
        return {k: (v / counts[:, None]).astype(np.float32) for k, v in sums.items()}


def load(name: str, device: str = "cuda") -> BirdMAEEncoder:
    return BirdMAEEncoder(name, device)
