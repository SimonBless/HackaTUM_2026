"""EAT (fairseq, env hk-eat): ESP's esp-aves2-eat-all and our continued-pretraining checkpoint. 16 kHz, 12 x 768.

Names (make(name)):
  eat_all              ESP esp-aves2-eat-all (SSL only, AudioSet + bioacoustics), converted to fairseq
  eat_all_ft_meerkat   eat_all after EAT continued pretraining on unlabelled MeerKAT (docs/FINETUNE_EAT.md)

Preprocessing = official EAT feature extraction (external/EAT/feature_extract/feature_extract.py): DC removal,
Kaldi fbank (128 mel, 25 ms Hanning, 10 ms shift, htk_compat, no dither) on the float waveform, zero-padding of the
fbank, then (x - mean) / (2 * std) with eat-all's constants. Clips are padded only up to the next multiple of 16
frames (one patch row) instead of EAT's 1024, and run in groups of equal length.

Pooling (same rule as the other encoders): mean over the patch tokens (time x 8 frequency patches) of the time
patches that contain signal; the CLS token is excluded. Every block's residual output via forward hooks; layer 0 =
input to block 1 (patch embedding + fixed positions + context-encoder layer norm).
"""

import math
import os
from pathlib import Path

import numpy as np
import torch

from hackatum.encoders.audio._common import as_mono_f32, group_by_length, kaldi_num_frames
from hackatum.paths import MODELS

SR = 16000
PATCH = 16
FREQ_PATCHES = 8  # 128 mel bins / 16
NORM_MEAN, NORM_STD = -5.553, 4.606  # eat-all (ESP train_config.yaml and avex official config agree)
CHECKPOINTS = {
    "eat_all": MODELS / "eat" / "esp-aves2-eat-all" / "eat-all.fairseq.pt",
    "eat_all_ft_meerkat": MODELS / "eat" / "eat-all-ft-meerkat" / "checkpoint_last.pt",
}


class EATEncoder:
    sample_rate = SR

    def __init__(self, name: str, checkpoint: Path, device: str = "cuda", max_batch: int = 32,
                 norm_mean: float = NORM_MEAN, norm_std: float = NORM_STD):
        from hackatum.finetune.eat_fairseq import load_for_inference

        self.name = name
        self.device = device
        self.max_batch = max_batch
        self.norm_mean, self.norm_std = norm_mean, norm_std
        self.model, cfg = load_for_inference(checkpoint, device)
        self.num_layers = len(self.model.blocks)
        self._h: dict[int, torch.Tensor] = {}
        blocks = self.model.blocks
        blocks[0].register_forward_pre_hook(lambda m, args, kw: self._h.__setitem__(0, args[0]), with_kwargs=True)
        for i, blk in enumerate(blocks):
            blk.register_forward_hook(lambda m, inp, out, k=i + 1: self._h.__setitem__(k, out[0]))
        self.info = {
            "encoder": name,
            "checkpoint": str(checkpoint),
            "provenance": "label-assisted (AudioSet + bioacoustic corpora, SSL objective only)",
            "sample_rate": SR,
            "num_layers": self.num_layers,
            "dim": int(cfg.model.embed_dim),
            "pooling": "mean over signal patch tokens (time x freq), CLS excluded, of each block's residual output; "
            "layer 0 = input to block 1",
            "preprocessing": f"DC removal, kaldi fbank 128 mel 25/10 ms hanning htk_compat on float wav, zero-pad "
            f"to a multiple of 16 frames, (fbank-({norm_mean}))/(2*{norm_std}); equal-length groups",
        }

    def fbank(self, w: np.ndarray) -> torch.Tensor:
        import torchaudio

        x = torch.from_numpy(w).to(self.device)
        x = x - x.mean()
        mel = torchaudio.compliance.kaldi.fbank(x.unsqueeze(0), htk_compat=True, sample_frequency=SR,
                                                use_energy=False, window_type="hanning", num_mel_bins=128,
                                                dither=0.0, frame_shift=10)
        n = mel.shape[0]
        target = max(PATCH, math.ceil(n / PATCH) * PATCH)
        mel = torch.nn.functional.pad(mel, (0, 0, 0, target - n))
        return (mel - self.norm_mean) / (self.norm_std * 2)

    @torch.inference_mode()
    def embed(self, waveforms: list[np.ndarray]) -> dict[int, np.ndarray]:
        waveforms = [as_mono_f32(w) for w in waveforms]
        out: dict[int, np.ndarray] = {}
        for idx in group_by_length(waveforms, self.max_batch):
            n = len(waveforms[idx[0]])
            mels = torch.stack([self.fbank(waveforms[i]) for i in idx]).unsqueeze(1)  # [B, 1, T, 128]
            t_total = mels.shape[2] // PATCH
            t_sig = min(t_total, max(1, math.ceil(kaldi_num_frames(max(n, 400), SR) / PATCH)))
            self._h.clear()
            self.model.extract_features(mels, padding_mask=None, mask=False, remove_extra_tokens=False)
            for k, h in self._h.items():
                h = h[:, 1:]  # drop CLS
                pooled = h.reshape(h.shape[0], t_total, FREQ_PATCHES, -1)[:, :t_sig].mean((1, 2))
                if k not in out:
                    out[k] = np.zeros((len(waveforms), pooled.shape[-1]), np.float32)
                out[k][idx] = pooled.float().cpu().numpy()
        return out


def make(name: str, device: str = "cuda", checkpoint: str | os.PathLike | None = None) -> EATEncoder:
    if checkpoint is None:
        if name not in CHECKPOINTS:
            raise KeyError(f"unknown EAT encoder {name!r}; known: {sorted(CHECKPOINTS)}")
        checkpoint = CHECKPOINTS[name]
    return EATEncoder(name, Path(checkpoint), device)
