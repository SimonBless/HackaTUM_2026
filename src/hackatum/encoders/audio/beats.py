"""BEATs iter3 (SSL only, not iter3+), 16 kHz, 12 x 768.

Official `BEATs.extract_features` returns only the last layer, so every block's residual output is captured with
forward hooks on `model.encoder.layers[i]` (out[0], T x B x C). Layer 0 = input of block 1 (patch embedding +
conv positions + layer norm), captured with a forward pre-hook.

Pooling: mean over all patch tokens (time x 8 frequency patches) of the clip's signal. Clips are run in groups
of equal length without padding (the official padding mask is wrong for the 2-D patch layout); clips shorter than
the 16-frame minimum (0.175 s) are zero-padded and only the time patches that contain signal are pooled.
"""

import math

import numpy as np
import torch

from hackatum.encoders.audio._common import as_mono_f32, group_by_length, kaldi_num_frames, pad_to
from hackatum.paths import MODELS

CHECKPOINT = MODELS / "beats" / "BEATs_iter3.pt"
SHA256 = "8d1b234032a9ccff353612dc6c20982346dc2968b205b79d97303eb5e77bfb34"  # models/MANIFEST.md
SR = 16000
MIN_SAMPLES = 400 + 15 * 160  # 16 fbank frames = one patch row
FREQ_PATCHES = 8  # 128 mel bins / 16


class BEATsEncoder:
    name = "beats"
    sample_rate = SR

    def __init__(self, device: str = "cuda", max_batch: int = 16):
        from hackatum.encoders.audio._beats.BEATs import BEATs, BEATsConfig

        ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        cfg = BEATsConfig(ck["cfg"])
        model = BEATs(cfg)
        model.load_state_dict(ck["model"])
        self.model = model.eval().to(device)
        self.device = device
        self.max_batch = max_batch
        self.num_layers = len(self.model.encoder.layers)
        self._h: dict[int, torch.Tensor] = {}
        layers = self.model.encoder.layers
        layers[0].register_forward_pre_hook(lambda m, args, kw: self._h.__setitem__(0, args[0]), with_kwargs=True)
        for i, blk in enumerate(layers):
            blk.register_forward_hook(lambda m, inp, out, k=i + 1: self._h.__setitem__(k, out[0]))
        self.info = {
            "encoder": self.name,
            "checkpoint": str(CHECKPOINT),
            "sha256": SHA256,
            "revision": "hf:lpepino/beats_ckpts@5b53b0404d (mirror of microsoft/unilm BEATs_iter3)",
            "code": "microsoft/unilm@31c5b904 beats/ (vendored in hackatum/encoders/audio/_beats)",
            "provenance": "label-assisted",
            "sample_rate": SR,
            "num_layers": self.num_layers,
            "dim": cfg.encoder_embed_dim,
            "pooling": "mean over signal patch tokens (time x freq) of each block's residual output; "
            "layer 0 = input to block 1",
            "preprocessing": "kaldi fbank 128 mel 25/10 ms on wav*2^15, (fbank-15.41663)/(2*6.55582); "
            "equal-length groups, no padding mask",
        }

    @torch.inference_mode()
    def embed(self, waveforms: list[np.ndarray]) -> dict[int, np.ndarray]:
        waveforms = [as_mono_f32(w) for w in waveforms]
        out: dict[int, np.ndarray] = {}
        for idx in group_by_length(waveforms, self.max_batch):
            n = len(waveforms[idx[0]])
            x = torch.from_numpy(np.stack([pad_to(waveforms[i], MIN_SAMPLES) for i in idx])).to(self.device)
            self._h.clear()
            # cuDNN picks a ~10 GB workspace for the grouped positional conv at some batch/length combinations
            # (measured: 1 s clips, batch 2-3); the native kernel is as fast here and uses <0.5 GB.
            with torch.backends.cudnn.flags(enabled=False):
                self.model.extract_features(x, padding_mask=None)
            t_total = kaldi_num_frames(x.shape[1], SR) // 16
            t_sig = min(t_total, max(1, math.ceil(kaldi_num_frames(max(n, 400), SR) / 16)))
            for k, h in self._h.items():
                h = h.transpose(0, 1)  # [B, T*8, D]
                pooled = h.reshape(h.shape[0], t_total, FREQ_PATCHES, -1)[:, :t_sig].mean((1, 2))
                if k not in out:
                    out[k] = np.zeros((len(waveforms), pooled.shape[-1]), np.float32)
                out[k][idx] = pooled.float().cpu().numpy()
        return out


def load(device: str = "cuda") -> BEATsEncoder:
    return BEATsEncoder(device)
