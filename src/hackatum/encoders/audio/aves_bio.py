"""AVES-bio (HuBERT-base, torchaudio port by ESP), 16 kHz raw waveform, 12 x 768.

`wav2vec2_model.extract_features` returns all 12 block outputs. Layer 0 = input to block 1 (CNN features ->
projection -> conv positions -> layer norm), captured with a forward pre-hook. Pooling: mean over frames.
Batching zero-padded clips changes the output (group-norm front end), so clips run in equal-length groups;
clips shorter than 400 samples are zero-padded and only frames covering signal are pooled.
"""

import json

import numpy as np
import torch

from hackatum.encoders.audio._common import as_mono_f32, group_by_length, pad_to
from hackatum.paths import MODELS

BASE = MODELS / "aves" / "aves-base-bio.torchaudio"
SHA256 = "7a7dfaff2ea0b617cae1d82d7831e766be2a9ac00e37962a26f0a1b285be2530"  # models/MANIFEST.md
SR = 16000
MIN_SAMPLES = 400
HOP = 320


class AVESEncoder:
    name = "aves_bio"
    sample_rate = SR

    def __init__(self, device: str = "cuda", max_batch: int = 16, base=BASE, name: str = "aves_bio",
                 sha256: str = SHA256, revision: str = None):
        from torchaudio.models import wav2vec2_model

        BASE = base  # noqa: N806
        self.name = name
        cfg = json.loads(BASE.with_name(BASE.name + ".model_config.json").read_text())
        model = wav2vec2_model(**cfg, aux_num_out=None)
        model.load_state_dict(torch.load(BASE.with_name(BASE.name + ".pt"), map_location="cpu", weights_only=True))
        self.model = model.eval().to(device)
        self.device = device
        self.max_batch = max_batch
        self.num_layers = cfg["encoder_num_layers"]
        self._l0 = None
        self.model.encoder.transformer.layers[0].register_forward_pre_hook(
            lambda m, args: setattr(self, "_l0", args[0])
        )
        self.info = {
            "encoder": self.name,
            "checkpoint": str(BASE) + ".pt",
            "sha256": sha256,
            "revision": revision or "https://storage.googleapis.com/esp-public-files/ported_aves/aves-base-bio.torchaudio.pt",
            "provenance": "label-assisted",
            "sample_rate": SR,
            "num_layers": self.num_layers,
            "dim": cfg["encoder_embed_dim"],
            "pooling": "mean over frames (20 ms) of each block output; layer 0 = input to block 1",
            "preprocessing": "raw waveform in [-1, 1], no normalisation; equal-length groups, no padding",
        }

    @torch.inference_mode()
    def embed(self, waveforms: list[np.ndarray]) -> dict[int, np.ndarray]:
        waveforms = [as_mono_f32(w) for w in waveforms]
        out: dict[int, np.ndarray] = {}
        for idx in group_by_length(waveforms, self.max_batch):
            n = len(waveforms[idx[0]])
            x = torch.from_numpy(np.stack([pad_to(waveforms[i], MIN_SAMPLES) for i in idx])).to(self.device)
            # cuDNN picks a ~10 GB workspace for the grouped positional conv at some batch/length combinations
            # (measured: 1 s clips, batch 2-3); the native kernel is as fast here and uses <2 GB.
            with torch.backends.cudnn.flags(enabled=False):
                layers, _ = self.model.extract_features(x)
            hs = {0: self._l0, **{k + 1: h for k, h in enumerate(layers)}}
            t_sig = max(1, min(hs[1].shape[1], -(-n // HOP)))
            for k, h in hs.items():
                pooled = h[:, :t_sig].mean(1)
                if k not in out:
                    out[k] = np.zeros((len(waveforms), pooled.shape[-1]), np.float32)
                out[k][idx] = pooled.float().cpu().numpy()
        return out


def load(device: str = "cuda") -> AVESEncoder:
    return AVESEncoder(device)
