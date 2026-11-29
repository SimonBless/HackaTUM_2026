"""Dolph2Vec (dolphinteam, wav2vec2-base pretrained on bottlenose dolphin recordings "DolphinChat"), 44.1 kHz, 12 x 768.

HF checkpoint dolphinteam/model-dolph2vec_type-base_data-DolphinChat_version-v0 (architecture
"Wav2vec2ForPreTraining_randommask", a custom pretraining head); the backbone loads into transformers
`Wav2Vec2Model` (prefix `wav2vec2.`). Front end: conv kernels 30/3/3/3/3/2/2, strides 15/2/.../2 -> one frame per
960 samples (21.8 ms), group-norm feature extractor, stable layer norm.

Input: per-clip zero mean / unit variance (preprocessor `do_normalize`), no attention mask. Batching padded clips
would change the group-norm front end, so clips run in equal-length groups (as for AVES); clips shorter than the
receptive field (1200 samples) are zero-padded and only frames covering signal are pooled.
Layers: 0 = input to block 1 (HF hidden_states[0]), 1..12 = block outputs (12 = after the final layer norm).
Pooling: mean over frames.
"""

import numpy as np
import torch

from hackatum.encoders.audio._common import as_mono_f32, group_by_length, pad_to
from hackatum.paths import MODELS

PATH = MODELS / "dolph2vec" / "dolph2vec-base-DolphinChat-v0"
SR = 44100
HOP = 960
MIN_SAMPLES = 1200


class Dolph2VecEncoder:
    name = "dolph2vec"
    sample_rate = SR

    def __init__(self, device: str = "cuda", max_batch: int = 16):
        from transformers import Wav2Vec2Model

        model, loading = Wav2Vec2Model.from_pretrained(str(PATH), local_files_only=True, output_loading_info=True)
        missing = [k for k in loading["missing_keys"] if "masked_spec_embed" not in k]
        if missing:
            raise RuntimeError(f"dolph2vec: backbone keys missing from the checkpoint: {missing[:5]}")
        self.model = model.eval().to(device)
        self.device = device
        self.max_batch = max_batch
        self.num_layers = model.config.num_hidden_layers
        self.info = {
            "encoder": self.name,
            "checkpoint": str(PATH / "model.safetensors"),
            "revision": "hf:dolphinteam/model-dolph2vec_type-base_data-DolphinChat_version-v0@dee2787445",
            "provenance": "self-supervised (wav2vec2 on dolphin recordings, DolphinChat)",
            "sample_rate": SR,
            "num_layers": self.num_layers,
            "dim": model.config.hidden_size,
            "pooling": "mean over frames (21.8 ms) of each hidden state; layer 0 = input to block 1",
            "preprocessing": "per-clip zero mean / unit variance; equal-length groups, no padding",
        }

    @torch.inference_mode()
    def embed(self, waveforms: list[np.ndarray]) -> dict[int, np.ndarray]:
        waves = []
        for w in waveforms:
            w = as_mono_f32(w)
            w = (w - w.mean()) / np.sqrt(w.var() + 1e-7) if len(w) else w
            waves.append(w.astype(np.float32))
        out: dict[int, np.ndarray] = {}
        for idx in group_by_length(waves, self.max_batch):
            n = len(waves[idx[0]])
            x = torch.from_numpy(np.stack([pad_to(waves[i], MIN_SAMPLES) for i in idx])).to(self.device)
            hs = self.model(x, output_hidden_states=True, return_dict=True).hidden_states
            t_sig = max(1, min(hs[0].shape[1], -(-n // HOP)))
            for k, h in enumerate(hs):
                pooled = h[:, :t_sig].float().mean(1)
                if k not in out:
                    out[k] = np.zeros((len(waves), pooled.shape[-1]), np.float32)
                out[k][idx] = pooled.cpu().numpy()
        return out


def load(device: str = "cuda") -> Dolph2VecEncoder:
    return Dolph2VecEncoder(device)
