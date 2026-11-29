"""Perch 2.0 (Google, EfficientNet-B3, TF SavedModel from the Apache-2.0 HF mirror cgeorgiaw/Perch), env hk-perch.

Input: 5 s at 32 kHz (160,000 samples). Shorter clips are zero-padded to 5 s; longer clips are cut into consecutive
5 s windows (a trailing remainder < 1 s is dropped unless it is the only window) and the window embeddings are
averaged. Output: the official pooled 1536-d `embedding` only, stored as layer 1. Intermediate layers cannot be
read: the SavedModel is a jax2tf export (one XlaCallModule op). Provenance: supervised species classification (label-trained), so a comparison model.
"""

import numpy as np

from hackatum.encoders.audio._common import as_mono_f32
from hackatum.paths import MODELS

PATH = MODELS / "perch" / "perch_v2"
SR = 32000
WINDOW = 5 * SR


class PerchEncoder:
    name = "perch_v2"
    sample_rate = SR
    num_layers = 1

    def __init__(self, device: str = "cuda", max_batch: int = 32):
        import tensorflow as tf

        for gpu in tf.config.list_physical_devices("GPU"):  # do not grab the whole (shared) GPU
            tf.config.experimental.set_memory_growth(gpu, True)
        if not str(device).startswith("cuda"):
            tf.config.set_visible_devices([], "GPU")
        self.tf = tf
        self.model = tf.saved_model.load(str(PATH))
        self.fn = self.model.signatures["serving_default"]
        self.input_name = list(self.fn.structured_input_signature[1])[0]
        self.max_batch = max_batch
        self.info = {
            "encoder": self.name,
            "checkpoint": str(PATH),
            "revision": "hf:cgeorgiaw/Perch@c3c3c81697 (mirror of Kaggle google/bird-vocalization-classifier "
                        "perch_v2)",
            "provenance": "label-trained (species classification)",
            "sample_rate": SR,
            "num_layers": 1,
            "last_layer": 1,
            "dim": 1536,
            "pooling": "official pooled `embedding` output per 5 s window; windows of longer clips averaged",
            "preprocessing": "5 s windows at 32 kHz, zero-padded; trailing remainder < 1 s dropped",
            "framework": "tensorflow (SavedModel exported from JAX via jax2tf)",
            "layers_note": "only the final pooled embedding exists as layer 1: the SavedModel is a jax2tf export whose "
                           "whole network is a single XlaCallModule op, so intermediate activations are not exposed",
        }

    def embed(self, waveforms: list[np.ndarray]) -> dict[int, np.ndarray]:
        items = []
        for i, w in enumerate(waveforms):
            w = as_mono_f32(w)
            for s in range(0, max(len(w), 1), WINDOW):
                seg = w[s:s + WINDOW]
                if s > 0 and len(seg) < SR:
                    continue
                items.append((i, np.pad(seg, (0, WINDOW - len(seg)))))
        sums = np.zeros((len(waveforms), 1536), np.float64)
        counts = np.zeros(len(waveforms))
        for j in range(0, len(items), self.max_batch):
            chunk = items[j:j + self.max_batch]
            x = self.tf.constant(np.stack([s for _, s in chunk]).astype(np.float32))
            emb = self.fn(**{self.input_name: x})["embedding"].numpy()
            for b, (i, _) in enumerate(chunk):
                sums[i] += emb[b]
                counts[i] += 1
        return {1: (sums / counts[:, None]).astype(np.float32)}


def load(device: str = "cuda") -> PerchEncoder:
    return PerchEncoder(device)
