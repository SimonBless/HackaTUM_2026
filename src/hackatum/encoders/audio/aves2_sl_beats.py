"""ESP AVES2 sl-beats-all (BEATs fine-tuned with supervised labels on AnimalSpeak + AudioSet), 16 kHz, 12 x 768.

HF EarthSpeciesProject/esp-aves2-sl-beats-all (paper "What Matters for Bioacoustic Encoding", arXiv 2508.11845),
trained with ESP's `avex` library: BEATs backbone (from the AudioSet SSL checkpoint) + masked mean pooling + linear
multi-label head (12806 classes, BCE). The safetensors keys are `backbone.<official BEATs key>` plus
`classifier.{weight,bias}`; the backbone loads into our vendored Microsoft BEATs (`_beats/`) with the BEATs_iter3
architecture config after stripping the prefix, the head is dropped. avex's BEATs uses the same Kaldi fbank
preprocessing and default fbank mean/std (15.41663 / 6.55582) as the official code, and no waveform normalisation
(train_config: audio normalize false).

The wrapper, pooling and padding handling are those of `beats.BEATsEncoder.embed`: every block's residual output
via forward hooks, layer 0 = input to block 1, mean over the clip's signal patch tokens, equal-length groups.
"""

import torch

from hackatum.encoders.audio.beats import BEATsEncoder
from hackatum.paths import MODELS

BASE = MODELS / "aves2" / "esp-aves2-sl-beats-all"
CHECKPOINT = BASE / "esp-aves2-sl-beats-all.safetensors"
SR = 16000
PREFIX = "backbone."

# Architecture of BEATs_iter3 (the parent SSL checkpoint); matches the safetensors shapes (relative attention bias
# 320 buckets, gated rel-pos `grep_*`, 512-d patch embedding + projection) and equals avex's BEATsConfig defaults
# (max_distance 800, deep_norm, gru_rel_pos, layer_norm_first False). Dropouts are inactive in eval mode.
CFG = {
    "encoder_layers": 12, "encoder_embed_dim": 768, "encoder_ffn_embed_dim": 3072, "encoder_attention_heads": 12,
    "activation_fn": "gelu", "dropout": 0.1, "attention_dropout": 0.1, "activation_dropout": 0.0,
    "encoder_layerdrop": 0.0, "dropout_input": 0.0, "layer_norm_first": False, "conv_bias": False, "conv_pos": 128,
    "conv_pos_groups": 16, "relative_position_embedding": True, "num_buckets": 320, "max_distance": 800,
    "gru_rel_pos": True, "deep_norm": True, "input_patch_size": 16, "layer_wise_gradient_decay_ratio": 1.0,
    "embed_dim": 512, "finetuned_model": False,
}


def _sha256_from_sidecar() -> str:
    p = CHECKPOINT.with_name(CHECKPOINT.name + ".sha256")
    return p.read_text().split()[0] if p.exists() else "unknown"


def build_model():
    from safetensors.torch import load_file

    from hackatum.encoders.audio._beats.BEATs import BEATs, BEATsConfig

    sd = load_file(str(CHECKPOINT))
    head = sorted(k for k in sd if not k.startswith(PREFIX))
    if head != ["classifier.bias", "classifier.weight"]:
        raise ValueError(f"unexpected non-backbone keys in {CHECKPOINT.name}: {head}")
    backbone = {k[len(PREFIX):]: v.float() for k, v in sd.items() if k.startswith(PREFIX)}
    cfg = BEATsConfig(CFG)
    model = BEATs(cfg)
    model.load_state_dict(backbone, strict=True)
    return model, cfg, sd["classifier.weight"].shape[0]


class AVES2SLBEATsEncoder(BEATsEncoder):
    name = "aves2_sl_beats"
    sample_rate = SR

    def __init__(self, device: str = "cuda", max_batch: int = 16):  # noqa: super().__init__ loads BEATs_iter3
        model, cfg, n_classes = build_model()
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
            "sha256": _sha256_from_sidecar(),
            "revision": "hf:EarthSpeciesProject/esp-aves2-sl-beats-all",
            "code": "microsoft/unilm@31c5b904 beats/ (vendored in hackatum/encoders/audio/_beats); weights trained "
            "with earthspecies/avex",
            "license": "CC-BY-NC-SA-4.0",
            "provenance": "supervised (AnimalSpeak + AudioSet labels)",
            "classifier_head": f"dropped (linear 768 -> {n_classes})",
            "sample_rate": SR,
            "num_layers": self.num_layers,
            "dim": cfg.encoder_embed_dim,
            "pooling": "mean over signal patch tokens (time x freq) of each block's residual output; "
            "layer 0 = input to block 1",
            "preprocessing": "kaldi fbank 128 mel 25/10 ms on wav*2^15, (fbank-15.41663)/(2*6.55582); "
            "equal-length groups, no padding mask",
        }


def load(device: str = "cuda") -> AVES2SLBEATsEncoder:
    return AVES2SLBEATsEncoder(device)
