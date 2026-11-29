"""Dog2vec (HuBERT-base pretrained on dog vocalisations, Interspeech 2025), 16 kHz raw waveform, 12 x 768.

Weights: Zenodo 15494042 `dog2vec_130k_9.pt`, a fairseq HuBERT pretraining checkpoint (task hubert_pretraining,
sample_rate 16000, normalize False, extractor_mode default = group norm, layer_norm_first False). Code reference:
github.com/fispresent/dog2vec `extract_feature.py` (raw waveform, layer_norm only if task.normalize, layer 9 used
there; we return every layer).

Loaded WITHOUT fairseq: the checkpoint is unpickled with stand-in classes for the pickled fairseq objects (only the
task Dictionary), and its state dict is mapped onto `torchaudio.models.wav2vec2_model` with torchaudio's own fairseq
key mapping (`import_fairseq._convert_state_dict`; drops mask_emb / final_proj / label_embs_concat). The wrapper and
pooling are those of AVES-bio (`aves_bio.AVESEncoder.embed`): mean over frames of every block, layer 0 = input to
block 1, equal-length groups without padding. Verified against fairseq 0.12.2 HubertModel.extract_features (env
hk-eat, CPU): per-layer frame means agree to <4e-7 relative error on 5 real clips.
"""

import pickle
import types

import torch

from hackatum.encoders.audio.aves_bio import AVESEncoder
from hackatum.paths import MODELS

CHECKPOINT = MODELS / "dog2vec" / "dog2vec_130k_9.pt"
SHA256 = "0133d99f2693e1eaa361139f3acd015ac14198451458218b76965f5114bb49a0"
URL = "https://zenodo.org/records/15494042 (dog2vec_130k_9.pt)"
SR = 16000

# torchaudio equivalent of the checkpoint's cfg.model (fairseq hubert base). Dropouts are inactive in eval mode;
# layer drop is set to 0 so no block is ever skipped.
CONFIG = dict(
    extractor_mode="group_norm",
    extractor_conv_layer_config=[(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2,
    extractor_conv_bias=False,
    encoder_embed_dim=768,
    encoder_projection_dropout=0.1,
    encoder_pos_conv_kernel=128,
    encoder_pos_conv_groups=16,
    encoder_num_layers=12,
    encoder_num_heads=12,
    encoder_attention_dropout=0.1,
    encoder_ff_interm_features=3072,
    encoder_ff_interm_dropout=0.0,
    encoder_dropout=0.1,
    encoder_layer_norm_first=False,
    encoder_layer_drop=0.0,
)


class _Stub:
    """Stand-in for pickled fairseq objects (task dictionaries); their state is kept but never used."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__["_state"] = state


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "fairseq":
            return type(name, (_Stub,), {})
        return super().find_class(module, name)


_pickle_no_fairseq = types.ModuleType("_pickle_no_fairseq")
_pickle_no_fairseq.__dict__.update({k: getattr(pickle, k) for k in dir(pickle) if not k.startswith("__")})
_pickle_no_fairseq.Unpickler = _Unpickler


def load_checkpoint(path=CHECKPOINT) -> dict:
    """The fairseq checkpoint dict (cfg, model state dict, ...) without needing fairseq installed."""
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_pickle_no_fairseq)


def build_model(path=CHECKPOINT):
    from torchaudio.models import wav2vec2_model
    from torchaudio.models.wav2vec2.utils.import_fairseq import _convert_state_dict

    ck = load_checkpoint(path)
    cfg_m, cfg_t = ck["cfg"]["model"], ck["cfg"]["task"]
    assert cfg_m["_name"] == "hubert" and cfg_m["extractor_mode"] == "default" and not cfg_m["layer_norm_first"]
    assert cfg_t["sample_rate"] == SR and not cfg_t["normalize"], "wrapper assumes 16 kHz, no waveform layer norm"
    sd = {k: v.float() for k, v in _convert_state_dict(ck["model"]).items() if k != "label_embs_concat"}
    model = wav2vec2_model(**CONFIG, aux_num_out=None)
    model.load_state_dict(sd, strict=True)
    return model, ck


class Dog2vecEncoder(AVESEncoder):
    name = "dog2vec"
    sample_rate = SR

    def __init__(self, device: str = "cuda", max_batch: int = 16):  # noqa: super().__init__ loads AVES files
        model, ck = build_model()
        self.model = model.eval().to(device)
        self.device = device
        self.max_batch = max_batch
        self.num_layers = CONFIG["encoder_num_layers"]
        self._l0 = None
        self.model.encoder.transformer.layers[0].register_forward_pre_hook(
            lambda m, args: setattr(self, "_l0", args[0])
        )
        self.info = {
            "encoder": self.name,
            "checkpoint": str(CHECKPOINT),
            "sha256": SHA256,
            "revision": URL,
            "code": "github.com/fispresent/dog2vec extract_feature.py (fairseq); loaded via torchaudio wav2vec2_model "
            "with torchaudio's fairseq key mapping",
            "provenance": "self-supervised (HuBERT on dog vocalisations)",
            "num_updates": ck["optimizer_history"][-1].get("num_updates"),
            "sample_rate": SR,
            "num_layers": self.num_layers,
            "dim": CONFIG["encoder_embed_dim"],
            "pooling": "mean over frames (20 ms) of each block output; layer 0 = input to block 1",
            "preprocessing": "raw waveform in [-1, 1], no normalisation (task.normalize=False); equal-length groups, "
            "no padding",
        }


def load(device: str = "cuda") -> Dog2vecEncoder:
    return Dog2vecEncoder(device)
