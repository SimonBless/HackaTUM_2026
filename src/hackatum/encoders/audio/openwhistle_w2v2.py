"""OpenWhistle Wav2Vec2.0 (wav2vec 2.0 base pretrained from scratch on bottlenose dolphin whistle recordings),
44.1 kHz raw waveform, 12 x 768.

Weights: Hugging Face `dolphinteam/OpenWhistle-Wav2Vec2.0` (CC-BY-4.0), pinned to REVISION and read from the shared
Hugging Face cache by repo id (AGENTS.md D1). The repo holds the 400,000-update fairseq pretraining checkpoint
exported as `Wav2Vec2ForPreTraining`; only the backbone (`Wav2Vec2Model`) is loaded here, the quantiser and
projection heads are dropped. Pretraining data: `dolphinteam/OpenWhistle-Pretraining` (so embeddings of that dataset
are embeddings of the model's own training audio).

Input as the model card asks: mono 44.1 kHz, each waveform normalised to zero mean and unit variance (the
feature extractor's `do_normalize`), no attention mask. The model was trained without padding masks, so clips are
embedded in groups of equal length and never padded against each other (clips shorter than the convolutional
receptive field are zero-padded to it and only their own frames are averaged).

Keys: 0 = input to transformer block 1 (projected CNN features + positional embedding), 1..11 = output of block k,
12 = output of block 12 after the final layer norm (= `last_hidden_state`). Mean over frames (21.8 ms each).
"""

import numpy as np
import torch

from hackatum.encoders.audio._common import as_mono_f32, group_by_length, pad_to

REPO_ID = "dolphinteam/OpenWhistle-Wav2Vec2.0"
REVISION = "737962cf00605ddfa4618df9dcde8e4f1f5586e2"
SR = 44100
HOP = 960             # total stride of the seven conv layers (15 * 2**6)
MIN_SAMPLES = 2400    # receptive field of the conv stack is 1200 samples; two frames need 2160


class OpenWhistleEncoder:
    name = "openwhistle_w2v2"
    sample_rate = SR

    def __init__(self, device: str = "cuda", max_batch: int = 8):
        from huggingface_hub import snapshot_download
        from transformers import Wav2Vec2Model

        path = snapshot_download(REPO_ID, revision=REVISION, local_files_only=True)   # where the weights really are
        print(f"loaded {REPO_ID}@{REVISION} from {path}", flush=True)
        self.model = Wav2Vec2Model.from_pretrained(REPO_ID, revision=REVISION).eval().to(device)
        self.device, self.max_batch = device, max_batch
        cfg = self.model.config
        assert cfg.do_stable_layer_norm and cfg.feat_extract_norm == "group", "wrapper assumes the published config"
        self.num_layers = cfg.num_hidden_layers
        self.info = {
            "encoder": self.name, "hf_repo": REPO_ID, "revision": REVISION, "checkpoint": path,
            "backend": "transformers Wav2Vec2Model (backbone of the published Wav2Vec2ForPreTraining export)",
            "provenance": "self-supervised (wav2vec 2.0 on bottlenose dolphin whistles, OpenWhistle-Pretraining)",
            "sample_rate": SR, "num_layers": self.num_layers, "dim": cfg.hidden_size,
            "pooling": "mean over frames (21.8 ms) of each block output; layer 0 = input to block 1; "
                       "layer 12 after the final layer norm",
            "preprocessing": "waveform normalised to zero mean, unit variance per clip; equal-length groups, no padding",
        }

    @torch.inference_mode()
    def embed(self, waveforms: list[np.ndarray]) -> dict[int, np.ndarray]:
        waveforms = [as_mono_f32(w) for w in waveforms]
        out: dict[int, np.ndarray] = {}
        for idx in group_by_length(waveforms, self.max_batch):
            n = len(waveforms[idx[0]])
            x = np.stack([waveforms[i] for i in idx])
            x = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-7)   # Wav2Vec2FeatureExtractor
            x = torch.from_numpy(np.stack([pad_to(w, MIN_SAMPLES) for w in x])).to(self.device)
            hs = self.model(x, output_hidden_states=True).hidden_states
            t_sig = max(1, min(hs[0].shape[1], -(-n // HOP)))
            for k, h in enumerate(hs):
                pooled = h[:, :t_sig].mean(1)
                if k not in out:
                    out[k] = np.zeros((len(waveforms), pooled.shape[-1]), np.float32)
                out[k][idx] = pooled.float().cpu().numpy()
        return out


def load(device: str = "cuda") -> OpenWhistleEncoder:
    return OpenWhistleEncoder(device)
