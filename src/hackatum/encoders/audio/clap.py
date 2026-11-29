"""CLAP / CLAP2 audio towers (TEXT-TRAINED reference models, run in the `hk-text` env).

These were trained contrastively WITH text, so they are reference points only, never the headline
"unpaired" result.

Registry names (entry point: `make(name, device)` or `load(device, variant=name)`):

| name                | checkpoint (~/models/...)  | backend                    | sample rate | layers |
|---------------------|----------------------------------------------|----------------------------|-------------|--------|
| clap_htsat_unfused  | clap-htsat-unfused                           | transformers ClapModel     | 48 kHz      | 4 Swin stages |
| larger_clap_general | larger_clap_general                          | transformers ClapModel     | 48 kHz      | 4 Swin stages |
| clap2_xs            | clap2-xs-audioxl-s1B (open_clip weights)     | open_clip CLAP (NaFlexViT) | 32 kHz      | depth  |
| clap2_small         | clap2-small-audioxl-s1B                      | open_clip                  | 32 kHz      | 12     |
| clap2_large         | clap2-large-audioxl-s1B                      | open_clip                  | 32 kHz      | depth  |
| biolingual          | biolingual/BioLingual (AnimalSpeak CLAP)     | transformers ClapModel     | 48 kHz      | 4 Swin stages |

CLAP2 is loaded via open_clip (`open_clip_torch` 4.2.x, the model card's reference code): the HF-format
`Clap2Model` is only in an unmerged transformers PR (#50661) and not in any transformers release.

Encoder protocol (shared with the other audio encoders):
    enc.name, enc.sample_rate, enc.num_layers, enc.info
    enc.embed(list[np.ndarray mono float32 at enc.sample_rate]) -> dict[int, np.ndarray[B, d]]
Keys:
    CLAP (HTSAT):  0 = patch embedding, 1..4 = output of Swin stage k (after its patch-merging, as returned in
                   HF `hidden_states`), token mean; 5 = projected, L2-normalised audio embedding.
                   Input: HF ClapFeatureExtractor (10 s window; shorter clips are repeat-padded ("repeatpad"),
                   longer clips are cut to the FIRST 10 s here to stay deterministic instead of rand_trunc).
    CLAP2:         1..depth = output of transformer block k, mean over valid patch tokens (register token and
                   batch padding excluded); depth+1 = projected, L2-normalised audio embedding. Native length
                   (no crop/pad) up to `max_seconds` (default 30 s, CLAP2 training length); longer clips are split into
                   max_seconds chunks and the chunk embeddings averaged (weighted by length).
`info["final_key"]` holds the key of the projected embedding (= num_layers + 1).
"""

import json

import numpy as np

from hackatum.paths import MODELS

NAMES = {
    "clap_htsat_unfused": ("hf", MODELS / "clap-htsat-unfused"),
    "larger_clap_general": ("hf", MODELS / "larger_clap_general"),
    "clap2_xs": ("open_clip", MODELS / "clap2-xs-audioxl-s1B"),
    "clap2_small": ("open_clip", MODELS / "clap2-small-audioxl-s1B"),
    "clap2_large": ("open_clip", MODELS / "clap2-large-audioxl-s1B"),
    # BioLingual (Robinson et al. 2024): CLAP (HTS-AT + RoBERTa) trained on AnimalSpeak bioacoustic audio-caption pairs
    "biolingual": ("hf", MODELS / "biolingual" / "BioLingual"),
}
HF_REPOS = {"biolingual": "davidrrobinson/BioLingual@808bb50859"}


def masked_mean(h, mask):
    """Mean over the token axis of h [B, T, D]; mask [B, T] (True = valid) or None. Works for numpy/torch."""
    if mask is None:
        return h.mean(1)
    if isinstance(h, np.ndarray):
        m = mask[..., None].astype(h.dtype)
        return (h * m).sum(1) / np.maximum(m.sum(1), 1)
    m = mask[..., None].to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


class HFClapAudio:
    def __init__(self, name, path, device="cuda", batch_size=16):
        import torch
        from transformers import ClapFeatureExtractor, ClapModel

        self.torch, self.device, self.batch_size, self.name = torch, device, batch_size, name
        self.model = ClapModel.from_pretrained(path).to(device).eval()
        self.fe = ClapFeatureExtractor.from_pretrained(path)
        self.sample_rate = self.fe.sampling_rate
        self.max_samples = self.fe.nb_max_samples
        self.num_layers = len(self.model.config.audio_config.depths)
        cfg = json.loads((path / "config.json").read_text())
        self.info = {
            "encoder": name, "checkpoint": str(path), "hf_repo": HF_REPOS.get(name, f"laion/{path.name}"),
            "backend": "transformers ClapModel", "provenance": "text-trained (audio-caption contrastive)",
            "text_trained": True, "sample_rate": self.sample_rate, "num_layers": self.num_layers,
            "final_key": self.num_layers + 1, "last_layer": self.num_layers + 1,
            "pooling": "token mean per Swin stage output; key num_layers+1 = projected L2-normalised embedding",
            "preprocessing": "ClapFeatureExtractor, repeatpad to 10 s, longer clips cut to first 10 s",
            "enable_fusion": cfg["audio_config"].get("enable_fusion", False),
            "projection_dim": cfg.get("projection_dim"),
        }

    def embed(self, audios):
        torch = self.torch
        out: dict[int, list] = {}
        with torch.inference_mode():
            for i in range(0, len(audios), self.batch_size):
                batch = [np.asarray(a, np.float32)[: self.max_samples] for a in audios[i:i + self.batch_size]]
                feats = self.fe(batch, sampling_rate=self.sample_rate, return_tensors="pt")
                feats = {k: v.to(self.device) for k, v in feats.items()}
                res = self.model.get_audio_features(**feats, output_hidden_states=True)
                for k, h in enumerate(res.hidden_states):
                    if h.ndim == 4:  # [B, C, H, W] -> tokens
                        h = h.flatten(2).transpose(1, 2)
                    out.setdefault(k, []).append(h.float().mean(1).cpu().numpy())
                out.setdefault(self.num_layers + 1, []).append(res.pooler_output.float().cpu().numpy())
        return {k: np.concatenate(v) for k, v in out.items()}


class OpenClipClap2Audio:
    def __init__(self, name, path, device="cuda", batch_size=16, max_seconds=30.0):
        import open_clip
        import torch

        self.torch, self.device, self.batch_size, self.name = torch, device, batch_size, name
        self.model, factory = open_clip.create_model_from_pretrained(f"local-dir:{path}", device=device)
        self.model.eval()
        self.patchify = factory()
        self.sample_rate = int(self.patchify.target_sr)
        self.max_samples = int(max_seconds * self.sample_rate)
        self.vit = self.model.audio.encoder.vit
        self.num_layers = len(self.vit.blocks)
        self.n_prefix = int(self.vit.num_prefix_tokens)
        self._acts = {}
        for k, blk in enumerate(self.vit.blocks, start=1):
            blk.register_forward_hook(lambda mod, inp, outp, k=k: self._acts.__setitem__(k, outp))
        self.info = {
            "encoder": name, "checkpoint": str(path / "open_clip_model.safetensors"), "hf_repo": f"laion/{path.name}",
            "backend": f"open_clip {open_clip.__version__}", "text_trained": True, "sample_rate": self.sample_rate,
            "num_layers": self.num_layers, "final_key": self.num_layers + 1, "last_layer": self.num_layers + 1,
            "pooling": "mean over valid patch tokens per block (register/prefix tokens and padding excluded); "
                       "key num_layers+1 = projected L2-normalised embedding",
            "preprocessing": f"open_clip NaFlex log-mel patchify at native length; clips longer than {max_seconds} s "
                             f"are split into {max_seconds} s chunks (a trailing chunk < 1 s is dropped unless it is the "
                             "only one), embedded separately and averaged, weighted by chunk length; the projected "
                             "embedding is re-normalised after averaging",
            "chunk_seconds": max_seconds,
            "embed_dim": int(self.vit.embed_dim),
        }

    def embed(self, audios):
        """Clips up to max_seconds run at native length; longer clips are split into max_seconds chunks whose
        embeddings are averaged (weighted by chunk length). CLAP2 was trained on clips of up to 30 s."""
        torch = self.torch
        from torch.nn.utils.rnn import pad_sequence

        chunks, owner, weight = [], [], []
        for i, a in enumerate(audios):
            a = np.asarray(a, np.float32)
            for s in range(0, max(len(a), 1), self.max_samples):
                seg = a[s:s + self.max_samples]
                if s > 0 and len(seg) < self.sample_rate:  # drop a trailing remainder < 1 s of a longer clip
                    continue
                chunks.append(seg)
                owner.append(i)
                weight.append(max(len(seg), 1))
        per_chunk: dict[int, list] = {}
        with torch.inference_mode():
            for j in range(0, len(chunks), self.batch_size):
                items = [self.patchify((torch.from_numpy(c)[None], self.sample_rate))
                         for c in chunks[j:j + self.batch_size]]
                batch = {k: pad_sequence([x[k] for x in items], batch_first=True).to(self.device) for k in items[0]}
                self._acts.clear()
                final = self.model.encode_audio(batch, normalize=True)
                valid = batch["patch_valid"].bool()
                for k in range(1, self.num_layers + 1):
                    h = self._acts[k][:, self.n_prefix:]
                    per_chunk.setdefault(k, []).append(masked_mean(h.float(), valid).cpu().numpy())
                per_chunk.setdefault(self.num_layers + 1, []).append(final.float().cpu().numpy())
        owner, weight = np.array(owner), np.array(weight, np.float64)
        out = {}
        for k, parts in per_chunk.items():
            x = np.concatenate(parts).astype(np.float64)
            acc = np.zeros((len(audios), x.shape[1]))
            np.add.at(acc, owner, x * weight[:, None])
            acc /= np.bincount(owner, weights=weight, minlength=len(audios))[:, None]
            if k == self.num_layers + 1:
                acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12
            out[k] = acc.astype(np.float32)
        return out


def make(name: str, device: str = "cuda", **kw):
    if name not in NAMES:
        raise KeyError(f"unknown CLAP encoder {name!r}; known: {sorted(NAMES)}")
    backend, path = NAMES[name]
    cls = HFClapAudio if backend == "hf" else OpenClipClap2Audio
    return cls(name, path, device=device, **kw)


def load(device: str = "cuda", variant: str = "clap_htsat_unfused", **kw):
    return make(variant, device=device, **kw)
