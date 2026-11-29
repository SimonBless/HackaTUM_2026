"""The paper's two sentence encoders (Schnaus et al. 2026, App. B), reimplemented in plain transformers.

The paper loads them with sentence-transformers (unpaired-rosetta/modalities/image_captions/encoders.py:
SentenceEncoder, no prompt). Same definitions here, without the sentence-transformers dependency:

mpnet               sentence-transformers/all-mpnet-base-v2: mean over the attention-masked token states of the last
                    layer, max_seq_length 384 (its sentence_bert_config.json), L2-normalised. 768-d.
qwen3-embedding-8b  Qwen/Qwen3-Embedding-8B: last-token pooling (the tokenizer appends <|endoftext|>), left padding,
                    max length 8192, L2-normalised, NO instruction (documents), bf16. 4096-d. Local weights
                    ~/models/qwen3/Qwen3-Embedding-8B (revision in ~/models/MANIFEST.md).

Only the final embedding is returned, as a single "layer": shape [1, n, d] (stored as layer_00).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hackatum.paths import MODELS

SPECS = {
    "mpnet": {"repo": "sentence-transformers/all-mpnet-base-v2",
              "revision": "e8c3b32edf5434bc2275fc9bab85f82640a19130", "pooling": "mean", "max_length": 384,
              "padding_side": "right"},
    "qwen3-embedding-8b": {"repo": "Qwen/Qwen3-Embedding-8B", "local": MODELS / "qwen3" / "Qwen3-Embedding-8B",
                           "pooling": "last_token", "max_length": 8192, "padding_side": "left"},
}


class SentenceEncoder:
    def __init__(self, name: str, device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch, self.name = torch, name
        spec = SPECS[name]
        self.spec, self.repo = spec, spec["repo"]
        if "local" in spec:
            self.path = Path(spec["local"])
            self.revision = _manifest_revision(self.path)
        else:
            from huggingface_hub import snapshot_download
            self.path = Path(snapshot_download(spec["repo"], revision=spec["revision"],
                                               allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"]))
            self.revision = self.path.name
        self.tok = AutoTokenizer.from_pretrained(self.path, padding_side=spec["padding_side"])
        dtype = torch.bfloat16 if (device.startswith("cuda") and name != "mpnet") else torch.float32
        self.dtype = str(dtype).replace("torch.", "")
        self.model = AutoModel.from_pretrained(self.path, dtype=dtype).to(device).eval()
        self.device = device
        self.model_class = type(self.model).__name__
        self.n_layers, self.dim = 0, self.model.config.hidden_size

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                b = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                             max_length=self.spec["max_length"], return_tensors="pt").to(self.device)
                h = self.model(**b).last_hidden_state.float()
                m = b["attention_mask"]
                if self.spec["pooling"] == "mean":
                    e = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
                else:  # last token; with left padding it is the final position
                    assert self.tok.padding_side == "left"
                    e = h[:, -1]
                out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
        return torch.cat(out)[None].numpy()


def _manifest_revision(path: Path) -> str:
    rel = f"{path.relative_to(MODELS)}/config.json"
    for line in (MODELS / "MANIFEST.md").read_text().splitlines():
        if f"`{rel}`" in line:
            return line.split("|")[2].strip()
    return ""


def load(name: str, device: str = "cuda") -> SentenceEncoder:
    return SentenceEncoder(name, device=device)
