"""Qwen3-Embedding text encoders (plain document embeddings).

Follows the model card: left padding, last-token pooling (hidden state of the final <|endoftext|> token,
which the tokenizer appends), L2 normalisation. Documents get NO instruction prefix (the card only adds
"Instruct: ...\\nQuery:" to queries). Weights: ~/models/qwen3-embedding/Qwen3-Embedding-{0.6B,4B}
(downloaded from HF Qwen/...). The 8B model (~/models/qwen3/Qwen3-Embedding-8B) does not fit the
12 GB GPU in bf16, so `qwen3-emb-8b` loads it in 8-bit (bitsandbytes LLM.int8, bf16 activations).
"""

import json
from pathlib import Path

import numpy as np

from hackatum.paths import MODELS

SIZES = {
    "0.6b": MODELS / "qwen3-embedding" / "Qwen3-Embedding-0.6B",
    "4b": MODELS / "qwen3-embedding" / "Qwen3-Embedding-4B",
    "8b": MODELS / "qwen3" / "Qwen3-Embedding-8B",
}
QUANT = {"8b": "int8"}  # sizes that are loaded quantised on the GPU


class Qwen3Embedding:
    def __init__(self, path: Path, device: str = "cuda", batch_size: int = 16, max_length: int = 512,
                 quant: str = ""):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        if quant == "int8" and device.startswith("cuda"):
            from transformers import BitsAndBytesConfig
            self.model = AutoModel.from_pretrained(path, dtype=dtype, device_map=device,
                                                   quantization_config=BitsAndBytesConfig(load_in_8bit=True)).eval()
        else:
            quant = ""
            self.model = AutoModel.from_pretrained(path, dtype=dtype).to(device).eval()
        cfg = json.loads((Path(path) / "config.json").read_text())
        self.name = f"qwen3-emb-{Path(path).name.split('-')[-1].lower()}"
        self.info = {
            "encoder": self.name,
            "checkpoint": str(path),
            "hf_repo": f"Qwen/{Path(path).name}",
            "pooling": "last_token (left padding), L2-normalised",
            "instruction": "none (documents)",
            "dtype": str(dtype).replace("torch.", "") + (f" ({quant} weights)" if quant else ""),
            "dim": cfg["hidden_size"],
            "max_length": max_length,
        }

    def embed(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = self.tokenizer(texts[i:i + self.batch_size], padding=True, truncation=True,
                                       max_length=self.max_length, return_tensors="pt").to(self.device)
                h = self.model(**batch).last_hidden_state
                emb = h[:, -1]  # left padding -> last position is the last real token for every row
                emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
                out.append(emb.cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def load(device: str = "cuda", size: str = "4b", **kw) -> Qwen3Embedding:
    size = size.lower()
    return Qwen3Embedding(SIZES[size], device=device, **{"quant": QUANT.get(size, ""), **kw})
