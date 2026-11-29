"""CLAP / CLAP2 text towers: projected, L2-normalised text embeddings (same space as the audio towers in
hackatum.encoders.audio.clap). CLAP v1 via transformers ClapModel, CLAP2 via open_clip (see audio/clap.py)."""

import numpy as np

from hackatum.encoders.audio.clap import NAMES


class HFClapText:
    def __init__(self, name, path, device="cuda", batch_size=64):
        import torch
        from transformers import AutoTokenizer, ClapModel

        self.torch, self.device, self.batch_size, self.name = torch, device, batch_size, name
        model = ClapModel.from_pretrained(path)
        self.model = model.eval().to(device)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.info = {"encoder": name, "checkpoint": str(path), "hf_repo": f"laion/{path.name}",
                     "backend": "transformers ClapModel.get_text_features", "pooling": "projected, L2-normalised",
                     "text_trained_with_audio": True}

    def embed(self, texts):
        torch, out = self.torch, []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                b = self.tok(texts[i:i + self.batch_size], padding=True, truncation=True, return_tensors="pt").to(self.device)
                out.append(self.model.get_text_features(**b).pooler_output.float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)


class OpenClipClap2Text:
    def __init__(self, name, path, device="cuda", batch_size=64):
        import open_clip
        import torch

        self.torch, self.device, self.batch_size, self.name = torch, device, batch_size, name
        self.model, _ = open_clip.create_model_from_pretrained(f"local-dir:{path}", device=device)
        self.model.eval()
        self.tok = open_clip.get_tokenizer(f"local-dir:{path}")
        self.info = {"encoder": name, "checkpoint": str(path / "open_clip_model.safetensors"),
                     "hf_repo": f"laion/{path.name}", "backend": f"open_clip {open_clip.__version__} encode_text",
                     "pooling": "projected, L2-normalised", "text_trained_with_audio": True}

    def embed(self, texts):
        torch, out = self.torch, []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                t = self.tok(texts[i:i + self.batch_size])
                t = {k: v.to(self.device) for k, v in t.items()} if isinstance(t, dict) else t.to(self.device)
                out.append(self.model.encode_text(t, normalize=True).float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def load(device="cuda", variant="clap_htsat_unfused", **kw):
    backend, path = NAMES[variant]
    cls = HFClapText if backend == "hf" else OpenClipClap2Text
    return cls(variant, path, device=device, **kw)
