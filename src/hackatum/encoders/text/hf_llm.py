"""Hugging Face causal LMs as text encoders that return ALL hidden layers (for configs/bag_of_words).

Generalises qwen3_llm.py (mean pooling only) to any AutoModelForCausalLM loaded straight from the Hub:

- Weights come from the Hub (`snapshot_download`) into HF_HOME at a pinned commit (REGISTRY[...]["revision"]); the
  commit SHA goes into meta.json. On compute nodes without internet set HF_HUB_OFFLINE=1 after the download.
- Mean over the tokens of the bare text: no prompt, no chat template.
- Attention sink: decoder LMs put "massive activations" on the FIRST token of any input (qwen3_llm.py, first meerkat
  run 2026-11-28: averaged in, they made layers 7-35 encode token count). One sink token goes in front of every text
  and is left out of the mean: the tokenizer's BOS token (Gemma `<bos>`, LLaMA `<s>`), else `<|endoftext|>` (Qwen3,
  which has no BOS), else EOS (same token as qwen3_llm.py, so Qwen3-8B keeps its earlier pooling).
- Right padding, default position_ids: with causal attention a real token never attends to the padding that comes
  after it, so no position correction is needed and it works for every architecture (qwen3_llm.py used left padding
  with corrected position_ids instead; same result for real tokens).
- `device_map="auto"` spreads big models (Qwen3-32B, Gemma-3-27B) over all visible GPUs.

Every layer is returned: index 0 = token embeddings (Gemma: already scaled by sqrt(d)), k = output of decoder block k.
HF puts the final norm on the LAST hidden state only; `final_norm_check` verifies that for each model by comparing
lm_head(hidden_states[-1]) with the model's own logits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# key -> Hub repo and pinned commit (resolved from main on 2026-11-28; None = resolve the current main)
REGISTRY = {
    "qwen3-8b": {"repo": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"},
    "qwen3-32b": {"repo": "Qwen/Qwen3-32B", "revision": "9216db5781bf21249d130ec9da846c4624c16137"},
    "gemma3-27b": {"repo": "google/gemma-3-27b-pt", "revision": "9fe3c4ebc93fbadb14913801536d022054ef11cc"},  # gated: accept the licence on the Hub
    "llama-13b": {"repo": "huggyllama/llama-13b", "revision": "bf57045473f207bb1de1ed035ace226f4d9f9bba"},
}
QWEN_SINK = "<|endoftext|>"
ALLOW = ["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "tokenizer*", "*.jinja"]


def download(name: str) -> Path:
    """Local snapshot folder (…/snapshots/<sha>) of REGISTRY[name], downloading what is missing (safetensors only)."""
    from huggingface_hub import snapshot_download

    spec = REGISTRY[name]
    return Path(snapshot_download(spec["repo"], revision=spec["revision"], allow_patterns=ALLOW))


def pick_sink(tok) -> tuple[str, int]:
    """BOS if the tokenizer has one, else <|endoftext|> (Qwen3), else EOS; must be a real vocabulary entry."""
    for t in (tok.bos_token, QWEN_SINK, tok.eos_token):
        if t is None:
            continue
        i = tok.convert_tokens_to_ids(t)
        if i is not None and (i != tok.unk_token_id or t == tok.unk_token):
            return t, i
    raise ValueError(f"{tok.name_or_path}: no BOS, {QWEN_SINK} or EOS token to use as attention sink")


class HFLayerEncoder:
    def __init__(self, name: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = name
        self.repo = REGISTRY[name]["repo"]
        self.path = download(name)
        self.revision = self.path.name  # snapshot folder name = commit SHA
        self.tok = AutoTokenizer.from_pretrained(self.path)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        device_map = "auto" if device == "cuda" else device
        self.model = AutoModelForCausalLM.from_pretrained(self.path, dtype=dtype, device_map=device_map).eval()
        self.input_device = self.model.get_input_embeddings().weight.device
        cfg = self.model.config.get_text_config()
        self.n_layers = cfg.num_hidden_layers
        self.dim = cfg.hidden_size
        self.softcap = getattr(cfg, "final_logit_softcapping", None)
        self.dtype = str(dtype).replace("torch.", "")
        self.model_class = type(self.model).__name__
        self.sink_token, self.sink_id = pick_sink(self.tok)
        # pad id is never attended to or pooled; any valid id works
        self.pad_id = next(i for i in (self.tok.pad_token_id, self.tok.eos_token_id, 0) if i is not None)
        self.gpus = sorted({str(p.device) for p in self.model.parameters()})

    def _ids(self, texts: list[str]):
        torch = self.torch
        ids = [[self.sink_id] + self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        L = max(len(x) for x in ids)
        input_ids = torch.tensor([x + [self.pad_id] * (L - len(x)) for x in ids], device=self.input_device)
        attn = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids], device=self.input_device)
        pool = attn.clone()
        pool[:, 0] = 0  # the sink token is attended to but never pooled
        return input_ids, attn, pool

    def embed_mean(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """[n_layers + 1, n, d] float32: mean over the text tokens (sink excluded) of every hidden state."""
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                input_ids, attn, pool = self._ids(texts[i:i + batch_size])
                hs = self.model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True,
                                logits_to_keep=1).hidden_states
                if len(hs) != self.n_layers + 1:
                    raise RuntimeError(f"{self.name}: {len(hs)} hidden states, expected {self.n_layers + 1}")
                layers = []
                for h in hs:
                    m = pool.to(h.device).unsqueeze(-1).float()
                    layers.append(((h.float() * m).sum(1) / m.sum(1)).cpu())
                out.append(torch.stack(layers))
        return torch.cat(out, dim=1).numpy()

    def final_norm_check(self, text: str) -> dict:
        """hidden_states[-1] must be post-final-norm: lm_head(hs[-1]) has to reproduce the model's logits."""
        torch = self.torch
        with torch.inference_mode():
            input_ids, attn, _ = self._ids([text])
            o = self.model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True)
            head = self.model.get_output_embeddings()
            logits = head(o.hidden_states[-1].to(head.weight.device)).float()
            if self.softcap:
                logits = torch.tanh(logits / self.softcap) * self.softcap
            ref = o.logits.float().to(logits.device)
            err = float((logits - ref).abs().max() / ref.abs().max())
        return {"last_layer_is_post_norm": err < 1e-2, "last_layer_logit_rel_err": round(err, 6)}


def load(name: str, device: str = "cuda") -> HFLayerEncoder:
    return HFLayerEncoder(name, device=device)

