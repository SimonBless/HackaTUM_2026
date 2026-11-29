"""Qwen3 causal LM as a text encoder that returns ALL hidden layers (for configs/bag_of_words).

Two poolings, following Schnaus et al. 2026 (docs/alignmen-methods-deep-research.md, Part A):

mean  Mean over the tokens of the text. template=False (default, current runs): the bare text, no prompt, no chat
      template. template=True: text wrapped in the chat template as a user message, template tokens included in the
      mean (the paper's `qwen3-8b-mean`).
      Attention sink: from block 7 on, Qwen3 puts "massive activations" (~12k in a few dims, e.g. 2276, 233, 4081) on
      the FIRST token of any input. Averaged in, they dominate the pooled vector (norm ~ 1 / number of tokens), so
      layers 7-35 encoded token count, not meaning (first meerkat run, 2026-11-28). Fix (sink_prefix=True, default):
      one fixed token SINK_TOKEN is put in front of every text to absorb the sink and is left out of the mean.
gen   Generative token pooling (Wang et al. 2026): user message PROMPT + text, chat template with generation prompt
      and thinking on, sample up to `max_new_tokens`, then average the hidden states at the positions that PRODUCE
      each generated token (up to and including the one producing EOS). Repeated `repeats` times with seeds
      seed, seed+1, ... and averaged. The paper's prompt is "Imagine what it would look like to see:"; ours is about
      sound (our change).

Every layer is returned: index 0 = token embeddings, k = output of decoder block k. Note: HF applies the final
RMSNorm to the LAST hidden state only (hidden_states[-1] is post-norm, as in the paper's `hidden_states[-1]`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hackatum.paths import MODELS

CHECKPOINTS = {"qwen3-8b": MODELS / "qwen3" / "Qwen3-8B"}
GEN_PROMPT = "Imagine what it would sound like to hear:"
SINK_TOKEN = "<|endoftext|>"  # Qwen3 document separator; absorbs the attention sink, never pooled


class Qwen3LayerEncoder:
    def __init__(self, path: Path, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.path = Path(path)
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        # device_map streams each tensor straight to the GPU (no full copy in CPU RAM first)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map=device).eval()
        cfg = json.loads((self.path / "config.json").read_text())
        self.n_layers = cfg["num_hidden_layers"]
        self.dim = cfg["hidden_size"]
        self.dtype = str(dtype).replace("torch.", "")
        self.sink_id = self.tok.convert_tokens_to_ids(SINK_TOKEN)

    # ------------------------------------------------------------------ helpers
    def _chat(self, texts, generation: bool, prompt: str = "") -> list[str]:
        out = []
        for t in texts:
            content = f"{prompt} {t}" if prompt else t
            out.append(self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                    add_generation_prompt=generation, enable_thinking=True))
        return out

    def _batch(self, strings):
        b = self.tok(strings, padding=True, return_tensors="pt", add_special_tokens=False).to(self.device)
        pos = (b["attention_mask"].cumsum(-1) - 1).clamp(min=0)  # correct positions under left padding
        return b, pos

    # ------------------------------------------------------------------ poolings
    def embed_mean(self, texts: list[str], batch_size: int = 32, template: bool = False,
                   sink_prefix: bool = True) -> np.ndarray:
        """[n_layers + 1, n, d] float32. With sink_prefix, SINK_TOKEN goes first and is excluded from the mean."""
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                chunk = texts[i:i + batch_size]
                strings = self._chat(chunk, generation=False) if template else chunk
                ids = [self.tok(s, add_special_tokens=False)["input_ids"] for s in strings]
                n_pre = 1 if sink_prefix else 0
                ids = [[self.sink_id] * n_pre + x for x in ids]
                L = max(len(x) for x in ids)
                pad = self.tok.pad_token_id
                input_ids = torch.tensor([[pad] * (L - len(x)) + x for x in ids], device=self.device)
                attn = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in ids], device=self.device)
                pool = torch.tensor([[0] * (L - len(x) + n_pre) + [1] * (len(x) - n_pre) for x in ids],
                                    device=self.device)  # attended tokens minus the sink prefix
                pos = (attn.cumsum(-1) - 1).clamp(min=0)  # correct positions under left padding
                hs = self.model.model(input_ids=input_ids, attention_mask=attn, position_ids=pos,
                                      output_hidden_states=True).hidden_states
                m = pool.unsqueeze(-1).float()
                out.append(torch.stack([(h.float() * m).sum(1) / m.sum(1) for h in hs]).cpu())
        return torch.cat(out, dim=1).numpy()

    def embed_gen(self, texts: list[str], batch_size: int = 32, max_new_tokens: int = 128, repeats: int = 3,
                  seed: int = 0, prompt: str = GEN_PROMPT) -> tuple[np.ndarray, dict]:
        """[n_layers + 1, n, d] float32, plus stats on the generated lengths and a few example generations."""
        torch = self.torch
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        total = None
        lengths, examples = [], []
        with torch.inference_mode():
            for r in range(repeats):
                rep = []
                for i in range(0, len(texts), batch_size):
                    torch.manual_seed(seed + r)
                    b, _ = self._batch(self._chat(texts[i:i + batch_size], generation=True, prompt=prompt))
                    g = self.model.generate(**b, max_new_tokens=max_new_tokens, do_sample=True,
                                            output_hidden_states=True, return_dict_in_generate=True,
                                            pad_token_id=self.tok.pad_token_id)
                    new = g.sequences[:, b["input_ids"].shape[1]:]  # [B, T]
                    # token t is valid if no EOS occurred before it (the EOS-producing position counts)
                    is_eos = torch.zeros_like(new, dtype=torch.bool)
                    for e in eos:
                        is_eos |= new == e
                    valid = (is_eos.int().cumsum(1) - is_eos.int()) == 0  # [B, T]
                    T = new.shape[1]
                    # g.hidden_states[s][layer]: step 0 = full prompt, later steps = 1 position; last position
                    # of step s produces generated token s
                    acc = torch.stack([torch.stack([g.hidden_states[s][k][:, -1].float() for s in range(T)], 1)
                                       for k in range(self.n_layers + 1)])  # [L, B, T, d]
                    m = valid.unsqueeze(0).unsqueeze(-1).float()
                    rep.append(((acc * m).sum(2) / m.sum(2).clamp(min=1)).cpu())
                    lengths += valid.sum(1).tolist()
                    if r == 0 and len(examples) < 3:
                        for j in range(min(3 - len(examples), new.shape[0])):
                            examples.append({"text": texts[i + j],
                                             "generation": self.tok.decode(new[j][valid[j]], skip_special_tokens=False)})
                    del g, acc
                rep = torch.cat(rep, dim=1)
                total = rep if total is None else total + rep
        stats = {"generated_tokens": {"min": int(min(lengths)), "mean": float(np.mean(lengths)),
                                      "max": int(max(lengths)),
                                      "share_at_limit": float(np.mean(np.array(lengths) >= max_new_tokens))},
                 "examples": examples}
        return (total / repeats).numpy(), stats


def load(name: str = "qwen3-8b", device: str = "cuda") -> Qwen3LayerEncoder:
    return Qwen3LayerEncoder(CHECKPOINTS[name], device=device)
