"""Qwen3-8B text poolings exactly as in Schnaus et al. 2026 ("Shared Geometry as a Rosetta Stone"), with all layers.

Reference code (vendored, read-only): unpaired-rosetta/modalities/image_captions/{encoders.py: MeanPooling,
generative.py: GenerativePooling, embed.py: text_items}. What is the same and what differs:

paper_mean  = the paper's `qwen3-8b-mean`: the text as a user message in the chat template
            (add_generation_prompt=False, enable_thinking=True), mean over ALL tokens incl. the template tokens,
            left padding with position_ids = cumsum(mask) - 1 (padding positions set to 1), as in MeanPooling.
            Same as the paper. We additionally return every layer (the paper uses hidden_states[-1]).
paper_gen   = the paper's `qwen3-8b-gen` (generative token pooling, Wang et al. 2026): prompt
            "<PROMPT> {text}" as a user message, chat template with add_generation_prompt=True and
            enable_thinking=True, GREEDY decoding of at most 128 new tokens, then the mean of the hidden states at the
            positions that PRODUCE each generated token (the last prompt token and the generated tokens except the
            last one; the EOS-producing position counts), as the vLLM sampler hook in generative.py does.
            Differences, all documented in meta.json:
              * prompt: the paper's "Imagine what it would look like to see: {}" becomes
                "Imagine what it would sound like to hear: {}" (audio instead of images; same template otherwise);
              * HF transformers instead of vLLM: greedy generate, then ONE extra forward pass over prompt + generated
                tokens to read the hidden states of every layer at those positions (vLLM reads the last layer
                during decoding). Numerics differ at the bf16 level, the definition is the same;
              * repeats: the paper repeats each prompt 3 times and averages; with greedy decoding the repeats are
                identical up to batch numerics (docs/alignmen-methods-deep-research.md, Part A §2.8), so the
                default here is 1 repeat (configurable).

Layer convention as in hf_llm.py: index 0 = token embeddings, k = output of block k, the last index is after the
final RMSNorm (HF hidden_states[-1]) = the paper's embedding.
Weights: the pinned Hub snapshot of hf_llm.REGISTRY["qwen3-8b"] (Qwen/Qwen3-8B, the checkpoint the paper uses).
"""

from __future__ import annotations

import numpy as np

from hackatum.encoders.text import hf_llm

PAPER_IMAGE_PROMPT = "Imagine what it would look like to see: {}"  # the paper's prompt, for reference
AUDIO_PROMPT = "Imagine what it would sound like to hear: {}"
MAX_NEW_TOKENS = 128


class Qwen3PaperEncoder:
    def __init__(self, name: str = "qwen3-8b", device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = name
        self.repo = hf_llm.REGISTRY[name]["repo"]
        self.path = hf_llm.download(name)
        self.revision = self.path.name
        self.tok = AutoTokenizer.from_pretrained(self.path, padding_side="left")
        self.dtype_t = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(self.path, dtype=self.dtype_t, device_map=device).eval()
        self.device = self.model.get_input_embeddings().weight.device
        cfg = self.model.config.get_text_config()
        self.n_layers, self.dim = cfg.num_hidden_layers, cfg.hidden_size
        self.dtype = str(self.dtype_t).replace("torch.", "")
        self.model_class = type(self.model).__name__
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def _chat(self, contents: list[str], generation: bool) -> list[str]:
        return [self.tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False,
                                             add_generation_prompt=generation, enable_thinking=True)
                for c in contents]

    def _forward_all_layers(self, input_ids, mask):
        """Hidden states of every layer, positions as in the paper's MeanPooling."""
        positions = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)
        out = self.model(input_ids=input_ids, attention_mask=mask, position_ids=positions,
                         output_hidden_states=True, use_cache=False, logits_to_keep=1)
        if len(out.hidden_states) != self.n_layers + 1:
            raise RuntimeError(f"{len(out.hidden_states)} hidden states, expected {self.n_layers + 1}")
        return out.hidden_states

    # ------------------------------------------------------------------------------------------------ paper_mean
    def embed_mean(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """[n_layers + 1, n, d] float32: mean over all tokens of the chat-formatted text (paper's qwen3-8b-mean)."""
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                b = self.tok(self._chat(texts[i:i + batch_size], generation=False), return_tensors="pt",
                             padding=True).to(self.device)
                mask = b["attention_mask"]
                hs = self._forward_all_layers(b["input_ids"], mask)
                w = mask.unsqueeze(-1).float()
                out.append(torch.stack([(h.float() * w).sum(1) / w.sum(1).clamp(min=1) for h in hs]).cpu())
        return torch.cat(out, dim=1).numpy()

    # ------------------------------------------------------------------------------------------------- paper_gen
    def embed_gen(self, texts: list[str], batch_size: int = 32, prompt: str = AUDIO_PROMPT,
                  max_new_tokens: int = MAX_NEW_TOKENS, repeats: int = 1) -> tuple[np.ndarray, dict]:
        """[n_layers + 1, n, d] float32 (generative token pooling, greedy), plus generation statistics."""
        torch = self.torch
        lengths, examples = [], []
        total = None
        with torch.inference_mode():
            for _ in range(repeats):
                rep = []
                for i in range(0, len(texts), batch_size):
                    chunk = texts[i:i + batch_size]
                    b = self.tok(self._chat([prompt.format(t) for t in chunk], generation=True),
                                 return_tensors="pt", padding=True).to(self.device)
                    L = b["input_ids"].shape[1]
                    g = self.model.generate(**b, max_new_tokens=max_new_tokens, do_sample=False,
                                            temperature=None, top_p=None, top_k=None,
                                            pad_token_id=self.tok.pad_token_id)
                    new = g[:, L:]
                    is_eos = torch.zeros_like(new, dtype=torch.bool)
                    for e in self.eos:
                        is_eos |= new == e
                    valid = (is_eos.int().cumsum(1) - is_eos.int()) == 0  # tokens up to and incl. the first EOS
                    n_new = valid.sum(1)  # number of generated tokens = number of producing positions
                    # producing positions: L-1 (last prompt token) ... L-2+n_new; run prompt + all but the last
                    # generated token, with the generated padding/after-EOS tokens masked out
                    seq = g[:, :L + new.shape[1] - 1]
                    mask = torch.cat([b["attention_mask"], valid[:, :-1].long()], dim=1)
                    hs = self._forward_all_layers(seq, mask)
                    sel = torch.zeros(seq.shape, dtype=torch.float32, device=seq.device)
                    sel[:, L - 1:] = valid.float()  # position L-1+t produces generated token t
                    w = sel.unsqueeze(-1)
                    rep.append(torch.stack([(h.float() * w).sum(1) / w.sum(1).clamp(min=1) for h in hs]).cpu())
                    lengths += n_new.tolist()
                    if len(examples) < 3:
                        for j in range(min(3 - len(examples), len(chunk))):
                            examples.append({"text": chunk[j], "generation": self.tok.decode(
                                new[j][valid[j]], skip_special_tokens=False)})
                    del g, hs
                rep = torch.cat(rep, dim=1)
                total = rep if total is None else total + rep
        lengths = np.array(lengths)
        stats = {"generated_tokens": {"min": int(lengths.min()), "mean": float(lengths.mean()),
                                      "max": int(lengths.max()),
                                      "share_at_limit": float((lengths >= max_new_tokens).mean())},
                 "examples": examples}
        return (total / repeats).numpy(), stats


def load(name: str = "qwen3-8b", device: str = "cuda") -> Qwen3PaperEncoder:
    return Qwen3PaperEncoder(name, device=device)
