"""Text encoder registry.

Every encoder returned by `load(name, device)` has `name: str`, `info: dict` and
`embed(list[str]) -> np.ndarray[N, d]` (float32, L2-normalised).

| name                 | model                                                        | dim  |
|----------------------|--------------------------------------------------------------|------|
| qwen3-emb-0.6b       | Qwen3-Embedding-0.6B, last-token pooling                     | 1024 |
| qwen3-emb-4b         | Qwen3-Embedding-4B, last-token pooling                       | 2560 |
| qwen3-emb-8b         | Qwen3-Embedding-8B, last-token pooling, 8-bit weights        | 4096 |
| clap_htsat_unfused   | laion/clap-htsat-unfused text tower, projected               | 512  |
| larger_clap_general  | laion/larger_clap_general text tower, projected              | 512  |
| clap2_{xs,small,large} | laion/clap2-*-audioxl-s1B text tower, projected            | see info |
"""

from importlib import import_module

REGISTRY = {
    "qwen3-emb-0.6b": ("hackatum.encoders.text.qwen3", {"size": "0.6b"}),
    "qwen3-emb-4b": ("hackatum.encoders.text.qwen3", {"size": "4b"}),
    "qwen3-emb-8b": ("hackatum.encoders.text.qwen3", {"size": "8b"}),
    "clap_htsat_unfused": ("hackatum.encoders.text.clap", {"variant": "clap_htsat_unfused"}),
    "larger_clap_general": ("hackatum.encoders.text.clap", {"variant": "larger_clap_general"}),
    "clap2_xs": ("hackatum.encoders.text.clap", {"variant": "clap2_xs"}),
    "clap2_small": ("hackatum.encoders.text.clap", {"variant": "clap2_small"}),
    "clap2_large": ("hackatum.encoders.text.clap", {"variant": "clap2_large"}),
}


def load(name: str, device: str = "cuda", **kw):
    if name not in REGISTRY:
        raise KeyError(f"unknown text encoder {name!r}; known: {sorted(REGISTRY)}")
    module, args = REGISTRY[name]
    return import_module(module).load(device=device, **args, **kw)
