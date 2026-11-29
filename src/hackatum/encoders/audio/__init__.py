"""Audio encoder registry.

Every encoder module exposes ``load(device: str = "cuda") -> encoder`` where the encoder is duck-typed:

    encoder.name: str                 registry name, also the cache folder name
    encoder.sample_rate: int          rate the waveforms passed to embed() must have
    encoder.num_layers: int           number of transformer blocks
    encoder.info: dict                checkpoint path, sha256 or revision, provenance class, pooling, ...
    encoder.embed(waveforms: list[np.ndarray]) -> dict[int, np.ndarray]
        waveforms: mono float32 arrays at `sample_rate`, any lengths.
        returns {layer: [B, d] float32}, masked mean-pooled hidden states of EVERY block 1..num_layers,
        plus layer 0 (pre-transformer embedding) when the model exposes it. Raw vectors, not normalised.
        Extra keys are allowed (CLAP: num_layers + 1 = projected embedding); info["last_layer"] then says which
        key counts as "last".

Modules are imported lazily, so encoders whose dependencies live in another env (animal2vec: hk-a2v,
CLAP: hk-text) can be listed here without breaking `import hackatum.encoders.audio`. FACTORIES map several names to
one module with a ``make(name, device)`` factory; prefix entries route future ``clap_*`` / ``clap2_*`` names there.
"""

import importlib

REGISTRY: dict[str, str] = {
    "beats": "hackatum.encoders.audio.beats",
    "birdmae_large": "hackatum.encoders.audio.birdmae_large",
    "birdmae_base": "hackatum.encoders.audio.birdmae_base",
    "birdmae_huge": "hackatum.encoders.audio.birdmae_huge",
    "aves_bio": "hackatum.encoders.audio.aves_bio",
    "birdaves_large": "hackatum.encoders.audio.birdaves_large",
    "perch_v2": "hackatum.encoders.audio.perch_v2",  # env hk-perch (TensorFlow 2.20)
    "dolph2vec": "hackatum.encoders.audio.dolph2vec",
    "dog2vec": "hackatum.encoders.audio.dog2vec",  # fairseq HuBERT checkpoint mapped onto torchaudio (no fairseq needed)
    "aves2_sl_beats": "hackatum.encoders.audio.aves2_sl_beats",  # ESP AVES2 SL-BEATs backbone (CC-BY-NC-SA)
    "animal2vec": "hackatum.encoders.audio.animal2vec",  # env hk-a2v
    "openwhistle_w2v2": "hackatum.encoders.audio.openwhistle_w2v2",  # dolphin whistles wav2vec2 (HF cache, D1)
    "wham": "hackatum.encoders.audio.wham",  # sperm whale VampNet (Project CETI), env hk-wham
    "fake": "hackatum.encoders.audio.fake",  # numpy-only stand-in for tests / GPU-free pipeline runs
}
# name -> module exposing make(name, device). CLAP/CLAP2 audio towers are text-trained references (env hk-text).
FACTORIES: dict[str, str] = {
    n: "hackatum.encoders.audio.clap"
    for n in ("clap_htsat_unfused", "larger_clap_general", "clap2_xs", "clap2_small", "clap2_large", "biolingual")
}
# EAT (fairseq, env hk-eat): ESP eat-all and our continued-pretraining checkpoint (docs/FINETUNE_EAT.md)
FACTORIES.update({n: "hackatum.encoders.audio.eat" for n in ("eat_all", "eat_all_ft_meerkat")})
PREFIXES: dict[str, str] = {
    "clap2_": "hackatum.encoders.audio.clap",
    "clap_": "hackatum.encoders.audio.clap",
}


def module_path(name: str) -> str:
    if name in REGISTRY:
        return REGISTRY[name]
    if name in FACTORIES:
        return FACTORIES[name]
    for prefix, mod in PREFIXES.items():
        if name.startswith(prefix):
            return mod
    raise KeyError(f"unknown audio encoder {name!r}; known: {available()}")


def available() -> list[str]:
    return sorted(REGISTRY) + sorted(FACTORIES)


def load(name: str, device: str = "cuda"):
    mod = importlib.import_module(module_path(name))
    if hasattr(mod, "make"):
        return mod.make(name, device=device)
    return mod.load(device=device)
