"""LLM-generated acoustic descriptions (text set `llm_v3`), stored in configs/descriptions_v3/<dataset>.yaml.

The generator (scripts/generate_llm_descriptions.py) prompts a local instruction LLM with the class name plus the
hand-written v1 / v2 descriptions as context and asks for many short descriptions of the SOUND only (pitch,
duration, tonality, modulation, rhythm, loudness), never naming the source. This module holds the pure parts
(prompt, parsing, filtering, dedupe, file format) so they can be tested without a GPU.

File format of configs/descriptions_v3/<dataset>.yaml:
    meta:  {model, quantization, prompt_system, prompt_user, seed, sampling, n_per_request, ...}
    texts: {raw class code: [text, ...]}
"""

import re

import yaml

from hackatum import text_sets

SYSTEM = ("You are an expert in bioacoustics and sound analysis. You describe how sounds are heard and how they "
          "look on a spectrogram, precisely and concisely.")
USER = """Sound class: "{prompt}".

Background notes about this sound class (for your reference only):
{notes}

Write {n} different short descriptions (8 to 25 words each) of what a recording of this sound class sounds like.
Rules:
- Describe acoustic properties only: pitch or frequency range, duration, tonal versus noisy, harmonics, frequency modulation (rising, falling, wavering), rhythm and repetition, loudness, onset and decay, timbre.
- Never name the sound source, the animal, the species or the call type, and do not use these words: {forbidden}, or any animal name.
- Do not describe behaviour, situation or habitat.
- Vary wording, focus and sentence structure; each description must stand alone.
Output exactly {n} lines, one description per line, no numbering, no extra text."""

STOP = {"and", "the", "with", "call", "calls", "sound", "sounds", "noise", "a", "an", "of", "at", "to", "when",
        "during", "left", "alone", "on", "without"}
# generic source words that never belong in an acoustic-only description
SOURCE_WORDS = ("dolphin", "whale", "seal", "walrus", "narwhal", "beluga", "orca", "porpoise", "otter", "dog",
                "puppy", "bird", "finch", "chick", "meerkat", "macaque", "monkey", "primate", "mammal", "animal",
                "species", "cetacean", "pinniped", "hydrophone")


def _stem(word: str) -> str:
    for suf in ("ing", "es", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    return word


def name_words(*names: str) -> list[str]:
    """Content words of the class name(s), in order (shown to the LLM as forbidden words)."""
    out = []
    for n in names:
        for t in re.findall(r"[a-z]+", n.lower()):
            if len(t) >= 3 and t not in STOP and t not in out:
                out.append(t)
    return out


def forbidden_stems(*names: str) -> list[str]:
    """Word stems that must not occur in a description: stems of the class-name words plus SOURCE_WORDS."""
    return sorted({_stem(t) for t in name_words(*names)} | {_stem(w) for w in SOURCE_WORDS})


def parse_lines(raw: str) -> list[str]:
    """Split LLM output into descriptions: strip numbering/bullets/quotes, keep one-sentence lines of 5-40 words."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    out = []
    for line in raw.splitlines():
        s = re.sub(r"^\s*(?:[-*•]|\d+[.)]|\(\d+\))\s*", "", line).strip().strip('"').strip("“”").strip()
        if 5 <= len(s.split()) <= 40 and not s.endswith(":"):
            if s[-1] not in ".!?":
                s += "."
            out.append(s[0].upper() + s[1:])
    return out


def is_clean(text: str, stems: list[str]) -> bool:
    low = text.lower()
    return not any(re.search(r"\b" + re.escape(s), low) for s in stems)


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def dedupe(texts: list[str], max_jaccard: float = 0.7) -> list[str]:
    """Drop exact (normalised) duplicates and near duplicates (token Jaccard > max_jaccard), keep order."""
    kept, sets = [], []
    for t in texts:
        toks = set(_norm(t).split())
        if not toks or any(len(toks & s) / len(toks | s) > max_jaccard for s in sets):
            continue
        kept.append(t)
        sets.append(toks)
    return kept


def class_context(dataset: str, code: str, configs=text_sets.CONFIGS) -> list[str]:
    """Hand-written v1 descriptions plus v2 acoustic texts (if any) of one class, used as LLM context."""
    notes = list(text_sets._yaml(configs / "descriptions" / f"{dataset}.yaml")[code])
    p = configs / "descriptions_v2" / f"{dataset}.yaml"
    if p.exists():
        notes += list((text_sets._yaml(p).get(code) or {}).get("acoustic", []))
    return [str(n).strip() for n in notes]


def user_prompt(prompt: str, notes: list[str], forbidden: list[str], n: int) -> str:
    return USER.format(prompt=prompt, notes="\n".join(f"- {x}" for x in notes), n=n,
                       forbidden=", ".join(forbidden))


def dump(meta: dict, texts: dict, header: str = "") -> str:
    body = yaml.safe_dump({"meta": meta, "texts": texts}, sort_keys=False, width=1000, allow_unicode=True)
    return header + body
