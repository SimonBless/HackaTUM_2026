"""Generate `llm_v3` acoustic descriptions with a local instruction LLM (default Qwen3-8B, 4-bit NF4).

    python -s -P scripts/generate_llm_descriptions.py --dataset esc50,zebra_finch,meerkat,watkins,animal_sounds

Per class: `--rounds` requests (different sampling seeds) of `--n` lines each; lines are parsed, filtered (no
class-name words or animal names, see hackatum.llm_descriptions), de-duplicated and capped at `--keep`.
Writes configs/descriptions_v3/<dataset>.yaml (meta + texts). animal_mix is not generated here: its v3 file is
pooled from the origins by scripts/make_animal_mix_configs.py.
"""

import argparse
import datetime
import sys
import time

from hackatum import llm_descriptions as L
from hackatum import text_sets
from hackatum.paths import MODELS

MODEL = MODELS / "qwen3" / "Qwen3-8B"
SPECIES_LEVEL_NAME_ONLY = {"esc50", "watkins"}  # prompt words there are acoustic verbs ("whistling"), not names


def load_model(path, quant):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    if quant == "nf4":
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    elif quant == "int8":
        q = BitsAndBytesConfig(load_in_8bit=True)
    else:
        q = None
    model = AutoModelForCausalLM.from_pretrained(path, quantization_config=q, dtype=torch.bfloat16,
                                                 device_map="cuda:0" if q else None).eval()
    return tok, model


def generate(tok, model, prompts, seed, sampling, max_new_tokens):
    import torch

    chats = [tok.apply_chat_template([{"role": "system", "content": L.SYSTEM}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for p in prompts]
    enc = tok(chats, return_tensors="pt", padding=True).to(model.device)
    torch.manual_seed(seed)
    with torch.inference_mode():
        out = model.generate(**enc, do_sample=True, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                             **sampling)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True), int(
        (out[:, enc["input_ids"].shape[1]:] != tok.pad_token_id).sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--quant", default="nf4", choices=["nf4", "int8", "none"])
    ap.add_argument("--n", type=int, default=15, help="lines requested per request")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--keep", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=700)
    ap.add_argument("--limit-classes", type=int, default=0, help="debug: only the first k classes")
    a = ap.parse_args(argv)
    import torch
    import transformers

    sampling = dict(temperature=0.8, top_p=0.9, top_k=40, repetition_penalty=1.05)
    t0 = time.time()
    tok, model = load_model(a.model, a.quant)
    print(f"loaded {a.model} ({a.quant}) in {time.time() - t0:.0f}s, "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    for ds in [d.strip() for d in a.dataset.split(",") if d.strip()]:
        _, classes = text_sets.class_names(ds)
        codes = list(classes)[: a.limit_classes or None]
        jobs = {}
        for code in codes:
            c = classes[code]
            names = (c["name"],) if ds in SPECIES_LEVEL_NAME_ONLY else (c["name"], c["prompt"])
            jobs[code] = dict(prompt=L.user_prompt(c["prompt"], L.class_context(ds, code), L.name_words(*names),
                                                   a.n),
                              stems=L.forbidden_stems(*names), raw=[])
        n_tok, t1 = 0, time.time()
        for r in range(a.rounds):
            for i in range(0, len(codes), a.batch):
                batch = codes[i:i + a.batch]
                outs, nt = generate(tok, model, [jobs[c]["prompt"] for c in batch], a.seed + 1000 * r + i,
                                    sampling, a.max_new_tokens)
                n_tok += nt
                for c, o in zip(batch, outs):
                    jobs[c]["raw"] += L.parse_lines(o)
            print(f"{ds} round {r}: {n_tok} tokens, {n_tok / (time.time() - t1):.0f} tok/s", flush=True)
        texts, stats = {}, []
        for code in codes:
            raw = jobs[code]["raw"]
            clean = [t for t in raw if L.is_clean(t, jobs[code]["stems"])]
            texts[code] = L.dedupe(clean)[: a.keep]
            stats.append((code, len(raw), len(clean), len(texts[code])))
        for s in stats:
            print(f"  {ds:14s} {s[0]:32s} raw={s[1]:3d} clean={s[2]:3d} kept={s[3]:3d}")
        meta = dict(model=str(a.model), quantization=a.quant, generator="scripts/generate_llm_descriptions.py",
                    transformers=transformers.__version__, torch=str(torch.__version__), seed=a.seed,
                    seeds="seed + 1000*round + batch_start (torch.manual_seed per batch)", sampling=sampling,
                    n_per_request=a.n, rounds=a.rounds, keep=a.keep, batch=a.batch,
                    max_new_tokens=a.max_new_tokens, enable_thinking=False,
                    filter="no class-name words (name; also prompt for call-type datasets) or animal/source words; "
                           "near-duplicates (token Jaccard > 0.7) dropped",
                    context="v1 descriptions + v2 acoustic texts of the class (if present)",
                    prompt_system=L.SYSTEM, prompt_user=L.USER,
                    generated=datetime.datetime.now().isoformat(timespec="seconds"),
                    tokens=n_tok, seconds=round(time.time() - t1))
        header = (f"# LLM-generated acoustic descriptions (text set `llm_v3`) for {ds}. GENERATED by\n"
                  f"# scripts/generate_llm_descriptions.py, do not edit by hand (re-run instead). `meta` records model,\n"
                  f"# prompt and sampling. Not reviewed line by line: treat as noisy paraphrases.\n")
        out = text_sets.CONFIGS / "descriptions_v3" / f"{ds}.yaml"
        out.parent.mkdir(exist_ok=True)
        out.write_text(L.dump(meta, texts, header))
        print(f"{ds}: {sum(map(len, texts.values()))} texts for {len(texts)} classes -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
