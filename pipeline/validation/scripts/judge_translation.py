#!/usr/bin/env python
"""Let a language model judge the translations written by ``translate.py`` (AGENTS.md V2). Workstation, needs internet.

    $PY -I pipeline/validation/scripts/judge_translation.py --projection <name> --benchmark <name> --window 10s \
        --subject "a group of free-ranging common dolphins (underwater, one minute)" [--dry-run]

For every distinct translated sentence the judge gets the sentence and the benchmark's classes (in an order fixed by
the sentence) and rates, from 0 to 10, how close the sentence is to each class. It is never given a label, a
recording key, or which map made the sentence, so the same call serves the fitted maps and the random controls.
The scores are then compared with the labels here (``translation.judged_metrics``): closeness to the recording's
own class, to the other classes, their difference, and how often the own class scores highest.

The key is read from ``$OPENAI_API_KEY`` or the file ``$HK_OPENAI_KEY_FILE`` (default ``~/.config/hackatum/openai_key``,
mode 600). It is never written anywhere. What leaves this machine: the translated words and the class names.

    <HK_VALIDATION>/<projection>/_translation/<benchmark>.<window>/
        judgements.jsonl        one line per call (also the cache: a sentence is judged once per model)
        judge_recordings.csv    one row per map, decoding and recording: sentence, label, the score of every class
        judge_summary.json      the metrics per map, and seeds against controls
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

STAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_DIR))

from validation_pipeline import translation  # noqa: E402

API = "https://api.openai.com/v1/chat/completions"
KEY_FILE = Path(os.environ.get("HK_OPENAI_KEY_FILE", Path.home() / ".config/hackatum/openai_key"))


def read_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key and KEY_FILE.is_file():
        if KEY_FILE.stat().st_mode & 0o077:
            raise SystemExit(f"{KEY_FILE} is readable by others: chmod 600 it")
        key = KEY_FILE.read_text().strip()
    if not key:
        raise SystemExit(f"no OpenAI key: set OPENAI_API_KEY or write it to {KEY_FILE} (chmod 600)")
    return key


PLAIN = set()   # models that refused temperature / seed (they fix their own sampling): not sent again


def ask(key: str, model: str, system: str, user: str, tries: int = 6) -> dict:
    """One chat completion that must answer with JSON. Retries rate limits and server errors."""
    body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"}}
    plain = model in PLAIN
    if not plain:
        body.update(temperature=0, seed=0)
    request = urllib.request.Request(API, data=json.dumps(body).encode(), method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            text = error.read().decode(errors="replace")
            if error.code == 400 and not plain and ("temperature" in text or "seed" in text):
                PLAIN.add(model)
                return ask(key, model, system, user, tries=tries)
            if error.code in (429, 500, 502, 503, 504) and attempt + 1 < tries:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            raise SystemExit(f"OpenAI answered HTTP {error.code}: {text[:400]}") from None
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt + 1 < tries:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            raise SystemExit(f"OpenAI not reachable: {error}") from None
    raise SystemExit("OpenAI: gave up")


def unit_text(rule: dict) -> str:
    length, hop = rule.get("length_s"), rule.get("hop_s")
    if length is None:
        return "one word for the whole recording"
    step = "" if hop in (None, length) else f", taken every {hop:g} seconds"
    return f"one word for every {length:g}-second window{step}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--projection", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--window", required=True)
    parser.add_argument("--subject", required=True, help='what was recorded, without the label, e.g. "a group of '
                        'free-ranging common dolphins (underwater, one minute)"')
    parser.add_argument("--model", default=os.environ.get("HK_JUDGE_MODEL", "gpt-4o-mini"))
    parser.add_argument("--decodings", default="nearest,centred")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shuffles", type=int, default=2000, help="label shuffles for the p-values")
    parser.add_argument("--dry-run", action="store_true", help="show the prompts and how many calls; no key, no call")
    args = parser.parse_args(argv)
    os.umask(0o002)

    out = translation.output_dir(args.projection, args.benchmark, args.window)
    if not (out / "translation.json").is_file():
        raise SystemExit(f"{out}: no translation yet, run translate.py first")
    meta = json.loads((out / "translation.json").read_text())
    classes = list(meta["classes"])
    table = pd.read_parquet(out / "translations.parquet")
    table = table[table["decoding"].isin(args.decodings.split(",")) & table["label"].notna()].reset_index(drop=True)
    per_window = unit_text(meta["window_rule"])

    prompts = {}   # prompt id -> (sentence, system, user)
    ids = []
    for text in table["sentence"]:
        system, user = translation.build_prompt(text, classes, args.subject, per_window)
        pid = translation.prompt_id(args.model, system, user)
        prompts[pid] = (text, system, user)
        ids.append(pid)
    table["prompt_id"] = ids

    cache_file = out / "judgements.jsonl"
    cache = {}
    if cache_file.is_file():
        for line in cache_file.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                cache[record["id"]] = record
    todo = [pid for pid in prompts if pid not in cache]
    print(f"{len(table)} translations ({table['map'].nunique()} maps x {table['decoding'].nunique()} decodings x "
          f"{table['key'].nunique()} recordings), {len(prompts)} distinct sentences, {len(todo)} to judge with {args.model}")
    if args.dry_run:
        for pid in list(prompts)[:2]:
            print("\n--- system ---\n" + prompts[pid][1] + "\n--- user ---\n" + prompts[pid][2])
        words = sum(len((s + u).split()) for _, s, u in prompts.values())
        print(f"\nabout {int(words * 1.4 / max(1, len(prompts)))} input tokens per call, {len(todo)} calls")
        return 0

    if todo:
        key = read_key()

        def judge(pid: str) -> dict:
            text, system, user = prompts[pid]
            last = None
            for _ in range(3):   # an answer that is not the JSON asked for is asked again
                reply = ask(key, args.model, system, user)
                content = reply["choices"][0]["message"]["content"] or ""
                try:
                    scores = translation.parse_scores(content, classes)
                except ValueError as error:
                    last = error
                    continue
                return {"id": pid, "model": args.model, "served_model": reply.get("model"), "sentence": text,
                        "classes": classes, "scores": scores, "usage": reply.get("usage"),
                        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            raise SystemExit(f"the judge did not give a valid answer for {text!r}: {last}")

        done = 0
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool, cache_file.open("a") as f:
            for record in pool.map(judge, todo):
                cache[record["id"]] = record
                f.write(json.dumps(record) + "\n")
                f.flush()
                done += 1
                if done % 100 == 0 or done == len(todo):
                    print(f"  judged {done}/{len(todo)}", flush=True)

    scores = np.array([cache[pid]["scores"] for pid in table["prompt_id"]], dtype=np.float64)
    y = table["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    for i, c in enumerate(classes):
        table[f"score: {c}"] = scores[:, i]
    table["own"] = scores[np.arange(len(y)), y]
    table.drop(columns=["prompt_id"]).to_csv(out / "judge_recordings.csv", index=False)

    rng = np.random.default_rng(0)
    summary = {"projection": meta["projection"], "benchmark": meta["benchmark"], "window": meta["window"],
               "judge": {"model": args.model, "served": sorted({str(cache[p].get("served_model")) for p in prompts}),
                         "subject": args.subject, "scale": list(translation.SCALE), "blind_to": "label, key, map",
                         "calls": len(prompts)},
               "classes": classes, "decodings": {}}
    lines = []
    for decoding, part in table.groupby("decoding", sort=False):
        block = {"maps": {}}
        for name, rows in part.groupby("map", sort=False):
            idx = rows.index.to_numpy()
            m = translation.judged_metrics(scores[idx], y[idx], classes)
            if rows["kind"].iloc[0] == "seed":
                m["label_shuffle"] = translation.label_shuffle_p(scores[idx], y[idx], classes, args.shuffles, rng)
            block["maps"][name] = {"kind": rows["kind"].iloc[0], **m}
        for kind in ("seed", "control"):
            ms = [v for v in block["maps"].values() if v["kind"] == kind]
            if ms:
                block[kind] = {"n": len(ms), **{f"{k}_{stat}": float(getattr(np, stat)([v[k] for v in ms]))
                                                for k in ("target", "other", "margin", "top1") for stat in ("mean", "std")}}
        summary["decodings"][decoding] = block
        for kind in ("seed", "control"):
            if kind in block:
                b = block[kind]
                lines.append(f"  {decoding:8s} {kind:8s} n={b['n']}  closeness to own class {b['target_mean']:.2f} ± "
                             f"{b['target_std']:.2f}, to other classes {b['other_mean']:.2f}, margin {b['margin_mean']:+.2f} ± "
                             f"{b['margin_std']:.2f}, own class highest {b['top1_mean']:.3f} ± {b['top1_std']:.3f} "
                             f"(chance {1 / len(classes):.3f})")
    summary["created"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (out / "judge_summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))
    print(f"-> {out / 'judge_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
