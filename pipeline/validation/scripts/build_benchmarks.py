#!/usr/bin/env python
"""Build the benchmark files for MeerKAT, DOLPHINFREE, the Egyptian fruit bat and Barkopedia.

    python pipeline/validation/scripts/build_benchmarks.py [name ...]      # default: all of them

Each benchmark is written as ``benchmarks/<name>.yaml`` plus ``benchmarks/<name>.csv`` (columns key, label): the
recordings and their class, fixed once. The rule that turns a dataset's annotations into one label per recording
is applied here and nowhere else; validation only reads the list. The labels are the strings of the data.

Reads the row tables of the audio embedding store (``<HK_WORK>/audio/<dataset>/whole/windows.parquet``, a copy of
the webdataset index). The selection is deterministic: same store, same files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_DIR))

from validation_pipeline import store  # noqa: E402
from validation_pipeline.benchmark import BENCHMARKS_DIR  # noqa: E402

SEED = 0
CAP = 500  # recordings per class at most, so that one frequent class does not decide top-1
# A benchmark marked "balanced" takes the same number from every class: the size of its smallest class.


def whole_rows(dataset: str, columns: list[str]) -> pd.DataFrame:
    path = store.Entry("audio", dataset, "whole", "-", 0).row_table_path
    return pd.read_parquet(path, columns=["key", *columns])


def meerkat() -> tuple[pd.DataFrame, dict]:
    """Call types. MeerKAT labels are time-stamped events inside ten-second clips, several per clip."""
    classes = ["aggression call", "alarm call", "close call", "lead call", "move call", "short note", "social call"]
    rows = whole_rows("meerkat", ["event_labels"])
    distinct = rows["event_labels"].map(lambda events: sorted(set(events)))
    annotated = distinct.map(len) > 0
    single = distinct.map(len) == 1
    frame = pd.DataFrame({"key": rows["key"][single].astype(str), "label": distinct[single].map(lambda d: d[0])})
    return frame[frame["label"].isin(classes)], {
        "dataset": "meerkat",
        "balanced": True,  # the same number of clips for every class
        "rule": [
            "A clip is used only if all its annotated events carry the same label; that label is its class.",
            f"Clips with events: {int(annotated.sum())}; with one label: {int(single.sum())}; with several: "
            f"{int((annotated & ~single).sum())} (left out).",
            "Classes: the seven call types. Left out: other call (a catch-all), eating sound (not a call), "
            "synchronisation marker and beep (technical).",
        ],
    }


def dolphinfree() -> tuple[pd.DataFrame, dict]:
    """Behavioural state of the observed group during the recording."""
    rows = whole_rows("dolphinfree", ["behavior_label"])
    labelled = rows["behavior_label"].notna()
    frame = pd.DataFrame({"key": rows["key"][labelled].astype(str), "label": rows["behavior_label"][labelled].astype(str)})
    return frame, {
        "dataset": "dolphinfree",
        "rule": [
            "A recording is used only if the observers gave one behavioural state for 100 % of it; that state is "
            "its class.",
            f"Recordings: {len(rows)}; with one state: {int(labelled.sum())}; mixed or not observed: "
            f"{int((~labelled).sum())} (left out).",
            "The label describes the visually observed group during that minute, not a single caller.",
        ],
    }


def egyptian_fruit_bat() -> tuple[pd.DataFrame, dict]:
    """Context of the vocalisation (Prat et al. 2017)."""
    not_classes = ["general", "unknown"]
    rows = whole_rows("egyptian_fruit_bat", ["behavior_label"])
    labelled = rows["behavior_label"].notna()
    frame = pd.DataFrame({"key": rows["key"][labelled].astype(str), "label": rows["behavior_label"][labelled].astype(str)})
    return frame[~frame["label"].isin(not_classes)], {
        "dataset": "egyptian_fruit_bat",
        "rule": [
            "A file is used only if all its annotation rows give the same context; that context is its class.",
            f"Files: {len(rows)}; with one context: {int(labelled.sum())}; with several: {int((~labelled).sum())} "
            "(left out).",
            "Left out: general and unknown (no specific context). Kept although the dataset calls it a weak label: "
            "sleeping. landing has very few files.",
        ],
    }


def barkopedia() -> tuple[pd.DataFrame, dict]:
    """Activity of the dog while it vocalises (Barkopedia, Dog Activity and Environment)."""
    rows = whole_rows("barkopedia_activity", ["behavior_label", "split"])
    labelled = rows["behavior_label"].notna()
    raw = rows["behavior_label"][labelled].astype(str)
    frame = pd.DataFrame({"key": rows["key"][labelled].astype(str), "label": raw.str.strip().str.lower()})
    return frame, {
        "dataset": "barkopedia_activity",
        "balanced": True,  # the same number of recordings for every class
        "rule": [
            "A recording's class is its activity label. The published labels spell one activity in several ways "
            f"(\"Rest\" and \"rest\", \"Playing with Human\" and \"playing with human\": {raw.nunique()} spellings of "
            f"{frame['label'].nunique()} activities), so they are lower-cased here; nothing else is changed.",
            f"Recordings: {len(rows)}; with a label: {int(labelled.sum())} (the train and validation splits); "
            f"without: {int((~labelled).sum())} (the test split is published without labels and is left out).",
        ],
    }


BUILDERS = {"meerkat_call_types": meerkat, "dolphinfree_behaviour": dolphinfree,
            "egyptian_fruit_bat_context": egyptian_fruit_bat, "barkopedia_activity": barkopedia}


def cap_per_class(frame: pd.DataFrame, cap: int) -> pd.DataFrame:
    """At most ``cap`` recordings per class, drawn at random with a fixed seed; sorted by label and key.

    Each class has one fixed random order (seeded by the class name) and the first ``cap`` of it are taken, so a
    smaller cap gives a subset of a larger one, and adding or removing a class does not change the others.
    """
    parts = []
    for label, group in sorted(frame.groupby("label"), key=lambda item: item[0]):
        keys = np.sort(group["key"].to_numpy())
        if len(keys) > cap:
            seed = [SEED, *str(label).encode()]
            keys = np.sort(keys[np.random.default_rng(seed).permutation(len(keys))[:cap]])
        parts.append(pd.DataFrame({"key": keys, "label": label}))
    return pd.concat(parts, ignore_index=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", default=list(BUILDERS), choices=list(BUILDERS))
    parser.add_argument("--out", type=Path, default=BENCHMARKS_DIR)
    args = parser.parse_args(argv)
    for name in args.names:
        eligible, info = BUILDERS[name]()
        balanced = bool(info.get("balanced"))
        cap = min(CAP, int(eligible["label"].value_counts().min())) if balanced else CAP
        chosen = cap_per_class(eligible, cap)
        counts = pd.DataFrame({"available": eligible["label"].value_counts(), "used": chosen["label"].value_counts()}
                              ).sort_index()
        chosen.to_csv(args.out / f"{name}.csv", index=False)
        lines = [f"# {name}: {len(chosen)} recordings, {chosen['label'].nunique()} classes. "
                 "Built by scripts/build_benchmarks.py; do not edit by hand.", "#"]
        lines += [f"# {line}" for line in info["rule"]]
        lines += [(f"# Balanced: {cap} recordings of every class (the size of the smallest class), drawn at random "
                   f"with seed {SEED}.") if balanced else
                  f"# At most {CAP} recordings per class, drawn at random with seed {SEED}.", "#",
                  "# class: available -> used"]
        lines += [f"#   {label}: {row.available} -> {row.used}" for label, row in counts.iterrows()]
        lines += [f"dataset: {info['dataset']}", f"recordings: {name}.csv", ""]
        (args.out / f"{name}.yaml").write_text("\n".join(lines))
        print(f"{name}: {len(chosen)} recordings\n{counts.to_string()}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
