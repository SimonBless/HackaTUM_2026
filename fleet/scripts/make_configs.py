#!/usr/bin/env python
"""Write one run config per cell of a grid file (default fleet/configs/_grid.yaml) into fleet/configs/.

    python fleet/scripts/make_configs.py            # write / refresh the files; prints what changed
    python fleet/scripts/make_configs.py --dry-run  # only list them

Run name: <dataset>_<window>_<audio model>__<list>_<text model>. A file that already exists with other content is
replaced only with --force (a changed YAML is a different run: fleet/configs/README.md). Files that the grid no
longer produces are listed, never deleted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid", nargs="?", type=Path, default=CONFIGS / "_grid.yaml")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace existing files whose content differs")
    a = ap.parse_args()
    g = yaml.safe_load(a.grid.read_text())
    wanted = {}
    for pair in g["audio"]:
        ds = pair["dataset"]
        for am in pair["models"]:
            for lst in g["lists"]:
                for tm in g["text_models"]:
                    name = f"{ds}_{g['window']}_{am}__{lst}_{tm}"
                    wanted[name] = (
                        f"# Generated from {a.grid.name} by fleet/scripts/make_configs.py; do not edit (a changed file is a new run).\n"
                        f"audio: {{dataset: {ds}, window: {g['window']}, model: {am}, layer: {g['layer']}}}\n"
                        f"text:  {{dataset: {ds}, list: {lst}, model: {tm}, layer: {g['layer']}}}\n"
                        f"validation: [{', '.join(g['validation'][ds])}]\n")
    new = same = changed = 0
    for name, text in sorted(wanted.items()):
        f = CONFIGS / f"{name}.yaml"
        if f.exists() and f.read_text() == text:
            same += 1
            continue
        if f.exists() and not a.force:
            changed += 1
            print(f"DIFFERS (kept, use --force): {f.name}")
            continue
        new += 1
        print(("would write " if a.dry_run else "wrote ") + f.name)
        if not a.dry_run:
            f.write_text(text)
    extra = sorted(p.name for p in CONFIGS.glob("*.yaml") if not p.name.startswith("_") and p.stem not in wanted)
    for e in extra:
        print(f"not in the grid (left alone): {e}")
    print(f"{len(wanted)} runs in the grid: {new} written, {same} unchanged, {changed} differing, {len(extra)} outside the grid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
