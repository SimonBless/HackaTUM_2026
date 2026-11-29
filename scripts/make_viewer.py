"""Build a self-contained static HTML viewer for one run, or an index of all runs.

    python scripts/make_viewer.py --run <run_id> [--n 20] [--out results/viewer/<run_id>.html]
    python scripts/make_viewer.py --all [--pages]      # results/viewer/index.html (+ one page per run)

Reads RESULTS (results JSON + per_clip/) and WORK (manifests, audio, text cache); override with --results/--work
or the HK_RESULTS / HK_WORK environment variables (see src/hackatum/paths.py).
"""

import argparse
from pathlib import Path

from hackatum import paths, viewer


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="run_id (or a unique substring of it)")
    g.add_argument("--all", action="store_true", help="index page comparing all runs")
    ap.add_argument("--pages", action="store_true", help="with --all: also (re)build every run page")
    ap.add_argument("--n", type=int, default=20, help="number of clips to show (default 20)")
    ap.add_argument("--split", choices=["fit", "heldout", "unlabelled"], help="only show clips from this split")
    ap.add_argument("--seed", type=int, default=0, help="seed for clip selection")
    ap.add_argument("--sr", type=int, default=16000, help="max sample rate of embedded audio (default 16000)")
    ap.add_argument("--max-seconds", type=float, default=5.0, help="crop embedded audio (default 5 s)")
    ap.add_argument("--out", type=Path, help="output file (default results/viewer/<run_id>.html or index.html)")
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    a = ap.parse_args(argv)

    view_dir = a.results / "viewer"
    kw = dict(results_dir=a.results, work=a.work, n=a.n, seed=a.seed, split=a.split, sr_out=a.sr,
              max_s=a.max_seconds)
    written = []
    if a.run:
        r = viewer.load_result(a.run, a.results)
        out = a.out or view_dir / f"{r['run_id']}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(viewer.render_run(r, **kw), encoding="utf-8")
        written.append(out)
    else:
        runs = viewer.load_all_results(a.results)
        view_dir.mkdir(parents=True, exist_ok=True)
        if a.pages:
            for r in runs:
                p = view_dir / f"{r['run_id']}.html"
                p.write_text(viewer.render_run(r, **kw), encoding="utf-8")
                written.append(p)
        out = a.out or view_dir / "index.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(viewer.render_index(runs, out.parent), encoding="utf-8")
        written.append(out)
    for p in written:
        print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
