"""Run one alignment experiment from the shared embedding cache and write results/<run_id>.json.

Example (env hk-align):
    python -I deprecated/scripts/run_experiment.py --dataset esc50 --audio-encoder beats --text-encoder qwen3-emb-0.6b \
        --text-set templates_v1 --method geowarp --seed 0 1 2 --param num_clusters=20

Several seeds -> one JSON per seed, and the decision-7 gate over seeds is printed and stored in each JSON
(``gate_over_seeds``). Hyperparameters go through repeated ``--param key=value`` (values parsed as JSON).
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # this checkout's code, also under `python -I`

from threadpoolctl import threadpool_limits  # noqa: E402

from hackatum import results  # noqa: E402
from hackatum.deprecated import align, evaluate, experiment  # noqa: E402


def _parse_param(s: str):
    key, _, val = s.partition("=")
    try:
        return key, json.loads(val)
    except json.JSONDecodeError:
        return key, val


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--audio-encoder", required=True)
    p.add_argument("--audio-variant", default="resample")
    p.add_argument("--layer", default="last")
    p.add_argument("--text-encoder", required=True)
    p.add_argument("--text-set", required=True)
    p.add_argument("--method", required=True, choices=align.METHODS)
    p.add_argument("--seed", type=int, nargs="+", default=[0])
    p.add_argument("--split", default="fit", choices=["fit", "heldout"])
    p.add_argument("--param", action="append", default=[], help="method hyperparameter key=value (repeatable)")
    p.add_argument("--n-null", type=int, default=50)
    p.add_argument("--anchors-per-class", type=int, nargs="+", default=[1],
                   help="procrustes_fewpair only: anchor clips per class; several values -> one run each")
    p.add_argument("--anchor-classes", type=int, default=0,
                   help="ORACLE: this many randomly drawn classes are known (centroid <-> text mean pairs); "
                        "geowarp / cluster_qap use them as anchors, procrustes_fewpair as its only pairs")
    p.add_argument("--pair-level", default=None, help="label level for oracle pairs/centroids (default: first)")
    p.add_argument("--text-reduce", default="none", choices=experiment.TEXT_REDUCE,
                   help="class_mean: fit on one text point per class (mean of its texts) instead of all texts")
    p.add_argument("--pivot-audio-encoder", default="larger_clap_general",
                   help="pivot / pseudo_procrustes: general-purpose audio-text model whose audio tower is the bridge")
    p.add_argument("--pivot-text-encoder", default=None,
                   help="its text tower in the text cache (default: same name as --pivot-audio-encoder)")
    p.add_argument("--text-pivot", default=None,
                   help="pivot only: second text encoder mapped into the pivot text space and ensembled")
    p.add_argument("--tag", default=None)
    p.add_argument("--no-per-clip", action="store_true")
    a = p.parse_args(argv)

    layer = a.layer if a.layer == "last" else int(a.layer)
    params = dict(_parse_param(s) for s in a.param)
    runs = []
    # BLAS oversubscription on the shared 20-core box made one QR take 9 s instead of 0.3 s: cap the threads.
    limiter = threadpool_limits(int(os.environ.get("HK_BLAS_THREADS", "2")))
    fewpair = a.method == "procrustes_fewpair" and not a.anchor_classes
    for apc in (a.anchors_per_class if fewpair else a.anchors_per_class[:1]):
        runs = []
        for seed in a.seed:
            r = experiment.run(
                a.dataset, a.audio_encoder, a.text_encoder, a.text_set, a.method, seed=seed,
                audio_variant=a.audio_variant, layer=layer, split=a.split, params=params, n_null=a.n_null,
                anchors_per_class=apc, pair_level=a.pair_level, per_clip=not a.no_per_clip, tag=a.tag,
                text_reduce=a.text_reduce, anchor_classes=a.anchor_classes,
                pivot_audio_encoder=a.pivot_audio_encoder, pivot_text_encoder=a.pivot_text_encoder,
                text_pivot=a.text_pivot,
            )
            runs.append(r)
            for lv, m in r["metrics"].items():
                # the first part of this line is parsed by run_queue.py: keep "acc=" first
                extra = "".join(f" {k}={m[k]:.3f}" for k in ("acc_csls", "acc_balanced", "acc_non_anchor")
                                if m.get(k) is not None)
                fi = r["fit_info"]
                if fi.get("pseudo_label_acc") is not None:
                    extra += f" pseudo={fi['pseudo_label_acc']:.3f}"
                if fi.get("zs_fit_acc") is not None:
                    extra += f" zs_fit={fi['zs_fit_acc']:.3f}"
                if fi.get("bridge_cos") is not None:
                    extra += f" bridge_cos={fi['bridge_cos']:.3f}"
                if "mutual_knn" in fi.get("unsup", {}):
                    extra += f" mknn={fi['unsup']['mutual_knn']:.3f} ot={fi['unsup']['ot_cost']:.3f}"
                if fi.get("self_train_acc", {}).get(lv):
                    extra += " self_train=" + ">".join(f"{x:.3f}" for x in fi["self_train_acc"][lv])
                if fewpair:
                    extra += f" anchors_per_class={apc} n_pairs={fi.get('n_pairs')}"
                if r.get("n_anchor_classes"):
                    extra += f" anchor_classes={r['n_anchor_classes']}"
                print(f"[{r['run_id']}] {lv}: acc={m['acc']:.3f} top3={m['acc_top3']:.3f} mean={m['acc_mean']:.3f} "
                      f"cluster={m.get('cluster_acc', float('nan')):.3f} chance={m['chance']:.3f} "
                      f"p_rot={m['p_value']:.3f} p_shuf={m['p_shuffled_acc']:.3f} gate={m['gate']}{extra}")
        gate = evaluate.gate_over_seeds(runs)
        print("gate over seeds (decision 7, needs >= 3 seeds):", gate)
        for r in runs:
            r["gate_over_seeds"] = {"seeds": [x["seed"] for x in runs], "pass": gate}
            results.save(r)
    limiter.restore_original_limits()


if __name__ == "__main__":
    main()
