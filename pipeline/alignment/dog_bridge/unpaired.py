"""Load a map that was found WITHOUT pairs, so it can be applied like the supervised maps of `projection`.

The unpaired methods run in their own jobs (scripts/bridge_minivec2vec.py for mini-vec2vec and the Euclidean NGMA
variant, scripts/bridge_vec2vec.py for vec2vec) and save the map they found under HK_WORK/dog_bridge/<job name>/.
`find(run, kind)` returns the map of seed 0 for a bridge-plan run as an object with `apply(X)` (audio-model
embeddings in, vectors in CLAP coordinates out), `mean_y`, `mean_x`, `std_x` and `info`.

    u_miniv2v   mini-vec2vec, CLAP zero-padded to the audio model's width
    u_ngma      NGMA, Euclidean variant, same lifting
    u_vec2vec   vec2vec (adversarial)

The output of an unpaired map is a unit direction around CLAP's mean (these methods work on normalised vectors), so
only its direction is meaningful, as for the contrastive-only supervised map.
"""

import json

import numpy as np
import torch

from . import store, vec2vec

KINDS = {"u_miniv2v": "mini-vec2vec (no pairs)", "u_ngma": "NGMA, Euclidean variant (no pairs)", "u_vec2vec": "vec2vec (no pairs)"}


def _unit(Z):
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


class UnpairedMap:
    def __init__(self, kind, mean_x, std_x, mean_y, fn, info):
        self.kind, self.mean_x, self.std_x, self.mean_y, self.fn, self.info = kind, mean_x, std_x, mean_y, fn, info

    def apply(self, X: np.ndarray) -> np.ndarray:
        return (self.fn(_unit((X - self.mean_x) / self.std_x).astype(np.float32)) + self.mean_y).astype(np.float32)


def find(run: str, kind: str, device: str = "cpu", seed: int = 0) -> UnpairedMap:
    root = store.WORK / "dog_bridge"
    if kind in ("u_miniv2v", "u_ngma"):
        method = "mini" if kind == "u_miniv2v" else "ngma"
        for f in sorted(root.glob(f"*/map_pad_s{seed}.npz")):
            z = np.load(f, allow_pickle=False)
            if str(z["run"]) == run and str(z["method"]) == method:
                W, cut, std = z["W"], int(z["cut"]), z["std_x"]
                fn = lambda Z: _unit((np.pad(Z, ((0, 0), (0, W.shape[0] - Z.shape[1]))) @ W)[:, :cut])
                return UnpairedMap(kind, z["mean_x"], std if std.ndim else float(std), z["mean_c"], fn,
                                   {"source": str(f), "top1": float(z["top1"]), "top10": float(z["top10"]), "seed": seed})
    elif kind == "u_vec2vec":
        for f in sorted(root.glob("*/translator.pt")):
            ck = torch.load(f, map_location="cpu", weights_only=False)
            res = ck["result"]
            if res["run"] == run and not res["sanity"] and res["seed"] == seed:
                cfg = {**vec2vec.DEFAULTS, **res.get("overrides", {})}
                net = vec2vec.Translator({"a": res["d_src"], "b": res["d_dst"]}, cfg["d_latent"], cfg["d_hidden"], cfg["depth"],
                                         cfg["trunk_depth"], cfg["norm"]).to(device)
                net.load_state_dict(ck["state"])
                net.eval()

                def fn(Z):
                    with torch.no_grad():
                        return np.concatenate([net.translate(torch.as_tensor(Z[i:i + 8192], device=device), "a", "b").cpu().numpy()
                                               for i in range(0, len(Z), 8192)])
                std = np.asarray(ck["std_x"])
                return UnpairedMap(kind, ck["mean_x"], std if std.ndim else float(std), ck["mean_c"], fn,
                                   {"source": str(f), "top1": res["final"]["top1"], "top10": res["final"]["top10"], "seed": seed,
                                    "steps": res["steps"]})
    raise FileNotFoundError(f"no saved {kind} map of seed {seed} for run {run} under {root}")
