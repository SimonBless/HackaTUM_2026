"""Fixtures: a fake embedding store with the real layout, and private output roots."""

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

STAGE_DIR = Path(__file__).resolve().parents[1]
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

# /tmp is nearly full on the shared machine: keep scratch dirs in the repo's git-ignored .pytest_tmp/
_BASE = Path(os.environ.get("HK_TEST_TMP", STAGE_DIR.parents[1] / ".pytest_tmp")) / "alignment"


@pytest.fixture
def tmp_path(request):
    d = _BASE / f"{request.node.name.replace('/', '_')[:120]}-{os.getpid()}"  # concurrent runs never share
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """Store, alignments and runs folders under tmp_path, wired through the env vars the code reads."""
    r = SimpleNamespace(store=tmp_path / "store", alignments=tmp_path / "alignments", runs=tmp_path / "runs")
    r.store.mkdir()
    monkeypatch.setenv("HK_WORK", str(r.store))
    monkeypatch.setenv("HK_ALIGNMENTS", str(r.alignments))
    return r


@pytest.fixture
def make_source(roots):
    """Write one store entry: ``make_source("audio", "zf", "whole", "m", {1: X1, 2: X2}, ...)``."""

    def make(modality, dataset, unit, model, layers: dict, default_layer=None, last_layer=None,
             row_table: pd.DataFrame | None = None, meta: dict | None = None, labels=True, unit_files=True):
        unit_dir = roots.store / modality / dataset / unit
        model_dir = unit_dir / model
        model_dir.mkdir(parents=True, exist_ok=True)
        n = len(next(iter(layers.values())))
        for k, x in layers.items():
            np.save(model_dir / f"layer_{k:02d}.npy", np.asarray(x, dtype=np.float16))
        info = {
            "model": model, "dataset": dataset, "window": unit, "n_windows": n,
            "layers": sorted(layers), "default_layer": default_layer if default_layer is not None else max(layers),
            "last_layer": last_layer if last_layer is not None else max(layers),
            "dims": {str(k): int(np.shape(x)[1]) for k, x in layers.items()}, "dtype": "float16",
            "created": "2026-11-28T12:00:00+00:00", "git_commit": "abc1234",
            "encoder": f"{model}-encoder", "revision": "hf:org/model@0123456789", "pooling": "mean over tokens",
            "checks": {"finite": True},
        }
        info.update(meta or {})
        (model_dir / "meta.json").write_text(json.dumps(info))
        if unit_files:  # as the real store: window.json per audio unit, list.json per text list
            if modality == "audio":
                unit_meta = {"dataset": dataset, "window": unit, "length_s": 1.0, "hop_s": 0.5,
                             "rule": "test windows", "channel": "channel 0", "n_windows": n,
                             "wds": f"/datasets/wbs/{dataset}", "wds_built": "2026-11-28 12:00", "wds_git_commit": "c0ffee1"}
                (unit_dir / "window.json").write_text(json.dumps(unit_meta))
            else:
                unit_meta = {"dataset": dataset, "list": unit, "n_texts": n, "git_commit": "c0ffee1",
                             "sources": [{"animal": dataset, "source": f"configs/{dataset}/{unit}.yaml", "sha256": "ab" * 32}]}
                (unit_dir / "list.json").write_text(json.dumps(unit_meta))
        if row_table is None:  # the real layouts: audio windows.parquet (key), text texts.parquet (text)
            if modality == "audio":
                row_table = pd.DataFrame({"row": np.arange(n), "key": [f"{dataset}-{i}" for i in range(n)]})
                if labels:  # label columns exist in the real store; the code must never need them
                    row_table["behavior_label"] = ["secret"] * n
                    row_table["species"] = ["secret"] * n
            else:
                row_table = pd.DataFrame({"row": np.arange(n), "animal": ["secret"] * n,
                                          "text": [f"{dataset} text {i}" for i in range(n)]})
        table_name = "windows.parquet" if modality == "audio" else "texts.parquet"
        row_table.to_parquet(unit_dir / table_name, index=False)
        return model_dir

    return make

