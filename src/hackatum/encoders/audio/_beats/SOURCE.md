# Vendored BEATs code

- Source: https://github.com/microsoft/unilm/tree/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/beats
- Files: `BEATs.py`, `backbone.py`, `modules.py` (the tokenizer/quantizer files are not needed for feature extraction).
- License: MIT, Copyright (c) Microsoft Corporation (copied from the unilm root `LICENSE` into `LICENSE` here).
- Local changes: only the two top-level imports were made package-relative
  (`from backbone import` -> `from .backbone import`, `from modules import` -> `from .modules import`) so the
  generic module names `backbone`/`modules` cannot shadow or be shadowed by other packages on `sys.path`.
