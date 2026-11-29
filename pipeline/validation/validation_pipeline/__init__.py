"""Validation stage: score one projection on one benchmark (``pipeline/validation/PRD.md``).

    benchmark (data) + projection folder (model pair, map) -> top-1 / top-5 accuracy

Module map (NumPy and pandas only; nothing is imported from another stage):

- ``store``       find and read embeddings in the shared store; ready / in progress / missing
- ``projection``  read a projection folder written by the alignment stage; apply the map
- ``benchmark``   read a benchmark file: recordings, labels, class names
- ``metrics``     top-k accuracy and the random-map control
- ``scoring``     the two modes (whole recording; windows averaged after projection) for one seed
- ``output``      result folders, claims, summary over seeds
"""

from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parents[1]
