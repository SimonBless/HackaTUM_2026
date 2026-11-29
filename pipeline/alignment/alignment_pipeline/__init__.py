"""Alignment stage: fit GeoWarP (Schnaus et al.) between two concatenated feature sets and store the map.

Requirements: ``pipeline/alignment/PRD.md``. The method itself is the copied ``unpaired_rosetta`` package next to
this one (see ``unpaired_rosetta/UPSTREAM.md``).

Module map:

- ``features``  read sources from the embedding store, check them, L2-normalise, concatenate (NumPy, pandas)
- ``naming``    derive the alignment name from its inputs
- ``config``    parse and validate one YAML alignment config
- ``fit``       one GeoWarP fit (torch, scikit-learn, pylibmgm through ``unpaired_rosetta``)
- ``output``    write and check the stored alignment folder
- ``transform`` apply a stored alignment (NumPy only)
"""

UPSTREAM_REPOSITORY = "https://github.com/dominik-schnaus/unpaired-rosetta"
UPSTREAM_COMMIT = "fdfad84ea488f29702a61a455be71622c4ff5d49"
