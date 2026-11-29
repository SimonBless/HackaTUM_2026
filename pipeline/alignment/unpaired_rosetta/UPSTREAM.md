# Copied method: unpaired_rosetta

Source: https://github.com/dominik-schnaus/unpaired-rosetta, commit `fdfad84ea488f29702a61a455be71622c4ff5d49`
(Schnaus et al., "Shared Geometry as a Rosetta Stone", arXiv 2610.09411). MIT licence, see `LICENSE`.

The files below are copied **unchanged** (same package name, so their imports stay valid). Do not edit them: put
anything we need on top into `../alignment_pipeline/`. `tests/test_upstream.py` checks these checksums.

| File (upstream path) | sha256 |
|---|---|
| `unpaired_rosetta/__init__.py` | `5fb178c24df49735682b90f5750cd66e6a43f2f7482ead10369cec88cafa6729` |
| `unpaired_rosetta/assignment.py` | `1e807b2dd84a2472ac27126b2901af70b90e9576447b715f92e23a7431770b0e` |
| `unpaired_rosetta/determinism.py` | `8f6f0b878aaee225cf5e73617af16270dc1d3c07d8caec47311428534c1d4e60` |
| `unpaired_rosetta/evaluation.py` (only because `test_method.py` imports it; the stage does not use it) | `8f5289092b13229c74ed0f312ec1ff79149b1cdeb4e13295d52df62e3939eed7` |
| `unpaired_rosetta/geometric_initialization.py` | `d587087a23af0c0da83aed8e6c9e00f9a6d2785a7d3cc39323a41400fc48e2ad` |
| `unpaired_rosetta/linalg.py` | `a83047eb44fae9b22006ba87351baf9c69cc09de9c5fc182a9cec075901da0b6` |
| `unpaired_rosetta/qap.py` | `3e5485550dc0548650e2d8d37f1db848d1ad3e95635a6dabc7dd540fd46fa07b` |
| `unpaired_rosetta/randomness.py` | `37acc3e14e63862f8b776c82d2273b2b1516ce5578496b15eb87f180173b2cb2` |
| `unpaired_rosetta/wasserstein_procrustes.py` | `367c658848be43d0c48fa95e519a7e917a527d14c69fa10d78dee944249747d3` |
| `LICENSE` | `0a659c87540059cedf5c32dda394210ee0f60f93538ea944ea5569fb34e4ef4a` |
| `tests/test_method.py` (here: `../tests/test_method.py`) | `11f205278e61da7b8006b3c2908bfe1fcb1307676541f9c83c1c647f0a565b4d` |

Not copied: experiments, baselines, embeddings, geometry scores, modalities, ablations.

To update: copy the same files from a newer upstream commit, then update the commit above, the checksums, and
`UPSTREAM_COMMIT` in `alignment_pipeline/__init__.py`.
