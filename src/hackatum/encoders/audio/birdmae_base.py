"""Bird-MAE-Base (12 x 768, 32 kHz, 5 s window). Implementation in `_birdmae` (DC removal done there, since the
Base feature extractor skips it)."""

from hackatum.encoders.audio import _birdmae


def load(device: str = "cuda") -> _birdmae.BirdMAEEncoder:
    return _birdmae.load("birdmae_base", device)
