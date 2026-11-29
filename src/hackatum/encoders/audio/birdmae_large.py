"""Bird-MAE-Large (24 x 1024, 32 kHz, 5 s window). Implementation in `_birdmae`."""

from hackatum.encoders.audio import _birdmae


def load(device: str = "cuda") -> _birdmae.BirdMAEEncoder:
    return _birdmae.load("birdmae_large", device)
