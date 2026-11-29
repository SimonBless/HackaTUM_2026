"""Bird-MAE-Huge (32 x 1280, 32 kHz, 5 s window). Implementation in `_birdmae`."""

from hackatum.encoders.audio import _birdmae


def load(device: str = "cuda") -> _birdmae.BirdMAEEncoder:
    return _birdmae.load("birdmae_huge", device)
