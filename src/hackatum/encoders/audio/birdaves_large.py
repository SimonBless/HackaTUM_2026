"""BirdAVES-biox-large (HuBERT-large, ESP torchaudio port), 16 kHz raw waveform, 24 x 1024.

Same wrapper as AVES-bio (`aves_bio.AVESEncoder`): mean over frames of every block, layer 0 = input to block 1,
equal-length groups without padding. Training data: AVES-bio + Xeno-canto + iNaturalist (label-assisted selection).
"""

from hackatum.encoders.audio.aves_bio import AVESEncoder
from hackatum.paths import MODELS

BASE = MODELS / "birdaves" / "birdaves-biox-large.torchaudio"
URL = "https://storage.googleapis.com/esp-public-files/birdaves/birdaves-biox-large.torchaudio.pt"


def load(device: str = "cuda") -> AVESEncoder:
    return AVESEncoder(device, max_batch=8, base=BASE, name="birdaves_large", sha256="see models/MANIFEST.md",
                       revision=URL)
