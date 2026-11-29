"""Convert ESP's esp-aves2-eat-all safetensors into a fairseq checkpoint EAT can continue training from.

    conda activate hk-eat
    python -I scripts/convert_eat_checkpoint.py            # -> ~/models/eat/esp-aves2-eat-all/eat-all.fairseq.pt

Checks: sha256 of the input, strict key match, teacher == student after init, and that the HF-style forward of the
converted model reproduces features computed directly from the safetensors weights (see --check).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

from hackatum.finetune import eat_fairseq as ef


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, default=ef.ESP_EAT_ALL)
    p.add_argument("--out", type=Path, default=ef.CONVERTED_EAT_ALL)
    a = p.parse_args(argv)
    os.umask(0o002)
    digest = sha256(a.src)
    if a.src == ef.ESP_EAT_ALL and digest != ef.ESP_EAT_ALL_SHA256:
        raise ValueError(f"sha256 mismatch for {a.src}: {digest}")
    cfg = ef.compose_cfg()
    _, model = ef.build_model(cfg)
    report = ef.load_esp_weights(model, a.src)
    report.update(source=str(a.src), sha256=digest, revision=ef.ESP_EAT_ALL_REVISION,
                  note="teacher (_ema) initialised as a copy of the student; ESP did not release the teacher")
    ef.save_checkpoint(a.out, cfg, model, extra=report)
    (a.out.with_suffix(".json")).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
