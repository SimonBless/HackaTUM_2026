"""The copied unpaired_rosetta files must stay byte-identical to upstream (checksums in UPSTREAM.md)."""

import hashlib
import re
from pathlib import Path

STAGE = Path(__file__).resolve().parents[1]
UPSTREAM_MD = STAGE / "unpaired_rosetta" / "UPSTREAM.md"


def listed():
    rows = re.findall(r"^\| `([^`]+)`[^|]*\| `([0-9a-f]{64})` \|$", UPSTREAM_MD.read_text(), re.M)
    out = {}
    for upstream_path, digest in rows:
        if upstream_path == "tests/test_method.py":
            out[STAGE / "tests" / "test_method.py"] = digest
        elif upstream_path == "LICENSE":
            out[STAGE / "unpaired_rosetta" / "LICENSE"] = digest
        else:
            out[STAGE / upstream_path] = digest
    return out


def test_every_copied_file_matches_its_checksum():
    files = listed()
    assert len(files) == 11
    for path, digest in files.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"{path} was edited"


def test_nothing_else_is_in_the_copied_package():
    present = {p.name for p in (STAGE / "unpaired_rosetta").iterdir() if p.name != "__pycache__"}
    expected = {p.name for p in listed() if p.parent.name == "unpaired_rosetta"} | {"UPSTREAM.md"}
    assert present == expected


def test_upstream_commit_is_the_same_everywhere():
    from alignment_pipeline import UPSTREAM_COMMIT

    assert f"commit `{UPSTREAM_COMMIT}`" in UPSTREAM_MD.read_text()
