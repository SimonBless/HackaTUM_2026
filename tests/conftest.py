import os
import shutil
from pathlib import Path

import pytest

# /tmp is nearly full on the shared machine: keep per-test scratch dirs inside the repo (git-ignored),
# or wherever HK_TEST_TMP points.
_BASE = Path(os.environ.get("HK_TEST_TMP", Path(__file__).resolve().parents[1] / ".pytest_tmp"))


@pytest.fixture
def tmp_path(request):
    d = _BASE / request.node.name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)
