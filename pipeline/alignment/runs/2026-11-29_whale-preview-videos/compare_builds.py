"""Compare two preview builds of one recording: share of windows whose nearest word is the same.
usage: compare_builds.py <dir A> <dir B> [label]"""
import json, sys
from pathlib import Path
import numpy as np
A, B = Path(sys.argv[1]), Path(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else ""
USER = ("handmade/basic_communication_v1/200", "2")
print(f"{label}\n{'map':14s} {'all vocabularies x window sizes':>34s} {'basic communication 200, 2 s':>32s} {'identical file':>15s}")
for fa in sorted(A.glob("map_*.json")):
    fb = B / fa.name
    if not fb.exists():
        continue
    a, b = json.loads(fa.read_text()), json.loads(fb.read_text())
    assert [v["words"] for v in a["vocabs"]] == [v["words"] for v in b["vocabs"]], f"{fa.name}: vocabularies differ"
    same = tot = 0
    user = None
    for size, wa in a["windows"].items():
        wb, k = b["windows"][size], wa.get("k", 1)
        for vid, pa in wa["pred"].items():
            x, y = np.array(pa)[::k], np.array(wb["pred"][vid])[::wb.get("k", 1)]
            same += int((x == y).sum()); tot += len(x)
            if (vid, size) == USER:
                user = (int((x == y).sum()), len(x))
    print(f"{a['map']:14s} {same:>12,} of {tot:>10,} = {100 * same / tot:6.2f} % {user[0]:>14,} of {user[1]:>4,} = {100 * user[0] / user[1]:6.2f} % {str(fa.read_bytes() == fb.read_bytes()):>15s}")
