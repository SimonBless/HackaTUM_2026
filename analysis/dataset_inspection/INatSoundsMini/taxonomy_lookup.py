"""External lookup (NOT part of the dataset): map each iNatSoundsMini label
(scientific binomial) to its higher taxonomy via the GBIF species-match API and
to an English common name via the iNaturalist taxa API.

Output: taxonomy_external.csv (one row per label). Cached; re-running only
queries missing names.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "taxonomy_external.csv")
UA = {"User-Agent": "dataset-inspection-script/0.1"}


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except Exception as e:
            if k == tries - 1:
                return {"_error": str(e)}
            time.sleep(2 * (k + 1))


def gbif(name):
    d = get("https://api.gbif.org/v1/species/match?strict=false&name=" + urllib.parse.quote(name))
    keys = ["kingdom", "phylum", "class", "order", "family", "genus", "species",
            "matchType", "confidence", "status", "rank", "scientificName"]
    return {("gbif_" + k): d.get(k) for k in keys}


def inat(name):
    d = get("https://api.inaturalist.org/v1/taxa?rank=species,subspecies&per_page=5&q="
            + urllib.parse.quote(name))
    time.sleep(1.0)  # iNat asks for <= ~1 req/s
    for t in d.get("results", []) or []:
        if t.get("name", "").lower() == name.lower():
            return {"inat_id": t.get("id"), "inat_name": t.get("name"),
                    "inat_common_name": t.get("preferred_common_name"),
                    "inat_iconic_taxon": t.get("iconic_taxon_name"),
                    "inat_rank": t.get("rank")}
    r = (d.get("results") or [{}])[0] if d.get("results") else {}
    return {"inat_id": None, "inat_name": r.get("name"), "inat_common_name": None,
            "inat_iconic_taxon": r.get("iconic_taxon_name"), "inat_rank": r.get("rank"),
            "inat_note": "no exact name match" if r else d.get("_error", "no result")}


def main():
    labels = sorted(pd.read_csv(os.path.join(HERE, "clips.csv"), usecols=["label"]).label.unique())
    with ThreadPoolExecutor(8) as ex:
        g = list(ex.map(gbif, labels))
    df = pd.DataFrame(g)
    df.insert(0, "label", labels)
    df.to_csv(OUT, index=False)
    print("GBIF done", df.gbif_class.value_counts(dropna=False).to_dict(), flush=True)
    if "--no-inat" in sys.argv:
        return
    rows = []
    for i, n in enumerate(labels):
        rows.append(inat(n))
        if i % 100 == 0:
            print(i, flush=True)
    df = pd.concat([df, pd.DataFrame(rows)], axis=1)
    df.to_csv(OUT, index=False)
    print("iNat done; missing common names:", df.inat_common_name.isna().sum())


if __name__ == "__main__":
    main()
