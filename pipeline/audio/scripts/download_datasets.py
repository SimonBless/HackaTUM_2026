"""Download the datasets from the missing-data list (28 Nov 2026), pinned and verified.

Target folder: ~/datasets (shared storage; override with $DATASETS_DIR). Pass dataset names to download only those,
in that order; with no names, everything is downloaded. Updates <datasets dir>/MANIFEST.md (rows of files not
downloaded in this run are kept). Re-runnable: finished files are skipped, partial files resume.

CatMeows and Soundwel come from Hugging Face mirrors (the original Zenodo records were not reachable from this
cluster on 28 Nov). For BEANS-Next only the `t2-behavior` task (1,167 clips, all taxa) is fetched, not the
183 GB benchmark; filter it to birds when building the manifest.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/audio (audio_pipeline)

import os

from audio_pipeline import download

DATASETS = Path(os.environ.get("DATASETS_DIR") or Path.home() / "datasets")

HF = {  # local folder -> (dataset repo, pinned commit)
    "catmeows": ("zeddez/CatMeows", "c01e5e95c4f371bbff458e9d466754c0b80bceb5"),
    "soundwel": ("oliveirabruno01/soundwel-pig-vocalizations", "4164e39798c2e65bce5ef8d56159d98e1267f577"),
    "barkopedia_activity": ("ArlingtonCL2/Barkopedia_Dog_Act_Env", "60a721a7f9477634971f6b3df29dc2a5e56994d8"),
    # OpenWhistle pretraining audio (bottlenose dolphin, 31,780 unlabelled 96 kHz segments, 114 h, 159 parquet files, 79 GB)
    "openwhistle": ("dolphinteam/OpenWhistle-Pretraining", "54c553f64910e23a8d4d65365d9bb87248b5ccf6"),
}
HF_LFS = {  # repos with very many small files: local folder -> (dataset repo, pinned commit)
    "dogspeak": ("ArlingtonCL2/DogSpeak_Dataset", "34c9047dcff6744700ce772d6acb313884ba8b14"),  # 77,202 bark sequences
    "dswp": ("orrp/DSWP", "a2e5d6dd02fc60343e1288c33314e14e8b7aa5be"),  # Dominica Sperm Whale Project: 1,501 codas
}
ZENODO = {  # local folder -> Zenodo record id
    "goat_bleatings": "7530401",  # Ntalampiras et al. 2023, VOCAPRA goat bleatings, doi 10.5281/zenodo.7530400
    "dolphinfree": "15681697",  # Lehnhoff et al. 2025 (ESSD), v3 "improved behavioural data"
    "clotho": "4783391",  # Clotho v2.1 (Drossos et al. 2020): audio captioning, 5 captions per clip, ~7 GB (.7z)
}
DIRECT = {  # local folder -> (file name, url, sha256)
    # Princeton WordNet 3.0 database files: the word list of the `wordnet` vocabulary (embed_vocab.py)
    "wordnet": ("WNdb-3.0.tar.gz", "https://wordnetcode.princeton.edu/3.0/WNdb-3.0.tar.gz",
                "658b1ba191f5f98c2e9bae3e25c186013158f30ef779f191d2a44e5d25046dc8"),
}
BEANS_NEXT = ("EarthSpeciesProject/BEANS-Next", "7aaefce4c631bc8202f5e32e3a50b328032bd1ea", "t2-behavior")


def beans_next_task(folder: str) -> list[download.Row]:
    repo, commit, task = BEANS_NEXT
    rows = download.hf_files(DATASETS, folder, repo, commit, ["README.md", "LICENSE", "PROVENANCE.md", "datasheet.md",
                                                              "test/metadata.parquet"])
    import pandas as pd  # only needed here

    meta = pd.read_parquet(DATASETS / folder / "test/metadata.parquet")
    meta = meta[meta.task == task]
    meta.to_parquet(DATASETS / folder / f"{task}.parquet")
    paths = sorted({f"test/{p}" for ps in meta.audio_paths for p in ps})
    audio = download.hf_files(DATASETS, folder, repo, commit, paths)
    good = [r for r in audio if r[4]]
    rows.append((f"{folder}/test/audio/ ({len(good)} of {len(paths)} {task} clips)", f"hf:{repo}@{commit[:10]}",
                 sum(r[2] for r in audio), "sha256 per file (HF LFS)", len(good) == len(paths)))
    return rows + [r for r in audio if not r[4]]


def main() -> None:
    jobs = list(HF) + ["beans_next_t2_behavior"] + list(ZENODO) + list(HF_LFS) + list(DIRECT)
    names = sys.argv[1:] or jobs
    unknown = [n for n in names if n not in jobs]
    if unknown:
        sys.exit(f"unknown: {unknown}; choose from {jobs}")
    rows = []
    for name in names:
        try:
            if name in HF:
                rows += download.hf_repo(DATASETS, name, *HF[name], kind="datasets")
            elif name in HF_LFS:
                rows += download.hf_lfs_repo(DATASETS, name, *HF_LFS[name])
            elif name in DIRECT:
                fname, url, sha = DIRECT[name]
                rows += download.direct(DATASETS, f"{name}/{fname}", url, "sha256", sha)
            elif name in ZENODO:
                rows += download.zenodo(DATASETS, name, ZENODO[name])
            else:
                rows += beans_next_task(name)
        except Exception as e:  # keep going; the failure is listed in MANIFEST.md
            print(f"FAILED {name}: {e}", flush=True)
            rows.append((name, "", 0, f"error: {e}", False))
    download.write_manifest(DATASETS, "Datasets downloaded by script",
                            "Written by `scripts/download_datasets.py` (HackaTUM2026 repo). Older datasets in this "
                            "folder were downloaded by hand and are described in `size_estimate.md` and "
                            "`analysis/dataset_inspection/`.", rows)
    failures = [r for r in rows if not r[4]]
    print(f"done: {len(rows) - len(failures)} verified, {len(failures)} failed", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
