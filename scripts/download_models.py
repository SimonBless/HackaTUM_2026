"""Download the model weights listed in docs/audio-encoders-deep-research.md (Part A), pinned and verified.

Target folder: ~/models (shared storage; override with $MODELS_DIR).

Hugging Face repos are fetched file by file at a fixed commit (no huggingface_hub needed) and every LFS file is
checked against its sha256 from the HF API. Direct downloads are checked against known size and checksum.
curl resumes partial files (-C -), so the script can be re-run after an interruption. Updates <models dir>/MANIFEST.md
(rows of files not downloaded in this run are kept). Pass folder names to download only those, in that order.
Model code that is not a pip package is checked out at a pinned commit next to its weights (GIT).
"""

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline" / "audio"))  # audio_pipeline

from audio_pipeline import download  # noqa: E402

MODELS = Path(os.environ.get("MODELS_DIR") or Path.home() / "models")

HF_REPOS = {  # local folder -> (repo, pinned commit, file filter or None for all)
    "birdmae/Bird-MAE-Base": ("DBD-research-group/Bird-MAE-Base", "6cc416d1a7ae2af29b6b866499b3b047a8f01304", None),
    "birdmae/Bird-MAE-Large": ("DBD-research-group/Bird-MAE-Large", "38e413a06876ef916978d7cf30538cc94de2f6f8", None),
    "qwen3/Qwen3-8B": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", None),
    "qwen3/Qwen3-Embedding-8B": ("Qwen/Qwen3-Embedding-8B", "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af", None),
    "beats": ("lpepino/beats_ckpts", "5b53b0404df452a3a607d7e67687227730e5bad1", {"BEATs_iter3.pt"}),
    # ESP AVES2 EAT, SSL only (AudioSet + bioacoustics), CC-BY-NC-SA-4.0; see docs/FINETUNE_EAT.md
    "eat/esp-aves2-eat-all": ("EarthSpeciesProject/esp-aves2-eat-all", "1c082a9c33bab448db4f5534b20be4b0bf2ac244", None),
    # Missing-model list (28 Nov). Perch 2.0 comes from an Apache-2.0 HF mirror of the TF SavedModel (Kaggle
    # download needs a login); AVES2 SL-BEATs and BioLingual saw labels / text and are comparison models only.
    "birdmae-huge/Bird-MAE-Huge": ("DBD-research-group/Bird-MAE-Huge", "61106f4d15a61fce956faef80cf17894e1ab9a48", None),
    "perch/perch_v2": ("cgeorgiaw/Perch", "c3c3c816976a6c1bb75140b8fbaef7397a6f708f", None),
    "aves2/esp-aves2-sl-beats-all": ("EarthSpeciesProject/esp-aves2-sl-beats-all",
                                     "054a6466cfc8caa5dfa079578f013689bbf751c2", None),
    "biolingual/BioLingual": ("davidrrobinson/BioLingual", "808bb50859ce7d0c0fcc2b233676c7ba9319107e", None),
    # weights and configs only (the repo also holds optimizer and RNG state of the training run)
    "dolph2vec/dolph2vec-base-DolphinChat-v0": ("dolphinteam/model-dolph2vec_type-base_data-DolphinChat_version-v0",
                                               "dee278744578b2b16000bc86395a4ec55b81f0d7",
                                               {"config.json", "model.safetensors", "preprocessor_config.json"}),
}

DIRECT = [  # (local path, url, algorithm, digest or None, size or None)
    ("aves/aves-base-bio.torchaudio.pt",
     "https://storage.googleapis.com/esp-public-files/ported_aves/aves-base-bio.torchaudio.pt", None, None, None),
    ("aves/aves-base-bio.torchaudio.model_config.json",
     "https://storage.googleapis.com/esp-public-files/ported_aves/aves-base-bio.torchaudio.model_config.json",
     None, None, None),
    ("animal2vec/animal2vec_large_pretrained_MeerKAT_240507.pt",
     "https://edmond.mpg.de/api/access/datafile/253220", "md5", "c0ae0cb16afd0501f00a5955fb6482ed", 5024620014),
    ("birdaves/birdaves-biox-large.torchaudio.pt",
     "https://storage.googleapis.com/esp-public-files/birdaves/birdaves-biox-large.torchaudio.pt", None, None,
     1261870749),
    ("birdaves/birdaves-biox-large.torchaudio.model_config.json",
     "https://storage.googleapis.com/esp-public-files/birdaves/birdaves-biox-large.torchaudio.model_config.json",
     None, None, 1000),
    # WhAM (Project CETI, NeurIPS 2025; VampNet fine-tuned on sperm-whale codas), Zenodo record 17633708,
    # CC-BY-NC-ND-4.0. Only the codec and the coarse model are needed for embeddings; the record's c2f.pth and
    # wavebeat.pth (generation only) are left out, which is why this is not a ZENODO entry.
    ("wham/coarse.pth", "https://zenodo.org/api/records/17633708/files/coarse.pth/content",
     "md5", "0c1194ac517cd969aee295a362f60761", 1343719071),
    ("wham/codec.pth", "https://zenodo.org/api/records/17633708/files/codec.pth/content",
     "md5", "478875644e1591ea771903c18e8b71c7", 600996465),
]

ZENODO = {  # local folder -> Zenodo record id (every file of the record, checked against Zenodo's md5)
    "dog2vec": "15494042",  # Dog2vec (fairseq HuBERT, Interspeech 2025), github.com/fispresent/dog2vec
}

GIT = {  # local folder -> (repository url, pinned commit): reference checkout of the model's code
    "wham/code": ("https://github.com/Project-CETI/wham", "00a8b787c040db23cd51ac4417481a09ac354985"),
}


def git_checkout(root: Path, folder: str, url: str, commit: str) -> list[download.Row]:
    """A checkout of `url` at `commit` in root/folder; ok when HEAD is that commit and no tracked file differs."""
    dest = root / folder

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(dest), *args], check=True, capture_output=True, text=True).stdout

    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", url, str(dest)], check=True)
    if subprocess.run(["git", "-C", str(dest), "cat-file", "-e", f"{commit}^{{commit}}"]).returncode:
        git("fetch", "-q", "origin", commit)
    git("checkout", "-q", "--detach", commit)
    head, dirty = git("rev-parse", "HEAD").strip(), git("status", "--porcelain", "--untracked-files=no").strip()
    size = sum((dest / f).stat().st_size for f in git("ls-files", "-z").split("\0") if f)
    return [(f"{folder}/", f"git:{url}@{commit[:10]}", size, f"git commit {head}" + (" (modified)" if dirty else ""),
             head == commit and not dirty)]


def main() -> None:
    """Download everything, or only the folders named on the command line (in that order), e.g.
    `download_models.py perch/perch_v2 birdaves`. DIRECT entries are named by their first path component."""
    jobs = {folder: ("hf", spec) for folder, spec in HF_REPOS.items()}
    for entry in DIRECT:
        jobs.setdefault(entry[0].split("/")[0], ("direct", []))[1].append(entry)
    jobs.update({folder: ("zenodo", record) for folder, record in ZENODO.items()})
    jobs.update({folder: ("git", spec) for folder, spec in GIT.items()})
    names = sys.argv[1:] or list(jobs)
    unknown = [n for n in names if n not in jobs]
    if unknown:
        sys.exit(f"unknown: {unknown}; choose from {list(jobs)}")
    rows = []
    for name in names:
        kind, spec = jobs[name]
        try:
            if kind == "hf":
                repo, commit, keep = spec
                rows += download.hf_repo(MODELS, name, repo, commit, keep)
            elif kind == "direct":
                for local, url, algorithm, expected, size in spec:
                    rows += download.direct(MODELS, local, url, algorithm, expected, size)
            elif kind == "git":
                rows += git_checkout(MODELS, name, *spec)
            else:
                rows += download.zenodo(MODELS, name, spec)
        except Exception as e:  # keep going; the failure is listed in MANIFEST.md
            print(f"FAILED {name}: {e}", flush=True)
            rows.append((name, kind, 0, f"error: {e}", False))
    download.write_manifest(MODELS, "Model weights", "Downloaded by `scripts/download_models.py` (HackaTUM2026 "
                            "repo) for `docs/audio-encoders-deep-research.md`. HF repos are pinned to the listed "
                            "commit.", rows)
    failures = [r for r in rows if not r[4]]
    print(f"done: {len(rows) - len(failures)} verified, {len(failures)} failed", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
