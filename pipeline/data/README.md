# pipeline/data

Datasets, manifests, class subsets and text sets (class descriptions, templates, LLM-generated descriptions): everything that defines *what* goes into the pipeline. Existing code: `scripts/build_manifest.py`, `make_class_subsets.py`, `make_animal_mix_configs.py`, `generate_llm_descriptions.py`; `src/hackatum/{manifest,datasets,text_sets,llm_descriptions}`; `analysis/dataset_inspection/`.

Rules for this folder: see `AGENTS.md`, D3. In short: all new data work lives here (`scripts/`, `reports/`,
`notebooks/`, `runs/`, `papers/`). Reusable code goes into `src/hackatum/`. Do not write into another stage's
folder.
