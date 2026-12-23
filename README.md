# OLLL-Train

All you need to produce a new ML-likelihood: neural-network surrogates for
ATLAS SUSY-search negative-log-likelihoods (nLLs).

The two main pipeline stages:

- [`sampling/`](sampling/README.md) — MCMC data generation. Sample
  `(yields → nLL)` training rows from ATLAS `pyhf` workspaces. Entry point:
  `python sample.py parameters.yaml`.
- [`train/`](train/README.md) — the training pipeline. Turn sampled data into a
  model, then export it to ONNX. Entry point: `python run.py` (Hydra).

Workflow: `sampling/ → tables/ → train/data/ → train/ → train/runs/... → ONNX → hep_olll` (the OLLL adapter).

- `data/` — raw workspace tarballs, one per ATLAS analysis (keyed by arXiv ID); input to `sampling/`.
- `tables/` — `sampling/`'s default output directory: the per-run, per-scan result tables.
- `validation_onnx/` — the OLLL metadata schema template and a validation helper for exported ONNX files.
- `train/README.md` — full training + ONNX export documentation.
- `sampling/README.md` — full sampling documentation (cards, scan limits, parameters).

## Shared OLLL package

Keep OLLL and OLLL-Train side by side on the humberto branches. Run
`python -m pip install -r requirements.txt` from the train or sampling
directory in its respective environment. Both install OLLL in editable mode.

Validate a model with `python -m hep_olll.olllValidator model.onnx`.
The JSON and YAML templates live in OLLL/hep_olll and are available through
`importlib.resources.files("hep_olll")`.
