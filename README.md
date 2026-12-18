# OLLL-Train

All you need to produce a new ML-likelihood: neural-network surrogates for
ATLAS SUSY-search negative-log-likelihoods (nLLs).

The two main pipeline stages:

- [`sampling/`](sampling/README.md) — MCMC data generation. Sample
  `(yields → nLL)` training rows from ATLAS `pyhf` workspaces. Entry point:
  `python sample.py parameters.yaml`.
- [`train/`](train/README.md) — the training pipeline. Turn sampled data into a
  model, then export it to ONNX. Entry point: `python run.py` (Hydra).

Workflow: `sampling/ → tables/ → train/data/ → train/ → train/runs/... → ONNX → train/hep_olll` (the OLLL adapter).

- `data/` — raw workspace tarballs, one per ATLAS analysis (keyed by arXiv ID); input to `sampling/`.
- `tables/` — `sampling/`'s default output directory: the per-run, per-scan result tables.
- `validation_onnx/` — the OLLL metadata schema template and a validation helper for exported ONNX files.
- `train/README.md` — full training + ONNX export documentation.
- `sampling/README.md` — full sampling documentation (cards, scan limits, parameters).