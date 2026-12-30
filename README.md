# OLLL-Train

All you need to produce a new neural-network surrogate for a full statistical model (currently ATLAS pyhf models).

The two main pipeline stages:

- [`sampling/`](sampling/README.md) — MCMC data generation. Sample
  `(yields → nLL)` training rows from ATLAS `pyhf` workspaces. Entry point:
  `python sample.py parameters.yaml`.
- [`train/`](train/README.md) — the training pipeline. Turn sampled data into a
  model, then export it to ONNX. Entry point: `python run.py` (Hydra).

Use [physics validation](validation_limits/README.md) to compare published ONNX models with the original and training-matched pyhf likelihoods and ATLAS exclusion contours.
See the [per-model commands](validation_limits/README.md#run-one-model) to run each paper export.

See [timing comparisons](timing_comparisons/README.md) for ONNX and pyhf inference benchmarks.

Workflow: `sampling/ → tables/ → train/data/ → train/ → train/runs/... → ONNX → hep_olll` (the OLLL adapter).

- `data/` — raw workspace tarballs, one per ATLAS analysis (keyed by arXiv ID); input to `sampling/`.
- `tables/` — `sampling/`'s default output directory: the per-run, per-scan result tables.
- `train/README.md` — full training + ONNX export documentation.
- `sampling/README.md` — full sampling documentation (cards, scan limits, parameters).

## Shared OLLL package

Keep OLLL and OLLL-Train side by side on the humberto branches. Run
`python -m pip install -r requirements.txt` from the train or sampling
directory in its respective environment. Both install OLLL in editable mode.

Validate a model with `python -m hep_olll.olllValidator model.onnx`.
The JSON and YAML templates live in OLLL/hep_olll and are available through
`importlib.resources.files("hep_olll")`.

## Shared regression tests

With the OLLL editable installation active, run the suite from either
repository. It uses synthetic ONNX graphs and requires no training data.

```bash
python -m unittest discover -s hep_olll.tests -v
```

The tests live in `OLLL/hep_olll/tests/`. To run only the metadata checks,
use `python -m unittest hep_olll.tests.test_metadata -v`.
