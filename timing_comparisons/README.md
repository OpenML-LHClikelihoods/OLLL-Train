# ONNX and pyhf timing comparisons

Measure the observed profile NLL at μ = 1 on 100 distinct test rows per
model. Compare 100 individual ONNX predictions with one batch of 100 and
with pyhf model construction and fitting. The report separates first-pass
fits from retries and shows total time, mean time per row and speedup.

## Run the nine paper models

Use the [project environment](../README.md#shared-olll-package). Place the
nine ONNX files alongside their [validation cards](../validation_limits/cards/)
or set each card's model path. Extract the Zenodo datasets under a common
directory with one subdirectory per analysis. Each export needs the matching
`_base_test.npy` and `_columns.txt` files.

Start in `timing_comparisons/`. Set `data` to your extracted dataset directory.
Use a fresh `outputs/inference/` for a new run. The first step protects
existing measurements from being overwritten.

```bash
data=/path/to/extracted/datasets
cards=../validation_limits/cards
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
python benchmark_inference.py "$data" "$cards"/*.yaml
python benchmark_batches.py "$data"
python benchmark_rates.py
for file in "$cards"/*.yaml; do
    name=${file##*/}
    ALL_MISMATCHES=1 python check_sampler_fits.py "${name%.yaml}"
done
python benchmark_report.py
```

## Results

Git ignores `outputs/`. Open `outputs/inference/benchmark.pdf` for the full
report or `benchmark.png` for the main table. Run only `python benchmark_report.py`
to rebuild the report from completed measurements.

| Script | What it measures or checks | Main files |
| --- | --- | --- |
| benchmark_inference.py | pyhf and ONNX on identical inputs, seed 1804 | paired.csv, per-model CSV and JSON |
| benchmark_batches.py | 31 alternating single and batch passes after warm-up | onnx_repeats.csv |
| benchmark_rates.py | Expected bin counts at the initial fit point | initial_counts.csv |
| check_sampler_fits.py | Sampling backend checks on selected rows | Per-model TSV |
| benchmark_report.py | Time in seconds, speedups, retries and NLL differences | summary.csv, timings.csv, counts.csv, sampler_check.csv |

The timed pyhf fits use PyTorch on CPU in double precision with SciPy SLSQP.
The separate Spey checks use TensorFlow and SLSQP on rows with an absolute
NLL difference above 0.01 and selected controls. These checks are excluded
from timing. Batch gain divides the time for 100 single ONNX calls by the
time for one batch. Speedup over pyhf divides total pyhf time by the
corresponding ONNX time. Batch time per row is amortized.
