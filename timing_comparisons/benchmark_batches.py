"""Time single and batched predictions on the saved benchmark rows."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from hep_olll.nnPreprocessing import (
    postprocess_nLLs,
    postprocess_nLLs_errors,
    preprocess_features,
)

from benchmark_paths import CARDS, OUTPUT

# isort: split
from locations import load_card
from runner import adapter

from benchmark_inference import number


def batch(nn, totals):
    """Run one forward pass and reconstruct the same four NLLs and errors."""
    m = nn.onnxMeta
    config = m["run_config"]["data"]
    features = preprocess_features(
        np.asarray(totals),
        trafos=config["trafos"],
        mean=np.asarray(m["featureMeans"][: len(nn.srOrder)]),
        std=np.asarray(m["featureErrors"][: len(nn.srOrder)]),
    )[0]
    session = nn.regressor["session"]
    raw = session.run(None, {"features": features.astype(np.float32)})[0].astype(
        np.float64
    )
    assert raw.shape == (len(totals), 8)
    transforms = config["nLL_trafos"]
    # OLLL's per-output transform indexes outputs on the first axis.
    per_output = isinstance(transforms, dict) and "per_output" in transforms
    central, errors = raw[:, :4], raw[:, 4:]
    if per_output:
        central, errors = central.T, errors.T
    args = {"mean": m["nllMeans"], "std": m["nllErrors"], "trafos": transforms}
    delta = postprocess_nLLs(central, **args)
    sigma = postprocess_nLLs_errors(errors, central, eps=1e-5, **args)
    if per_output:
        delta, sigma = delta.T, sigma.T
    baseline = [
        m[k] for k in ("nLL_exp_mu0", "nLL_obs_mu0", "nLLA_exp_mu0", "nLLA_obs_mu0")
    ]
    return delta + baseline, sigma


def run(name, root, folder, subset="all"):
    info = json.loads((folder / (name + ".json")).read_text())
    model = Path(load_card(CARDS / (name + ".yaml"))["model"])
    assert model.name == info["model"]
    nn = adapter(str(model))
    assert nn.regressor["session"].get_providers() == ["CPUExecutionProvider"]
    assert list(nn.srOrder) == info["bins"]
    (file,) = root.glob("*/" + info["dataset"])
    data = np.load(file, mmap_mode="r")
    ids = info["rows"]
    with (folder / (name + ".csv")).open() as fp:
        measured = list(csv.DictReader(fp))
    assert [int(r["row"]) for r in measured] == ids and len(ids) == 100
    if subset != "all":
        measured = [
            r for r in measured if (int(r["retries"]) > 0) == (subset == "retried")
        ]
        ids = [int(r["row"]) for r in measured]
        if len(ids) == 0 or len(ids) == 100:
            return []
    inputs = data[ids, :-8].astype(float).tolist()

    def single():
        return [nn.predict(x, yields_are_signal_yields=False) for x in inputs]

    ref = single()
    np.testing.assert_allclose(
        [r["nll_obs_1"] for r in ref],
        [float(r["onnx_nll"]) for r in measured],
        rtol=0,
        atol=1e-8,
    )
    nll, errors = batch(nn, inputs)
    nref = np.array(
        [
            [r[k] for k in ("nll_exp_1", "nll_obs_1", "nllA_exp_1", "nllA_obs_1")]
            for r in ref
        ]
    )
    sref = np.array(
        [
            [r[k] for k in ("sigma_exp", "sigma_obs", "sigma_expA", "sigma_obsA")]
            for r in ref
        ]
    )
    diff = np.max(abs(nll - nref), axis=0)
    np.testing.assert_allclose(nll, nref, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(errors, sref, rtol=1e-4, atol=1e-4)
    for _ in range(5):
        single()
        batch(nn, inputs)
    times = []
    for i in range(31):
        result = {}
        for size in [1, 100] if i % 2 == 0 else [100, 1]:
            start = perf_counter_ns()
            if size == 1:
                pred = single()
            else:
                pred = batch(nn, inputs)
            result[size] = (perf_counter_ns() - start) * 1e-9
            del pred
        times.append(result)
    print(name, diff, np.median([[t[1], t[100]] for t in times], axis=0), flush=True)
    return [
        {
            "card": name,
            "subset": subset,
            "n": len(ids),
            "repeat": i + 1,
            "single_total_s": number(t[1]),
            "batch_total_s": number(t[100]),
            "max_abs_obs_nll_difference": diff[1],
            "max_abs_nll_difference": diff.max(),
            "max_abs_sigma_difference": np.max(abs(errors - sref)),
        }
        for i, t in enumerate(times)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", type=Path)
    p.add_argument("--out", type=Path, default=OUTPUT)
    args = p.parse_args()
    rows = []
    for card in sorted(CARDS.glob("*.yaml")):
        for subset in ["all", "first_pass", "retried"]:
            rows.extend(run(card.stem, args.datasets, args.out, subset))
    with (args.out / "onnx_repeats.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
