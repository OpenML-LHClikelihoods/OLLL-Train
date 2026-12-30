"""Paired single-sample CPU timings for the nine paper models."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter_ns

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["SPEY_CHECKUPDATE"] = "OFF"

import numpy as np
import pyhf

from benchmark_paths import OUTPUT

# isort: split
from inputs import direction, pair, resolve
from locations import load_card
from physics import matched
from runner import adapter


def number(x):
    """Keep CSV precision and use scientific notation outside the central range."""
    x = float(x)
    if 0 < abs(x) <= 0.01 or abs(x) >= 100:
        return np.format_float_scientific(float(x), trim="-")
    return str(float(x))


def benchmark(card, root, out, seed):
    card = Path(card)
    base = load_card(card)
    model = Path(base["model"])
    c = resolve(base, model, [])
    prefix = model.stem.replace("_msv0.0.1", "")
    (file,) = root.glob("*/" + prefix + "_base_test.npy")
    cols = file.with_name(prefix + "_columns.txt").read_text().splitlines()
    keys = [
        k for k, _ in c["obs_yields"] if k.rsplit("-", 1)[0] not in c["remove_channels"]
    ]
    assert cols[:-8] == keys and cols[-5] == "nLL_obs_mu1"
    data = np.load(file, mmap_mode="r", allow_pickle=False)
    assert data.shape[1] == len(cols)
    rng = np.random.default_rng(seed)
    # A chain may revisit the same yields. Keep the first 101 unique vectors.
    ids = []
    seen = set()
    for i in rng.permutation(len(data)):
        row = data[i]
        key = tuple(row[:-8])
        if key in seen:
            continue
        seen.add(key)
        ids.append(int(i))
        if len(ids) == 101:
            break
    assert len(ids) == 101
    rows = data[ids].astype(float)
    assert np.isfinite(rows).all()
    bg = pair(None, c)[0]
    signal = {ch["name"]: [0.0] * len(ch["data"]) for ch in bg["observations"]}
    centers, _ = direction(signal, c)
    bins = [k.rsplit("-", 1) for k in keys]
    nn = adapter(str(model))
    assert list(nn.srOrder) == keys

    def predict(total):
        return float(nn.predict(total, yields_are_signal_yields=False)["nll_obs_1"])

    def profile(total):
        start = perf_counter_ns()
        for (name, idx), value in zip(bins, np.subtract(total, centers)):
            signal[name][int(idx)] = float(value)
        ws = pyhf.Workspace(matched(bg, signal, c), validate=False)
        pdf = ws.model(validate=False)
        obs = ws.data(pdf)
        ready = perf_counter_ns()
        tries = 0
        for scale in (1.0, 0.5, 0.0):
            try:
                kwargs = {}
                if tries:
                    kwargs["init_pars"] = pyhf.infer.mle.fixed_poi_fit(
                        scale, obs, pdf
                    ).tolist()
                _, n = pyhf.infer.mle.fixed_poi_fit(
                    1.0, obs, pdf, return_fitted_val=True, **kwargs
                )
                value = float(n) / 2
                if np.isfinite(value):
                    break
            except pyhf.exceptions.FailedMinimization:
                pass
            tries += 1
        else:
            raise RuntimeError("No converged fit")
        end = perf_counter_ns()
        return value, ready - start, end - ready, tries

    inputs = rows[:, :-8].tolist()
    profile(inputs[0])
    for _ in range(10):
        predict(inputs[0])
    timed = []
    for x in inputs[1:]:
        t = perf_counter_ns()
        y = predict(x)
        timed.append((y, perf_counter_ns() - t))
    assert np.isfinite(timed).all()
    info = {
        "model": model.name,
        "dataset": file.name,
        "seed": seed,
        "rows": ids[1:],
        "warmup": ids[0],
        "uncertainty": c["sig_rel_unc"],
        "bins": keys,
        "centers": centers,
    }
    (out / (card.stem + ".json")).write_text(json.dumps(info, indent=2))
    with (out / (card.stem + ".csv")).open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "row",
                "onnx_nll",
                "pyhf_nll",
                "dataset_nll",
                "onnx_s",
                "build_s",
                "fit_s",
                "retries",
            ]
        )
        for j, x in enumerate(inputs[1:], 1):
            nll, build, fit, retries = profile(x)
            y, ns = timed[j - 1]
            writer.writerow(
                [
                    ids[j],
                    y,
                    nll,
                    rows[j, -5],
                    number(ns / 1e9),
                    number(build / 1e9),
                    number(fit / 1e9),
                    retries,
                ]
            )
            fp.flush()
            if j % 10 == 0:
                print(card.stem, j, flush=True)


def report(cards, root, out):
    """Verify sample alignment and make an auditable summary without refitting."""
    summaries = []
    paired = []
    for card in cards:
        name = card.stem
        info = json.loads((out / f"{name}.json").read_text())
        (file,) = root.glob("*/" + info["dataset"])
        data = np.load(file, mmap_mode="r", allow_pickle=False)
        with (out / f"{name}.csv").open() as fp:
            measured = list(csv.DictReader(fp))
        ids = [int(r["row"]) for r in measured]
        if ids != info["rows"] or len(set(ids)) != 100 or info["warmup"] in ids:
            raise ValueError(f"Incomplete or misaligned run: {name}")

        def column(key, measured=measured, name=name):
            values = np.array([float(r[key]) for r in measured])
            if not np.isfinite(values).all():
                raise ValueError(f"{name}: nonfinite {key}")
            return values

        rows = data[ids]
        np.testing.assert_array_equal(rows[:, -5], column("dataset_nll"))
        assert len(np.unique(rows[:, :-8], axis=0)) == 100
        for r, row in zip(measured, rows):
            paired.append(
                dict(
                    card=name,
                    **r,
                    signal_yields=json.dumps((row[:-8] - info["centers"]).tolist()),
                )
            )
        onnx = column("onnx_s").sum()
        fit = column("fit_s").sum()
        build = column("build_s").sum()
        total = fit + build
        diff = abs(column("pyhf_nll") - column("dataset_nll"))
        summaries.append(
            {
                "card": name,
                "model": info["model"],
                "dataset": info["dataset"],
                "n": len(ids),
                "onnx_total_s": onnx,
                "onnx_avg_s": onnx / len(ids),
                "pyhf_total_s": total,
                "pyhf_avg_s": total / len(ids),
                "speedup": total / onnx,
                "pyhf_fit_total_s": fit,
                "pyhf_fit_avg_s": fit / len(ids),
                "fit_speedup": fit / onnx,
                "pyhf_build_total_s": build,
                "rows_retried": int((column("retries") > 0).sum()),
                "pyhf_vs_saved_abs_gt_001": int((diff > 0.01).sum()),
                "pyhf_vs_saved_max_abs": diff.max(),
                "onnx_vs_pyhf_median_abs": np.median(
                    abs(column("onnx_nll") - column("pyhf_nll"))
                ),
            }
        )
    for filename, records in [("summary.csv", summaries), ("paired.csv", paired)]:
        with (out / filename).open("w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=records[0].keys())
            w.writeheader()
            for record in records:
                w.writerow(
                    {
                        k: number(v) if k.endswith(("_s", "speedup")) else v
                        for k, v in record.items()
                    }
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", type=Path)
    p.add_argument("cards", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--seed", type=int, default=1804)
    p.add_argument(
        "--report-only",
        action="store_true",
        help="Read completed measurements and generate summary.csv and paired.csv",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        for card in args.cards:
            if (args.out / (card.stem + ".csv")).exists():
                p.error(
                    f"Existing times for {card.stem}. Use a fresh --out directory or --report-only."
                )
        pyhf.set_backend("pytorch", precision="64b")
        for card in args.cards:
            benchmark(card, args.datasets, args.out, args.seed)
    report(args.cards, args.datasets, args.out)
