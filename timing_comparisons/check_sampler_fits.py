"""Recheck selected benchmark rows with the sampling pipeline's Spey backend."""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="-1", SPEY_CHECKUPDATE="OFF", SPEY_OPTIMISER="scipy"
)
import csv
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyhf
import scipy.optimize
import spey

from benchmark_paths import CARDS, OUTPUT

# isort: split
from inputs import pair, resolve
from locations import load_card
from physics import WorkspaceInterpreter, build_signal_modifiers


def check(name, folder, full):
    base = load_card(CARDS / (name + ".yaml"))
    c = resolve(base, Path(base["model"]), [])
    bg = pair(None, c)[0]
    info = json.loads((folder / (name + ".json")).read_text())
    with (folder / "paired.csv").open() as fp:
        rows = [r for r in csv.DictReader(fp) if r["card"] == name]

    def gap(row):
        return abs(float(row["pyhf_nll"]) - float(row["dataset_nll"]))

    selected = [max(rows, key=gap), min(rows, key=gap)]
    selected.extend(r for r in rows if int(r["retries"]) or (full and gap(r) > 0.01))
    factory = spey.get_backend("pyhf")
    dest = folder / (name + ".sampler.tsv")
    done = set()
    if dest.exists():
        with dest.open() as fp:
            done = {r["row"] for r in csv.DictReader(fp, delimiter="\t")}
    with dest.open("a") as fp:
        for r in selected:
            if r["row"] in done:
                continue
            sig = {ch["name"]: [0.0] * len(ch["data"]) for ch in bg["observations"]}
            for k, v in zip(info["bins"], json.loads(r["signal_yields"]), strict=True):
                a, i = k.rsplit("-", 1)
                sig[a][int(i)] = v
            w = WorkspaceInterpreter(bg)
            for key, values in sig.items():
                arr = np.array(values)
                w.inject_signal(
                    key, arr, modifiers=build_signal_modifiers(arr, c["sig_rel_unc"])
                )
            for key in c["remove_channels"]:
                w.remove_channel(key)
            t = time.perf_counter()
            sigpatch = w.make_patch()
            stat = factory(
                background_only_model=w.background_only_model, signal_patch=sigpatch
            )
            stat.backend.manager.backend = "tensorflow"
            fits = []
            original = scipy.optimize.minimize

            def record(*args, original=original, fits=fits, **kwargs):
                result = original(*args, **kwargs)
                fits.append(
                    (kwargs.get("method"), result.success, result.message, result.nit)
                )
                return result

            with patch.object(scipy.optimize, "minimize", record):
                n = float(stat.likelihood(poi_test=1.0, expected="observed"))
            result = {
                key: r[key]
                for key in ["card", "row", "retries", "dataset_nll", "pyhf_nll"]
            }
            result.update(
                sampler_nll=n,
                backend=pyhf.tensorlib.name,
                precision=pyhf.tensorlib.precision,
                fit_status=str(fits),
                success=bool(fits) and all(f[1] for f in fits) and np.isfinite(n),
                seconds=time.perf_counter() - t,
            )
            writer = csv.DictWriter(fp, fieldnames=result.keys(), delimiter="\t")
            if not fp.tell():
                writer.writeheader()
            writer.writerow(result)
            fp.flush()
            print(result, flush=True)
            done.add(r["row"])


if __name__ == "__main__":
    for name in sys.argv[1:]:
        check(name, OUTPUT, os.environ.get("ALL_MISMATCHES") == "1")
