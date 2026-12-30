"""Record expected bin counts at the starting point for each fixed-POI fit."""

import csv
import json
from pathlib import Path

import numpy as np
import pyhf

from benchmark_paths import CARDS, OUTPUT

# isort: split
from inputs import pair, resolve
from locations import load_card
from physics import matched


def rates(card, out):
    c = load_card(card)
    c = resolve(c, Path(c["model"]), [])
    bg = pair(None, c)[0]
    sig = {ch["name"]: [0.0] * len(ch["data"]) for ch in bg["observations"]}
    info = json.loads((out / (card.stem + ".json")).read_text())
    with (out / "paired.csv").open() as fp:
        rows = [r for r in csv.DictReader(fp) if r["card"] == card.stem]
    assert [int(r["row"]) for r in rows] == info["rows"]

    def initial():
        model = pyhf.Workspace(matched(bg, sig, c), validate=False).model(
            validate=False
        )
        x = model.config.suggested_init()
        x[model.config.poi_index] = 1.0
        keys = [
            f"{k}-{i}"
            for k in model.config.channels
            for i in range(model.config.channel_nbins[k])
        ]
        return keys, model.expected_actualdata(x)

    keys, bkg = initial()
    # At nominal nuisance values the luminosity is one and the signal
    # systematic shift vanishes. Confirm linearity against an injected row.
    signals = np.array([json.loads(r["signal_yields"]) for r in rows])
    counts = signals[:, [info["bins"].index(k) for k in keys]] + bkg
    j = counts.min(axis=1).argmin()
    for key, value in zip(info["bins"], signals[j], strict=True):
        name, i = key.rsplit("-", 1)
        sig[name][int(i)] = float(value)
    injected_keys, actual = initial()
    assert injected_keys == keys
    np.testing.assert_allclose(actual, counts[j], atol=1e-9)
    for r, values in zip(rows, counts, strict=True):
        yield {
            "card": card.stem,
            "row": r["row"],
            "min_expected": float(values.min()),
            "min_bin": keys[values.argmin()],
            "nonpositive_bins": int((values <= 0).sum()),
            "retried": int(r["retries"]) > 0,
        }


if __name__ == "__main__":
    out = OUTPUT
    rows = [r for card in sorted(CARDS.glob("*.yaml")) for r in rates(card, out)]
    with (out / "initial_counts.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
