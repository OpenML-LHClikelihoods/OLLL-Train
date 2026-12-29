import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pymupdf as pdf
import yaml
from scipy.optimize import least_squares

parser = argparse.ArgumentParser(
    description="Extract digitized ATLAS expected polygons from the specified paper PDFs."
)
parser.add_argument("card", type=Path)
parser.add_argument("pdf", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()

# HEPData median id -> PDF page, filled experimental band, expected line.
DRAWINGS = {
    1393090: (39, 256, 259),
    1393088: (39, 122, 125),
    1393094: (40, 383, 386),
    648430: (20, 75, 76),
    1326618: (21, 181, 182),
    859707: (17, 207, 211),
}


def extract(card_path: Path, f: Path, target: Path):
    card = yaml.safe_load(card_path.read_text())
    a = card["analysis"]
    (ref,) = [r for r in card["official"] if r["convention"] == "expected"]
    if ref["process"] != card["bsm_process"] or ref.get("select", {}) != card["select"]:
        raise ValueError("Wrong physics selection")
    median = (card_path.parent / Path(ref["file"]).expanduser()).read_bytes()
    if (
        hashlib.sha256(median).hexdigest() != ref["sha256"]
        or json.loads(median)["doi"] != ref["doi"]
    ):
        raise ValueError("Unverified median")
    id = int(ref["url"].rstrip("/").split("/")[-2])
    if id not in DRAWINGS:
        raise ValueError(
            "No verified drawing indices for this table. Inspect the paper and verify the selection first."
        )
    n, i, j = DRAWINGS[id]
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        raise FileExistsError(target)
    doc = pdf.open(f)
    ds = doc[n - 1].get_drawings()

    def points(idx):
        items = ds[idx]["items"]
        assert all(item[0] == "l" for item in items)
        return np.array([items[0][1]] + [item[2] for item in items])

    m = points(j)
    ref = json.loads(median)
    r = np.array([[float(v[k][0]["value"]) for k in "xy"] for v in ref["values"]])
    # Figure 6 clips the low end of the numerical median at x = 150 GeV.
    if id == 859707:
        k = np.flatnonzero(r[:, 0] < 150)[0]
        r = np.vstack(
            [
                r[:k],
                [
                    150,
                    np.interp(
                        150, r[k - 1 : k + 1, 0][::-1], r[k - 1 : k + 1, 1][::-1]
                    ),
                ],
            ]
        )
    log = a == "1911.12606"
    if log:
        r[:, 1] = np.log(r[:, 1])
    slope = np.ptp(m, axis=0) / np.ptp(r, axis=0) * [1, -1]
    offset = m.min(axis=0) - (r * slope).min(axis=0)

    def diff(t):
        v = r * t[:2] + t[2:]

        def dist(x, y):
            d = x[:, None, :] - y[:-1]
            u = np.diff(y, axis=0)
            w = np.clip(
                np.sum(d * u, axis=2) / np.maximum(np.sum(u * u, axis=1), 1e-16), 0, 1
            )
            z = d - w[:, :, None] * u
            return z[np.arange(len(x)), np.sum(z * z, axis=2).argmin(axis=1)].flatten()

        return np.r_[dist(v, m), dist(m, v)]

    fit = least_squares(diff, np.r_[slope, offset])
    if not fit.success or max(abs(fit.fun)) > 0.1:
        raise ValueError(f"Check median calibration for {id}")
    xy = (points(i) - fit.x[2:]) / fit.x[:2]
    if log:
        xy[:, 1] = np.exp(xy[:, 1])
    print(
        id,
        len(m),
        len(r),
        fit.x,
        max(abs(fit.fun)),
        np.round([xy.min(axis=0), xy.max(axis=0)], 3),
    )
    meta = dict(
        doi=ref["doi"],
        source="https://arxiv.org/pdf/" + a,
        page=n,
        pdf_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        method="digitized vector polygon",
        sigma=1,
        log_y=log,
        drawing=i,
        median_drawing=j,
        scale_offset=fit.x.tolist(),
        max_coordinate_residual_pt=float(max(abs(fit.fun))),
        vertices=xy.round(5).tolist(),
    )
    with target.open("x") as stream:
        json.dump(meta, stream)
    print(target, hashlib.sha256(target.read_bytes()).hexdigest())


extract(args.card, args.pdf, args.output)
