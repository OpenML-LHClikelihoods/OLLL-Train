"""Expected 95% CLs exclusion bands from saved pyhf Asimov profiles."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.tri import Triangulation
from scipy.special import log_ndtr

from compressed import SplittingMesh
from inputs import digest
from locations import load_card
from plots import MODES


def quantiles(q_asimov: float) -> np.ndarray:
    """Background-only -2,-1,0,+1,+2 sigma CLs, pyhf normal convention."""
    if not np.isfinite(q_asimov) or q_asimov < 0:
        raise ValueError("Invalid Asimov test statistic")
    n = np.arange(-2.0, 3.0)
    return np.exp(log_ndtr(n - np.sqrt(q_asimov)) - log_ndtr(n))


def clip(vertices: np.ndarray, column: int) -> np.ndarray:
    """Clip a convex polygon against a linearly interpolated nonnegative field."""
    inside = vertices[:, column] >= 0
    if inside.all():
        return vertices
    result = []
    for a, b in zip(np.roll(vertices, 1, axis=0), vertices, strict=True):
        if (a[column] >= 0) != (b[column] >= 0):
            result.append(a + a[column] / (a[column] - b[column]) * (b - a))
        if b[column] >= 0:
            result.append(b)
    return np.asarray(result).reshape(-1, vertices.shape[1])


def polygons(coords, triangles, lo, hi, alpha):
    """Intersect each supported triangle with CLs_low <= alpha <= CLs_high."""
    v = np.column_stack((coords, alpha - lo, hi - alpha))
    for t in triangles:
        if not np.isfinite(v[t]).all():
            continue
        poly = clip(clip(v[t], 2), 3)
        if len(poly) >= 3:
            yield poly[:, :2]


def atlas_band(config: dict, report: dict):
    """Require the same verified median, process and figure as the contours."""
    for ref in config.get("official", []):
        if (
            ref["convention"] != "expected"
            or report["hashes"].get(ref["file"]) != ref["sha256"]
        ):
            continue
        if not ref.get("band_file"):
            continue
        path = Path(ref["band_file"])
        try:
            raw = path.read_bytes()
            checksum = digest(raw)
            if ref.get("band_sha256") and checksum != ref["band_sha256"]:
                raise ValueError("SHA256 mismatch")
            data = json.loads(raw)
            if (
                not isinstance(data, dict)
                or data["doi"] != ref["doi"]
                or data["sigma"] != 1
                or data["log_y"] != ref.get("delta_mass", False)
            ):
                raise ValueError("Wrong reference, sigma or axis")
            coords = np.asarray(data["vertices"], dtype=float)
            if (
                coords.ndim != 2
                or coords.shape[1] != 2
                or len(coords) < 3
                or not np.isfinite(coords).all()
                or (data["log_y"] and (coords[:, 1] <= 0).any())
            ):
                raise ValueError("Invalid polygon")
            return dict(
                data, vertices=coords.tolist(), figure=ref["figure"], sha256=checksum
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            message = f"Skipping optional band {path}: {exc}"
            warnings = report.setdefault("warnings", [])
            if message not in warnings:
                warnings.append(message)
                print(message)
    return None


def apply_band_card(report: dict, path: Path) -> None:
    """Use updated band paths only for an identical saved median and process."""
    card = load_card(path)
    config = report["config"]
    for key in ("analysis", "bsm_process", "select", "masses", "alpha"):
        if card[key] != config[key]:
            raise ValueError(f"Band card differs from completed run in {key}")
    for ref in config.get("official", []):
        if ref["convention"] != "expected":
            continue
        matches = [
            r
            for r in card.get("official", [])
            if all(
                r.get(k) == ref.get(k)
                for k in (
                    "doi",
                    "convention",
                    "figure",
                    "process",
                    "select",
                    "sha256",
                    "delta_mass",
                )
            )
        ]
        if len(matches) != 1:
            raise ValueError("Band card does not match the saved expected reference")
        for key in ("band_file", "band_sha256"):
            ref[key] = matches[0].get(key)


def write_bands(out: Path, report: dict, rows: list, contours: dict) -> None:
    """Export quantiles and a separate plot, preserving the central comparison."""
    config = report["config"]
    alpha = config["alpha"]
    records = []
    for r in rows:
        for kind in ("original", "matched"):
            if kind not in r:
                continue
            for mode, key in [("prior", "A_exp"), ("posterior", "A_obs")]:
                q = r[kind]["profiles"][key]["q"]
                records.append(
                    dict(
                        name=r["name"],
                        x=r["x"],
                        y=r["y"],
                        model=kind,
                        expectation=mode,
                        q_asimov=q,
                        **dict(
                            zip(
                                ["minus2", "minus1", "median", "plus1", "plus2"],
                                quantiles(q),
                                strict=True,
                            )
                        ),
                    )
                )
    if not records:
        return
    frame = pd.DataFrame(records)
    frame.to_csv(out / "expected_bands.csv", index=False)
    ref = atlas_band(config, report)
    meta = {
        "alpha": alpha,
        "atlas": ref,
        "quantiles": records,
        "coordinates": config["masses"],
    }
    (out / "expected_bands.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False)
    )
    if report.get("selection") or len(rows) < 3:
        return
    x, y = np.array([(r["x"], r["y"]) for r in rows]).T
    valid = (x > y) & (y >= 0)
    indices = np.flatnonzero(valid)
    splitting = config["masses"] == ["mN2", "mN1"]
    coords = np.column_stack(
        (x[valid], np.log(x[valid] - y[valid]) if splitting else y[valid])
    )
    if len(coords) < 3 or np.linalg.matrix_rank(coords - coords[0]) < 2:
        return
    if splitting:
        mesh = SplittingMesh(x, y)
        triangles = mesh.mesh.triangles[~mesh.unsupported]
    else:
        mesh = Triangulation(x, y)
        triangles = mesh.triangles[valid[mesh.triangles].all(axis=1)]
        coords = np.column_stack((x, y))
        indices = np.arange(len(x))
    names = [rows[i]["name"] for i in indices]
    fig, axes = plt.subplots(
        2, len(MODES), figsize=(17, 9), layout="constrained", sharex=True, sharey=True
    )
    for col, mode in enumerate(MODES):
        curves = contours[mode]
        for row, kind in enumerate(["original", "matched"]):
            ax = axes[row, col]
            label = "Full pyhf" if row == 0 else "Matched pyhf"
            ax.set_title(
                label + "   •   " + MODES[mode],
                loc="left",
            )
            observed = mode == "observed"
            if not observed:
                local = (
                    frame[(frame.model == kind) & (frame.expectation == mode)]
                    .set_index("name")
                    .reindex(names)
                )
                for sigma, color in [(2, "#deebf7"), (1, "#8bbde1")]:
                    patches = list(
                        polygons(
                            coords,
                            triangles,
                            local[f"minus{sigma}"].values,
                            local[f"plus{sigma}"].values,
                            alpha,
                        )
                    )
                    if patches:
                        ax.add_collection(
                            PolyCollection(
                                patches,
                                facecolors=color,
                                edgecolors="none",
                                antialiased=False,
                                label=f"pyhf ±{sigma}σ",
                            )
                        )
                if ref and "official" in curves:
                    u, v = np.array(ref["vertices"]).T
                    if ref["log_y"]:
                        v = np.log(v) if splitting else u - v
                    ax.fill(
                        u,
                        v,
                        facecolor="#f5b63755",
                        edgecolor="#b27c18",
                        lw=0.6,
                        hatch="///",
                        label="ATLAS ±1σ (digitized)",
                    )
            for which, color, ls, text in [
                (kind, "#12548e", "--", "pyhf observed" if observed else "pyhf median"),
                (
                    "official",
                    "black",
                    "-",
                    "ATLAS observed" if observed else "ATLAS expected",
                ),
                ("onnx", "#be283a", "-", "ONNX"),
            ]:
                if which == "onnx" and kind == "original":
                    continue
                for j, p in enumerate(curves.get(which, [])):
                    u, v = np.array(p).T
                    ax.plot(
                        u,
                        np.log(u - v) if splitting else v,
                        color=color,
                        ls=ls,
                        lw=1.7,
                        label=text if j == 0 else None,
                    )
            ax.scatter(*coords.T, s=4, c="#444444", alpha=0.32)
            ax.grid(alpha=0.12)
            ax.legend(fontsize=8, framealpha=0.9, loc="best")
            if splitting:
                ticks = np.array([1, 1.5, 2, 3, 5, 10, 15, 25, 40, 60])
                bottom, top = ax.get_ylim()
                ticks = ticks[(np.log(ticks) >= bottom) & (np.log(ticks) <= top)]
                ax.set_yticks(np.log(ticks), labels=[f"{v:g}" for v in ticks])
            if col == 0:
                ax.set_ylabel(
                    "Mass splitting [GeV]"
                    if splitting
                    else config["masses"][1] + " [GeV]"
                )
            if row == 1:
                ax.set_xlabel(
                    r"$m(\tilde{\chi}^{\pm}_1)=m(\tilde{\chi}^0_2)$ [GeV]"
                    if config["select"].get("kind", "").startswith("WinoBino")
                    else config["masses"][0] + " [GeV]"
                )
    title = config["source"]["analysis_id"] + "   •   " + config["bsm_process"]
    if ref:
        title += "   •   Fig. " + ref["figure"]
    if config["sig_rel_unc"]:
        title += f"   •   Matched signal uncertainty {config['sig_rel_unc']:.0%}"
    fig.suptitle(f"{title}   •   {100 * (1 - alpha):g}% CL exclusion")
    if "official" in contours["prior"] and "expected" in [
        r["convention"] for r in config.get("official", [])
    ]:
        fig.supxlabel(
            "ATLAS expected reference shown in both expected columns. Fit convention unspecified.",
            fontsize=9,
        )
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"expected_bands.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument(
        "--card", type=Path, help="Refresh optional band paths for an existing run"
    )
    args = parser.parse_args()
    for out in args.directories:
        report = json.loads((out / "report.json").read_text())
        if report.get("status") not in ("complete", "failed fits"):
            raise SystemExit(f"Wait for validation to finish in {out}")
        if args.card:
            apply_band_card(report, args.card)
        write_bands(
            out,
            report,
            json.loads((out / "results.json").read_text()),
            json.loads((out / "boundaries.json").read_text()),
        )
        print(out, flush=True)
