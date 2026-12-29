"""Mass-grid comparisons and piecewise-linear exclusion boundaries."""

import json
from itertools import combinations, pairwise

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import tri
from scipy.spatial import cKDTree

from compressed import SplittingMesh, uses_splitting, splitting_labels, splitting_ticks

MODES = {
    "prior": "A priori expected",
    "posterior": "A posteriori expected",
    "observed": "Observed",
}
STYLES = {
    "official": ("ATLAS", "black", "-"),
    "matched": ("Matched pyhf", "#1662ac", "--"),
    "onnx": ("ONNX", "#d32f39", "-"),
    "original": ("Full pyhf", "#676767", ":"),
}


def samples(paths: list) -> np.ndarray:
    """Sample paths at intervals of at most one GeV for nearest-boundary distances."""
    return np.vstack(
        [
            np.linspace(a, b, 1 + max(1, int(np.ceil(np.linalg.norm(b - a)))))
            for path in paths
            for a, b in pairwise(path)
        ]
    )


def render(
    out, c: dict, grid: list, rows: list, refs: dict, full_grid: bool = True
) -> dict:
    alpha = c["alpha"]
    flat = pd.json_normalize(rows)
    flat.to_csv(out / "results.csv", index=False)
    x, y = flat.x.to_numpy(), flat.y.to_numpy()
    xy = np.column_stack((x, y))
    ok = (x > y) & (y >= 0)
    compressed = uses_splitting(c)
    mesh = None
    if full_grid and len(x) > 2 and np.linalg.matrix_rank(xy - xy[0]) == 2:
        if compressed:
            coords = np.column_stack((x[ok], np.log(x[ok] - y[ok])))
            if len(coords) > 2 and np.linalg.matrix_rank(coords - coords[0]) == 2:
                mesh = SplittingMesh(x, y)
        else:
            mesh = tri.Triangulation(x, y)
    failures = {r["name"]: r["errors"] for r in rows if r["errors"]}
    summary = dict(
        interpolation="normalized mass and log splitting, linear CLs inside convex hull"
        if compressed
        else "linear CLs in mass plane",
        failures=failures,
        extrapolated=[r["name"] for r in rows if r.get("onnx", {}).get("outside")],
        agreement={},
        distance_GeV={},
        native_max_abs={},
        nonphysical={},
        disagreements={},
        offset_convention="Maximum absolute predicted 2 delta NLL at zero signal",
    )
    summary["profile_offsets"] = {
        key: max(
            (abs(r["onnx"]["profiles"][key]["offset"]) for r in rows if "onnx" in r),
            default=None,
        )
        for key in ("obs", "exp", "A_obs", "A_exp")
    }
    for kind in ["matched", "original", "onnx"]:
        summary["nonphysical"][kind] = [
            r["name"]
            for r in rows
            if kind in r and any(p["nonphysical"] for p in r[kind]["profiles"].values())
        ]
        errors = [
            abs(r[kind][k] - v)
            for r in rows
            for k, v in r.get(kind, {}).get("native", {}).items()
        ]
        if errors:
            summary["native_max_abs"][kind] = max(errors)

    def panels(titles):
        fig, axes = plt.subplots(
            1,
            len(titles),
            figsize=(4.6 * len(titles), 4.1),
            layout="constrained",
            squeeze=False,
        )
        for ax, title in zip(axes[0], titles):
            ax.set_title(title, loc="left", weight="bold")
            ax.grid(alpha=0.16)
            ax.tick_params(direction="in", top=True, right=True)
        return fig, axes[0]

    def mass(ax):
        labels = {
            "mst": r"$m_{\tilde{\tau}}$",
            "mn2": r"$m_{\tilde{\chi}^0_1}$",
            "mN1": r"$m_{\tilde{\chi}^0_1}$",
            "mN2": r"$m_{\tilde{\chi}^0_2}$",
        }
        a, b = [labels.get(m, m) + " [GeV]" for m in c["masses"]]
        ax.set(xlabel=a, ylabel=b)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=180)
        plt.close(fig)

    def values(kind, mode):
        return np.array([r.get(kind, {}).get(mode, np.nan) for r in rows])

    process = {
        "Staus_LR": "Direct stau pairs (L + R)",
        "WinoBino_MllWeight": "Wino–bino (opposite signs)",
        "WinoBino_noWeight": "Wino–bino (same signs)",
    }
    selection = next(iter(c["select"].values()), c["bsm_process"])
    title = process.get(selection, selection)
    wino = selection in ("WinoBino_noWeight", "WinoBino_MllWeight")
    slepton = compressed and c["masses"] == ["mL", "mN1"]
    if slepton:
        title = "Degenerate sleptons"
    if (wino or slepton) and c.get("official"):
        title += "   •   ATLAS Fig. " + c["official"][0]["figure"]
    contours = {}
    for diagnostic in [False, True]:
        fig, axes = panels(list(MODES.values()))
        fig.suptitle(
            f"{c['source']['analysis_id']}   •   {title}   •   {100 * (1 - alpha):g}% CL exclusion"
        )
        for ax, mode in zip(axes, MODES):
            if slepton:
                xlabel, ylabel = splitting_labels(c)
                ax.set(xlabel=xlabel, ylabel=ylabel, yscale="log")
            else:
                mass(ax)
            ax.scatter(x, x - y if slepton else y, s=7, color=".8")
            curves = contours[mode] = {}
            for kind, (label, color, style) in STYLES.items():
                if kind == "original" and not diagnostic:
                    continue
                if kind == "official":
                    ref = (
                        mode
                        if mode in refs
                        else "expected"
                        if mode != "observed"
                        else None
                    )
                    if ref not in refs:
                        continue
                    paths = [np.array(refs[ref])]
                    if ref == "expected":
                        label = "ATLAS (fit convention unspecified)"
                else:
                    z = values(kind, mode)
                    if mesh is None:
                        continue
                    if compressed:
                        paths = mesh.paths(z, alpha)
                    else:
                        mask = ~np.all((ok & np.isfinite(z))[mesh.triangles], axis=1)
                        if mask.all():
                            continue
                        mesh.set_mask(mask)
                        paths = [
                            p
                            for p in ax.tricontour(
                                mesh, z, levels=[alpha], colors="none"
                            ).allsegs[0]
                            if len(p) > 1
                        ]
                if paths:
                    curves[kind] = paths
                for i, path in enumerate(paths):
                    u, v = path.T
                    ax.plot(
                        u,
                        u - v if slepton else v,
                        color=color,
                        ls=style,
                        lw=1.8,
                        zorder=4 if kind == "matched" else 3,
                        label=label if not i else None,
                    )
            if curves:
                ax.legend(
                    fontsize=8, frameon=False, loc="best" if slepton else "upper left"
                )
            if not any(k in curves for k in ("matched", "onnx")):
                ax.text(
                    0.5,
                    0.08,
                    "No calculated crossing",
                    transform=ax.transAxes,
                    ha="center",
                )
            if slepton:
                splitting_ticks(ax)
            else:
                ax.set_ylim(bottom=0)
        save(fig, "full" if diagnostic else "limits")
    (out / "boundaries.json").write_text(
        json.dumps(contours, default=lambda a: a.tolist())
    )
    if compressed:
        # Project the same contour vertices onto the compressed-spectrum axes.
        fig, axes = panels(list(MODES.values()))
        fig.suptitle(f"{title}   •   {100 * (1 - alpha):g}% CL exclusion")
        for ax, mode in zip(axes, MODES):
            ax.scatter(x, x - y, s=8, color=".75")
            for kind, paths in contours[mode].items():
                label, color, style = STYLES[kind]
                if kind == "official" and mode != "observed" and mode not in refs:
                    label = "ATLAS (fit convention unspecified)"
                for i, path in enumerate(paths):
                    u, v = path.T
                    ax.plot(
                        u,
                        u - v,
                        color=color,
                        ls=style,
                        lw=1.8,
                        zorder=4 if kind == "matched" else 3,
                        label=label if not i else None,
                    )
            xlabel, ylabel = splitting_labels(c)
            ax.set(xlabel=xlabel, ylabel=ylabel)
            if np.all(x - y > 0):
                ax.set_yscale("log")
                splitting_ticks(ax)
            if contours[mode]:
                ax.legend(fontsize=8, frameon=False)
        save(fig, "splitting")
    fig, axes = panels(list(MODES.values()))
    dist, da = panels(list(MODES.values()))
    disagree, ma = panels(list(MODES.values()))
    for ax, dx, mx, mode in zip(axes, da, ma, MODES):
        a, b = values("matched", mode), values("onnx", mode)
        valid = np.isfinite(a + b)
        diff = (a < alpha) != (b < alpha)
        summary["disagreements"][mode] = [
            {
                "name": rows[i]["name"],
                "x": float(x[i]),
                "y": float(y[i]),
                "matched": float(a[i]),
                "onnx": float(b[i]),
                "outside": rows[i]["onnx"]["outside"],
            }
            for i in np.flatnonzero(diff & valid)
        ]
        ax.scatter(a, b, c=np.where(diff, "#d32f39", "#1662ac"), s=16)
        ax.plot([0, 1], [0, 1], ":", color=".5")
        ax.axhline(alpha, color=".7")
        ax.axvline(alpha, color=".7")
        ax.set(xlabel="Matched pyhf CLs", ylabel="ONNX CLs")
        mass(mx)
        for mask, color, label in [
            (~valid, "black", "Failed"),
            (valid & diff, "#d32f39", "Disagree"),
            (valid & ~diff, "#1662ac", "Agree"),
        ]:
            if mask.any():
                mx.scatter(x[mask], y[mask], color=color, label=label)
        mx.legend(frameon=False)
        for k, l in combinations(["matched", "onnx", "original"], 2):
            u, v = values(k, mode), values(l, mode)
            good = np.isfinite(u + v)
            summary["agreement"][f"{mode}.{k}.{l}"] = dict(
                total=int(good.sum()),
                max_abs_cls=float(abs(u[good] - v[good]).max()) if good.any() else None,
                mean_abs_cls=float(abs(u[good] - v[good]).mean())
                if good.any()
                else None,
                agree=int(((u[good] < alpha) == (v[good] < alpha)).sum()),
            )
        for k, l in combinations(contours[mode], 2):
            u, v = [samples(contours[mode][s]) for s in (k, l)]
            d = np.concatenate([cKDTree(u).query(v)[0], cKDTree(v).query(u)[0]])
            summary["distance_GeV"][f"{mode}.{k}.{l}"] = dict(
                median=float(np.median(d)), maximum=float(d.max())
            )
            dx.plot(np.sort(d), np.arange(1, len(d) + 1) / len(d), label=f"{k} / {l}")
        dx.set(xlabel="Nearest boundary [GeV]", ylabel="Cumulative fraction")
        if dx.lines:
            dx.legend(fontsize=7, frameon=False)
    save(fig, "pointwise")
    save(dist, "displacement")
    save(disagree, "disagreement")
    fig, axes = panels(["Signal regions", "Control regions", "Validation regions"])
    for ax, kind in zip(axes, ["SR", "CR", "VR"]):
        mass(ax)
        keys = [k for k in grid[0] if c["channels"].get(k.rsplit("-", 1)[0]) == kind]
        if keys:
            scatter = ax.scatter(x, y, c=[sum(g[k] for k in keys) for g in grid], s=42)
            fig.colorbar(scatter, ax=ax, label="Published events")
        else:
            ax.text(0.5, 0.5, "No channels", ha="center", transform=ax.transAxes)
    save(fig, "signals")
    for i, r in enumerate(rows):
        if not any("native" in r.get(k, {}) for k in ["matched", "original"]):
            continue
        fig, axes = panels(
            ["Observed", "Nominal", "Asimov nominal", "Asimov conditional"]
        )
        fig.suptitle(f"{title}   •   ({r['x']:g}, {r['y']:g}) GeV", fontsize=12)
        for ax, key in zip(axes, ["obs", "exp", "A_exp", "A_obs"]):
            for kind in ["original", "matched", "onnx"]:
                if kind not in r:
                    continue
                profile = r[kind]["profiles"][key]
                z = np.array(profile["scan"])
                if kind == "onnx":
                    z = z - z[0] + profile["zero"]
                label, color, style = STYLES[kind]
                ax.plot(
                    np.linspace(0, 1, len(z)), z, color=color, ls=style, label=label
                )
                ax.scatter(profile["mu"], 0, color=color, s=16)
            ax.set(xlabel="Signal strength μ", ylabel="2 ΔNLL")
            ax.legend(frameon=False)
        save(fig, f"profile_{i}")
    return summary
