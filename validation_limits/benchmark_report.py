"""Build timing, optimizer and sampler diagnostics from saved paired rows."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from benchmark_inference import number

out = Path("outputs/inference")
names = {
    "1911.06660": ("2018-04", "Staus"),
    "1908.08215": ("2018-32", "Chargino pairs"),
    "1911.12606-EWKinos": ("2018-16", "EWKinos"),
    "1911.12606-EWKinos-unc22": ("2018-16", "EWKinos · 22%"),
    "1911.12606-Sleptons": ("2018-16", "Sleptons"),
    "1911.12606-Sleptons-unc22": ("2018-16", "Sleptons · 22%"),
    "1909.09226": ("2019-08", "Wh"),
    "2106.01676-Onshell": ("2019-09", "On-shell WZ"),
    "2106.01676-Offshell": ("2019-09", "Off-shell WZ"),
}


def summarize():
    keys = ["card", "row"]
    raw = pd.read_csv(out / "paired.csv")
    checks = pd.read_csv(out / "initial_counts.csv")
    pairs = raw.merge(checks, on=keys, validate="1:1")
    assert (
        len(pairs) == len(raw) == 900 and (pairs.retried == (pairs.retries > 0)).all()
    )
    pairs["total_s"] = pairs.build_s + pairs.fit_s
    pairs["different"] = (pairs.pyhf_nll - pairs.dataset_nll).abs() > 0.01
    repeat = pd.read_csv(out / "onnx_repeats.csv")
    statuses = []
    timings = []
    for name in names:
        group = pairs.loc[pairs.card == name]
        assert len(group) == 100 and group.row.nunique() == 100
        clean = group.loc[~group.retried]
        issues = group.loc[group.retried]
        statuses.append(
            {
                "card": name,
                "n": len(group),
                "first_pass": len(clean),
                "retried": len(issues),
                "unsuccessful_attempts": group.retries.sum(),
                "final_failed": int((~np.isfinite(group.pyhf_nll)).sum()),
                "invalid_initial": int((group.min_expected <= 0).sum()),
                "target_diff": group.different.sum(),
                "first_pass_diff": clean.different.sum(),
                "retried_diff": issues.different.sum(),
                "retried_time_s": issues.total_s.sum(),
                "retried_time_fraction": issues.total_s.sum() / group.total_s.sum(),
            }
        )
        for subset, frame in [
            ("all", group),
            ("first_pass", clean),
            ("retried", issues),
        ]:
            n = len(frame)
            if not n:
                continue
            batch = repeat[
                (repeat.card == name)
                & (repeat.subset == ("all" if n == 100 else subset))
            ]
            assert len(batch) == 31 and batch.n.eq(n).all()
            t = {"card": name, "subset": subset, "n": n}
            for method, col in [
                ("single", "single_total_s"),
                ("batch", "batch_total_s"),
            ]:
                t[method + "_total_s"] = batch[col].mean()
                t[method + "_avg_s"] = batch[col].mean() / n
                t[method + "_median_total_s"] = batch[col].median()
                t[method + "_median_amortized_s"] = batch[col].median() / n
            for method, col in [
                ("pyhf", "total_s"),
                ("fit", "fit_s"),
                ("build", "build_s"),
            ]:
                t[method + "_total_s"] = frame[col].sum()
                t[method + "_avg_s"] = frame[col].mean()
                t[method + "_median_s"] = frame[col].median()
            t["batch_gain"] = t["single_total_s"] / t["batch_total_s"]
            t["pyhf_over_single"] = t["pyhf_total_s"] / t["single_total_s"]
            t["pyhf_over_batch"] = t["pyhf_total_s"] / t["batch_total_s"]
            t["fit_over_single"] = t["fit_total_s"] / t["single_total_s"]
            t["fit_over_batch"] = t["fit_total_s"] / t["batch_total_s"]
            timings.append(t)
    counts = pd.DataFrame(statuses).set_index("card")
    times = pd.DataFrame(timings)
    times.to_csv(out / "timings.csv", index=False, float_format=number)
    if (out / "summary.csv").exists() and "onnx_total_s" in pd.read_csv(
        out / "summary.csv", nrows=0
    ).columns:
        (out / "summary.csv").replace(out / "original_summary.csv")
    times[times.subset == "all"].merge(
        counts.reset_index(), on=["card", "n"], validate="1:1"
    ).to_csv(out / "summary.csv", index=False, float_format=number)
    counts.to_csv(out / "counts.csv", float_format=number)
    return times, counts, pairs


def crosscheck(pairs):
    checked = pd.concat(
        [
            pd.read_csv(out / (name + ".sampler.tsv"), sep="\t", dtype={"card": str})
            for name in names
        ]
    )
    joined = pairs.merge(
        checked[
            [
                "card",
                "row",
                "sampler_nll",
                "success",
                "fit_status",
                "seconds",
                "backend",
                "precision",
            ]
        ],
        on=["card", "row"],
        how="left",
        validate="1:1",
    )
    assert joined.loc[joined.different, "success"].notna().all(), (
        "Incomplete sampler cross-check"
    )
    joined = joined[joined.success.notna()].copy()
    joined["abs_sampler_vs_target"] = (joined.sampler_nll - joined.dataset_nll).abs()
    joined["abs_pyhf_vs_target"] = (joined.pyhf_nll - joined.dataset_nll).abs()
    joined["abs_sampler_vs_pyhf"] = (joined.sampler_nll - joined.pyhf_nll).abs()
    joined.drop(columns=["signal_yields"]).to_csv(
        out / "sampler_check.csv", index=False, float_format=number
    )
    return joined


def fmt(v):
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return str(v)
    if 0 < abs(v) <= 0.01 or abs(v) >= 100:
        m, e = f"{v:.3e}".split("e")
        return (
            m
            + " × 10"
            + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        )
    return f"{v:.4g}"


def page(pdf, num, title, subtitle, heads, rows, notes, png):
    fig = plt.figure(figsize=(17 if num == 1 else 14, 8.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ink = "#142f44"
    accent = "#006c68"
    muted = "#405b70"

    def text(x, y, s, size=11, color=ink, bold=False, align="left"):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
            ha=align,
            va="center",
        )

    def rect(x, y, w, h, c):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=c, edgecolor="none"))

    text(
        0.04,
        0.951,
        "OLLL   /   ATLAS SUSY     •     OBSERVED PROFILE LIKELIHOOD AT μ = 1",
        11,
        accent,
        True,
    )
    text(0.96, 0.951, f"{num:02d}   /   05", 10, accent, True, "right")
    text(0.04, 0.892, title, 23, ink, True)
    text(0.04, 0.838, subtitle, 11, muted)
    rect(0.04, 0.735, 0.92, 0.071, ink)
    text(0.051, 0.770, "Analysis", 10, "white", True)
    text(0.138, 0.770, "Model", 10, "white", True)
    xs = np.linspace(0.24 if num == 1 else 0.267, 0.955, len(heads) + 1)[1:] - 0.007
    for x, t in zip(xs, heads):
        text(x, 0.770, t, 9.7, "white", True, "right")
    for i, (key, values) in enumerate(rows):
        y = 0.711 - i * 0.046
        if i % 2 == 0:
            rect(0.04, y - 0.023, 0.92, 0.046, "#edf3f6")
        a, b = names[key]
        text(0.051, y, a, 10)
        text(0.138, y, b, 10, ink, True)
        for j, (x, v) in enumerate(zip(xs, values, strict=True)):
            text(
                x,
                y,
                fmt(v),
                9.7,
                accent if j == len(xs) - 1 else ink,
                j == len(xs) - 1,
                "right",
            )
    rect(0.04, 0.317, 0.92, 0.001, muted)
    for i, (h, t) in enumerate(notes):
        y = 0.279 - 0.078 * i
        text(0.043, y, h, 10.5, accent, True)
        text(0.043, y - 0.031, t, 10, ink)
    text(
        0.043,
        0.032,
        "AMD Ryzen AI 7 445    /    CPU only    /    All times in seconds    /    Seed 1804    /    100 distinct base-test rows per model",
        9,
        muted,
    )
    pdf.savefig(fig)
    fig.savefig(out / png, dpi=165)
    plt.close(fig)


def render(times, counts, checks):
    allrows = times[times.subset == "all"].set_index("card")
    clean = times[times.subset == "first_pass"].set_index("card")
    slep = "1911.12606-Sleptons"
    with PdfPages(out / "benchmark.pdf") as pdf:
        page(
            pdf,
            1,
            "Inference time for 100 signals",
            "The last two columns show ONNX speedup over pyhf for 100 individual calls and one batch of 100. Each ratio divides total pyhf time by total ONNX time.",
            [
                "ONNX × 1\nTotal",
                "ONNX × 1\nMean",
                "ONNX × 100\nTotal",
                "ONNX × 100\nMean",
                "pyhf\nTotal",
                "pyhf\nMean",
                "Batch\ngain",
                "pyhf /\nONNX × 1",
                "pyhf /\nONNX × 100",
            ],
            [
                (
                    k,
                    [
                        r.single_total_s,
                        r.single_avg_s,
                        r.batch_total_s,
                        r.batch_avg_s,
                        r.pyhf_total_s,
                        r.pyhf_avg_s,
                        f"{r.batch_gain:.1f}×",
                        r.pyhf_over_single,
                        r.pyhf_over_batch,
                    ],
                )
                for k, r in allrows.iterrows()
            ],
            [
                (
                    "How to read the table",
                    "ONNX × 1 and × 100 denote batch size. Means divide each total by 100. The batch mean is amortized time per row. The pyhf total includes model construction and profiling.",
                ),
                (
                    "Timing protocol",
                    "ONNX Runtime 1.30.0 CPU, one thread. Totals average 31 alternating passes, after warm-up. Batch gain divides the single-call total by the batch total.",
                ),
                (
                    "pyhf 0.7.6",
                    "PyTorch 2.14.1 CPU, float64, SciPy 1.15.0 SLSQP. Each input was profiled once with retries included. Pages 2 and 3 separate setup and optimizer effects.",
                ),
            ],
            "benchmark.png",
        )
        page(
            pdf,
            2,
            "Mean and median time per signal",
            "The pyhf fit starts after signal injection, workspace creation and model setup. All columns include the cost of any retries.",
            [
                "ONNX × 1\nMean",
                "ONNX × 1\nMedian",
                "ONNX × 100\nMean",
                "ONNX × 100\nMedian",
                "Fit only\nMean",
                "Fit only\nMedian",
                "pyhf\nMean",
                "pyhf\nMedian",
            ],
            [
                (
                    k,
                    [
                        r.single_avg_s,
                        r.single_median_amortized_s,
                        r.batch_avg_s,
                        r.batch_median_amortized_s,
                        r.fit_avg_s,
                        r.fit_median_s,
                        r.pyhf_avg_s,
                        r.pyhf_median_s,
                    ],
                )
                for k, r in allrows.iterrows()
            ],
            [
                (
                    "Distribution",
                    "ONNX columns summarize 31 pass times divided by 100. The pyhf columns summarize 100 individual wall-clock timings per model.",
                ),
                (
                    "What is included",
                    "ONNX includes input transforms, inference and reconstruction of likelihoods and uncertainties. File loading and session initialization are excluded.",
                ),
                (
                    "Measurement context",
                    "Each pyhf model used one CPU thread. Up to six models ran concurrently on separate physical cores. Timings depend on the machine and workload.",
                ),
            ],
            "medians.png",
        )
        r = times[(times.card == slep) & (times.subset == "retried")].iloc[0]
        page(
            pdf,
            3,
            "Optimizer outcomes and first-pass timings",
            "Counts are per signal. A retry means the initial fit at μ = 1 failed or returned a nonfinite value. A disagreement with the saved target is a separate check.",
            [
                "First\npass",
                "Needed\nretry",
                "Final\nfailures",
                "First pass\nTotal",
                "First pass\nMean",
                "First pass\nMedian",
                "All rows\nMean",
            ],
            [
                (
                    k,
                    [
                        int(counts.at[k, "first_pass"]),
                        int(counts.at[k, "retried"]),
                        int(counts.at[k, "final_failed"]),
                        v.pyhf_total_s,
                        v.pyhf_avg_s,
                        v.pyhf_median_s,
                        allrows.at[k, "pyhf_avg_s"],
                    ],
                )
                for k, v in clean.iterrows()
            ],
            [
                (
                    "Sleptons without additional signal uncertainty",
                    f"The {int(r.n)} retried rows took {fmt(r.pyhf_total_s)} s in total, averaging {fmt(r.pyhf_avg_s)} s with a median of {fmt(r.pyhf_median_s)} s. This includes unsuccessful attempts.",
                ),
                (
                    "Starting point",
                    "All nine retried signals had a negative initial expected bin count. Every first-pass success had positive counts. A negative Poisson mean is invalid.",
                ),
                (
                    "Recovery",
                    "After a failed fit, the next attempt at μ = 1 starts from nuisance parameters fitted at μ = 0.5, then at μ = 0 if necessary. All 900 returned finite results.",
                ),
            ],
            "optimizer.png",
        )
        subset = checks[checks.different]
        rows = []
        for k in names:
            a = subset[subset.card == k]
            good = a[a.success.eq(True)]
            rows.append(
                (
                    k,
                    [
                        len(a),
                        len(a) - int(a.retried.sum()),
                        int(a.retried.sum()),
                        len(a) - len(good),
                        int((good.abs_sampler_vs_target <= 0.01).sum()),
                        int((good.abs_sampler_vs_target > 0.01).sum()),
                    ],
                )
            )
        page(
            pdf,
            4,
            "Cross-check against the sampling backend",
            "Each row below starts with the cases where the pyhf result differed from the stored observed NLL by more than 0.01. The last three columns partition those cases.",
            [
                "Above\n0.01",
                "First\npass",
                "Needed\nretry",
                "TF fit\nfailed",
                "TF within\n0.01",
                "TF above\n0.01",
            ],
            rows,
            [
                (
                    "Independent check",
                    "Spey 0.2.7 and spey-pyhf 0.2.2, TensorFlow 2.18.0 CPU, float64, SciPy SLSQP. These checks are excluded from the timing comparison.",
                ),
                (
                    "Interpretation",
                    "A successful optimization can give a different NLL from the stored target. This selected subset cannot establish a failure rate for the full TensorFlow population.",
                ),
                (
                    "Inputs",
                    "The original signal and control bins, removal settings and signal modifiers follow each export. The 22% models use a correlated signal uncertainty.",
                ),
            ],
            "crosscheck.png",
        )

        page(
            pdf,
            5,
            "Where the time goes",
            "All 100 rows per model. Each ratio divides a pyhf total by the ONNX total for the same signals. Larger values indicate a greater speedup.",
            [
                "Build\nTotal",
                "Fit only\nTotal",
                "pyhf\nTotal",
                "Fit /\nONNX × 1",
                "Fit /\nONNX × 100",
                "pyhf /\nONNX × 1",
                "pyhf /\nONNX × 100",
            ],
            [
                (
                    k,
                    [
                        r.build_total_s,
                        r.fit_total_s,
                        r.pyhf_total_s,
                        r.fit_over_single,
                        r.fit_over_batch,
                        r.pyhf_over_single,
                        r.pyhf_over_batch,
                    ],
                )
                for k, r in allrows.iterrows()
            ],
            [
                (
                    "Build",
                    "Convert total yields to signal shifts, inject the signal, apply the training channel selection and modifiers, construct the workspace, and obtain the data.",
                ),
                (
                    "Fit only",
                    "Profile nuisance parameters at μ = 1 using the observed data. The signal and the pyhf model are already available at the start of this interval.",
                ),
                (
                    "Scope",
                    "These ratios compare local CPU implementations on the same inputs. They include the costs of the respective interfaces and depend on hardware and optimizer behavior.",
                ),
            ],
            "speedup.png",
        )


if __name__ == "__main__":
    times, counts, pairs = summarize()
    render(times, counts, crosscheck(pairs))
