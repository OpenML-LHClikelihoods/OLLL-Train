"""Offline validation CLI. Run from validation_limits."""

import argparse
import json
import platform
import shlex
from importlib.metadata import version
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from bands import atlas_band, write_bands
from inputs import digest, extract, pair, resolve
from locations import data_paths, load_card, model_path


def save(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def select_points(p: dict, c: dict, masses: list) -> list:
    rows = []
    for point in p["patches"]:
        meta = point["metadata"]
        coords = dict(zip(p["metadata"]["labels"], meta["values"], strict=True))
        if any(coords[k] != v for k, v in c["select"].items()):
            continue
        xy = tuple(coords[k] for k in c["masses"])
        if masses and xy not in masses:
            continue
        rows.append((dict(name=meta["name"], x=xy[0], y=xy[1], **coords), point))
    if not rows or set(masses) - {(r["x"], r["y"]) for r, _ in rows}:
        raise ValueError("No matching patch for selection")
    return rows


def raw_key(report: dict) -> str:
    data = {k: report[k] for k in ["config", "hashes", "versions"]}
    return digest(json.dumps(data, sort_keys=True).encode())


def key_for(report: dict) -> str:
    """Only fitted inputs affect the cache. Local files are identified by content."""
    display = {
        "official",
        "archive",
        "workspace_file",
        "patchset_file",
        "model",
        "onnx",
    }
    config = {k: v for k, v in report["config"].items() if k not in display}
    tables = {r["file"] for r in report["config"].get("official", [])}
    hashes = {k: v for k, v in report["hashes"].items() if k not in tables}
    return raw_key(dict(config=config, hashes=hashes, versions=report["versions"]))


def cache_path(out: Path, report: dict, resume: bool) -> Path:
    """Reuse pre-path-migration fits only after comparing inputs and training settings."""
    saved = out / "report.json"
    if resume and saved.exists():
        prior = json.loads(saved.read_text())
        hashes = prior.get("hashes", {})
        # Legacy null and numeric zero inject identical signal modifiers.
        legacy_key = raw_key(prior)
        if prior["config"].get("sig_rel_unc") is None:
            prior["config"]["sig_rel_unc"] = 0
        if (
            hashes.get("inputs.py")
            == "50185b6a5987b507ba0204483f605d72df45393ca1012fe3313548473c619c87"
        ):
            hashes["inputs.py"] = report["hashes"]["inputs.py"]
        # This loader revision only differed in how it located the JSON pair.
        if (
            hashes.get("inputs.py")
            == "e31da905e7134e8649e61abb389fe18ba4d049d9d741df22fffb387ec42a465f"
        ):
            old_key = legacy_key
            hashes["inputs.py"] = report["hashes"]["inputs.py"]
            if key_for(prior) == key_for(report):
                return out / "cache" / old_key
        elif prior.get("cache_key") and key_for(prior) == key_for(report):
            old_key = prior["cache_key"]
            if len(old_key) == 64 and all(c in "0123456789abcdef" for c in old_key):
                return out / "cache" / old_key
    return out / "cache" / key_for(report)


def fit_point(job: tuple) -> tuple:
    """Return the index so completed fits can be cached out of order."""
    from runner import calculate

    index, args = job
    return index, calculate(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--onnx-dir", type=Path)
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--process")
    parser.add_argument(
        "--mass",
        action="append",
        default=[],
        type=lambda s: tuple(map(float, s.split(","))),
    )
    for flag in ["resume", "agent-help", "extract-grid", "check-inputs"]:
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    card = load_card(args.card)
    if args.process and args.process != card["bsm_process"]:
        if len(card["select"]) != 1:
            parser.error(
                "Choose a card for this process or specify its single category"
            )
        selection = dict.fromkeys(card["select"], args.process)
        if selection != card["select"]:
            card.update(select=selection, bsm_process=args.process, official=[])
    if card["alpha"] != 0.05:
        card["official"] = []

    out = args.output_dir or Path("outputs") / args.card.stem
    out.mkdir(parents=True, exist_ok=True)
    missing, warnings, refs = [], [], {}
    report = dict(
        config=card,
        missing=missing,
        warnings=warnings,
        hashes={},
        versions=dict(
            python=platform.python_version(),
            **{
                k: version(k)
                for k in [
                    "pyhf",
                    "spey",
                    "spey-pyhf",
                    "hep-olll",
                    "numpy",
                    "scipy",
                    "onnx",
                    "onnxruntime",
                    "pandas",
                    "matplotlib",
                    "PyYAML",
                    "jsonpatch",
                ]
            },
        ),
    )

    def issue(file, source, command=None):
        message = dict(
            analysis=card["analysis"],
            process=card["bsm_process"],
            file=str(file),
            source=source,
            command=command
            or shlex.join(
                [
                    "python",
                    "download_inputs.py",
                    str(args.card),
                    *(["--data-dir", str(args.data_dir)] if args.data_dir else []),
                ]
            ),
        )
        print(message)
        missing.append(message)

    def record():
        report_name = "report.json"
        if (args.check_inputs or args.extract_grid) and (out / "results.json").exists():
            report_name = "inputs.json"
        save(out / report_name, report)
        if args.agent_help:
            save(
                out / "missing.json",
                dict(card=str(args.card.resolve()), missing=missing),
            )

    for ref in card.get("official", []):
        path = Path(ref["file"])
        if not path.exists() or digest(path.read_bytes()) != ref["sha256"]:
            issue(path, ref["url"])
            continue
        table = json.loads(path.read_bytes())
        if table["doi"] != ref["doi"] or ref["process"] != card["bsm_process"]:
            raise ValueError("Incompatible official reference")
        refs[ref["convention"]] = [
            [float(v[k][0]["value"]) for k in "xy"] for v in table["values"]
        ]
        if ref.get("select", {}) != card["select"]:
            raise ValueError("Reference process coordinates differ")
        if ref.get("delta_mass"):
            refs[ref["convention"]] = [
                [x, x - delta] for x, delta in refs[ref["convention"]]
            ]
        report["hashes"][str(path)] = ref["sha256"]
    report["reference_status"] = (
        "complete" if "observed" in refs and len(refs) > 1 else "incomplete"
    )
    if not card.get("official"):
        issue(
            "official contour tables",
            "https://arxiv.org/abs/" + card["analysis"],
            "Use $find-validation-inputs with "
            + str(out / "missing.json")
            + " to configure a compatible table",
        )
    band = atlas_band(card, report)
    report["band_status"] = "verified" if band else "unavailable"
    if band:
        report["band_sha256"] = band["sha256"]
    elif args.agent_help and any(
        r["convention"] == "expected" for r in card.get("official", [])
    ):
        expected = next(r for r in card["official"] if r["convention"] == "expected")
        issue(
            expected.get("band_file") or "optional expected ±1σ polygon",
            expected["doi"],
            f"Use $find-validation-inputs with {args.card.resolve()} for Figure {expected['figure']}",
        )
    path = model_path(card, args.onnx, args.onnx_dir)
    try:
        if not path.is_file():
            issue(
                path,
                card["analysis"],
                "Set model in the card to the full ONNX path or pass --onnx /path/to/model.onnx",
            )
            raise FileNotFoundError(path)
        c = report["config"] = resolve(card, path, warnings)
        for message in warnings:
            print("WARNING", message)
        report["data_paths"] = {
            k: str(v) for k, v in data_paths(args.data_dir, c).items()
        }
        b, p, h = pair(args.data_dir, c)
        if not 0 < c["alpha"] < 1:
            raise ValueError("alpha must lie between 0 and 1")
        rows = select_points(p, c, args.mass)
        if len({(r["x"], r["y"]) for r, _ in rows}) != len(rows):
            raise ValueError(
                "Duplicate coordinates. Select a single physics hypothesis"
            )
        bins = {
            f"{ch['name']}-{i}"
            for ch in b["observations"]
            for i in range(len(ch["data"]))
        }
        if bins != set(dict(c["obs_yields"])) or bins != set(dict(c["bkg_yields"])):
            raise ValueError("ONNX and workspace bins differ")
        if not p["metadata"]["digests"]:
            raise ValueError("Missing canonical workspace digest")
    except (ValueError, FileNotFoundError, KeyError) as err:
        if isinstance(err, FileNotFoundError) and path.exists():
            issue(err, card["reference"])
        elif path.exists():
            report["error"] = str(err)
        record()
        raise SystemExit(str(err))
    report["hashes"].update(h, onnx=digest(path.read_bytes()))
    for src in [
        "physics.py",
        "runner.py",
        "inputs.py",
        "../sampling/signal_modifiers.py",
    ]:
        report["hashes"][src] = digest((Path(__file__).parent / src).read_bytes())
    report["points"] = len(rows)
    report["selection"] = args.mass
    report["status"] = (
        "inputs checked"
        if args.check_inputs
        else "grid extraction"
        if args.extract_grid
        else "running"
    )
    cache = cache_path(out, report, args.resume)
    report["cache_key"] = cache.name
    print(f"{len(rows)} points, reference {report['reference_status']}", flush=True)
    record()
    if args.check_inputs:
        return
    grid = []
    for r, point in rows:
        signal = extract(b, point)[1]
        grid.append(
            {
                **r,
                **{
                    f"{n}-{i}": v
                    for n, bins in signal.items()
                    for i, v in enumerate(bins)
                },
            }
        )
    save(out / "grid.json", grid)
    pd.DataFrame(grid).to_csv(out / "grid.csv", index=False)
    if args.extract_grid:
        return
    cache.mkdir(parents=True, exist_ok=True)
    jobs, ready, destinations = [], {}, {}
    for i, (r, point) in enumerate(rows):
        dest = destinations[i] = cache / (digest(r["name"].encode()) + ".json")
        old = json.loads(dest.read_bytes()) if args.resume and dest.exists() else {}
        native = i in (0, len(rows) // 2, len(rows) - 1)
        if old and not old["errors"] and (not native or "native" in old["matched"]):
            ready[i] = old
        else:
            jobs.append((i, (b, point, c, native)))
    report["reused_points"] = len(ready)
    print(f"Reused {len(ready)} cached points", flush=True)
    # Run the expensive native cross-checks early. Retire workers to release
    # HistFactory tensors between large models.
    jobs.sort(key=lambda job: not job[1][-1])
    if jobs:
        with Pool(
            min(args.workers, len(jobs)),
            maxtasksperchild=1 if len(b["channels"]) > 10 else 4,
        ) as pool:
            for i, data in pool.imap_unordered(fit_point, jobs):
                save(destinations[i], data)
                ready[i] = data
                print(
                    f"{len(ready)}/{len(rows)}",
                    rows[i][0]["name"],
                    data["errors"],
                    flush=True,
                )
    results = [{**r, **ready[i]} for i, (r, _) in enumerate(rows)]
    save(out / "results.json", results)
    from plots import render

    report.update(render(out, c, grid, results, refs, full_grid=not args.mass))

    write_bands(out, report, results, json.loads((out / "boundaries.json").read_text()))
    report["status"] = "failed fits" if report["failures"] else "complete"
    for kind, error in report["native_max_abs"].items():
        if error > 2e-4:
            warnings.append(f"{kind} native CLs difference {error:.4g} exceeds 0.0002")
    print(report["status"], report["native_max_abs"])
    record()


if __name__ == "__main__":
    main()
