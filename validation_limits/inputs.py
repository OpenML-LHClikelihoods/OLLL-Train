"""Read published models and verified JSON pairs without extracting archives."""

import hashlib
import json
import tarfile
from pathlib import Path

import jsonpatch
import onnx
import pyhf

from locations import data_paths


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def resolve(card: dict, path: Path, warnings: list) -> dict:
    meta = {}
    for prop in onnx.load(path, load_external_data=False).metadata_props:
        try:
            meta[prop.key] = json.loads(prop.value)
        except ValueError:
            meta[prop.key] = prop.value
    if meta["source"]["arxiv"] != card["analysis"]:
        raise ValueError("Wrong analysis for this card")
    meta["workspace"] = meta["source"]["statistical_model"]["filename"]
    if "patchsets" in meta:
        meta["patchset"] = meta["patchsets"][0]
    config = dict(card)
    # Legacy exports used JSON null for an explicitly disabled systematic.
    if config.get("sig_rel_unc") is None:
        config["sig_rel_unc"] = 0
    if "sig_rel_unc" in meta and meta["sig_rel_unc"] is None:
        meta["sig_rel_unc"] = 0
    for key in [
        "workspace",
        "patchset",
        "channels",
        "remove_channels",
        "removeCRsVRs",
        "fit_bkg",
        "sig_rel_unc",
        "signal_leakage_CR",
        "signal_leakage_VR",
        "CR_center",
        "VR_center",
        "obs_yields",
        "bkg_yields",
        "x_min",
        "x_max",
        "input_type",
    ]:
        if key in meta and not (
            key.endswith("_center") and meta[key] is None and key in card
        ):
            if key in card and card[key] != meta[key]:
                warnings.append(
                    f"{key}: ONNX {meta[key]!r} overrides card {card[key]!r}"
                )
            config[key] = meta[key]
        if key not in config:
            raise ValueError(f"Unresolved training setting {key}")
    config["source"] = meta["source"]
    config["onnx"] = str(path.resolve())
    if config["input_type"] != "total_yields":
        raise ValueError("Expected total yields")
    removed = set(config["remove_channels"] or [])
    for name, kind in config["channels"].items():
        if kind != "SR" and config["removeCRsVRs"]:
            removed.add(name)
        if (
            kind != "SR"
            and name not in removed
            and config[kind + "_center"] not in ("obs", "exp")
        ):
            raise ValueError(f"Unresolved {kind}_center for {name}")
    config["remove_channels"] = sorted(removed)
    return config


def choose(names: list, target: str) -> str | None:
    for suffix in [target, Path(target).name]:
        hits = [n for n in names if n == suffix or n.endswith("/" + suffix)]
        if len(hits) > 1:
            raise ValueError(f"Ambiguous {target}: {hits}")
        if hits:
            return hits[0]


def pair(root: Path | None, config: dict) -> tuple:
    paths = data_paths(root, config)
    archive = paths.get("archive")
    blobs = {}
    for key in ("workspace", "patchset"):
        target = config[key]
        local = paths.get(key + "_file")
        if local and local.is_file():
            blobs[key] = local.read_bytes()
        elif archive and archive.is_file():
            with tarfile.open(archive) as tar:
                name = choose([m.name for m in tar if m.isfile()], target)
                if name:
                    blobs[key] = tar.extractfile(name).read()
        if key not in blobs:
            raise FileNotFoundError(
                f"Missing {key}: {local} or {archive} member {target}"
            )
    b, p = map(json.loads, blobs.values())
    # Verify the published canonical JSON digest before using any patch.
    for algorithm, expected in p["metadata"]["digests"].items():
        if pyhf.utils.digest(b, algorithm=algorithm) != expected:
            raise ValueError(f"Workspace digest mismatch for {config['patchset']}")
    return b, p, {k: digest(v) for k, v in blobs.items()}


def extract(background: dict, point: dict) -> tuple:
    """Identify added signal samples by name within each channel."""
    full = jsonpatch.apply_patch(background, point["patch"])
    old = {c["name"]: {s["name"] for s in c["samples"]} for c in background["channels"]}
    signal = {}
    for c in full["channels"]:
        name = c["name"]
        added = [s["data"] for s in c["samples"] if s["name"] not in old[name]]
        signal[name] = (
            [sum(v) for v in zip(*added, strict=True)]
            if added
            else [0.0] * len(c["samples"][0]["data"])
        )
    if not any(signal.values()) or not any(
        s["name"] not in old[c["name"]] for c in full["channels"] for s in c["samples"]
    ):
        raise ValueError("No added signal sample")
    return full, signal


def direction(signal: dict, config: dict) -> tuple:
    """Order active bins as in ONNX and keep the centers out of pyhf signal."""
    bkg = dict(config["bkg_yields"])
    centers, slopes = [], []
    for key, obs in config["obs_yields"]:
        name, index = key.rsplit("-", 1)
        if name in config["remove_channels"]:
            continue
        kind = config["channels"][name]
        if kind != "SR" and not config["signal_leakage_" + kind]:
            signal[name][int(index)] = 0.0
        centers.append(
            obs if kind != "SR" and config[kind + "_center"] == "obs" else bkg[key]
        )
        slopes.append(signal[name][int(index)])
    if len(slopes) != len(config["x_min"]):
        raise ValueError("Active bin count mismatch")
    return centers, slopes
