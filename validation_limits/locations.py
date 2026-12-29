"""Local input paths are independent of the training metadata's archive names."""

from pathlib import Path

import yaml


def load_card(path: Path) -> dict:
    """Resolve local paths against the YAML directory, never the caller's cwd."""
    path = path.expanduser().resolve()
    card = yaml.safe_load(path.read_text())

    def expand(value: str) -> str:
        return str((path.parent / Path(value).expanduser()).resolve())

    for key in ("model", "archive", "workspace_file", "patchset_file"):
        if card.get(key):
            card[key] = expand(card[key])
    for ref in card.get("official", []):
        for key in ("file", "band_file"):
            if ref.get(key):
                ref[key] = expand(ref[key])
    return card


def model_path(card: dict, onnx: Path | None, directory: Path | None) -> Path:
    if onnx:
        return onnx.expanduser().resolve()
    configured = Path(card["model"])
    return (
        (directory.expanduser() / configured.name).resolve()
        if directory
        else configured
    )


def data_paths(root: Path | None, config: dict) -> dict:
    """An explicit --data-dir relocates both archive and extracted inputs."""
    if root is None:
        return {
            key: Path(config[key])
            for key in ("archive", "workspace_file", "patchset_file")
            if config.get(key)
        }
    root = root.expanduser().resolve()
    folder = root / config["analysis"]
    return dict(
        archive=root / (config["analysis"] + ".tar.gz"),
        workspace_file=folder / config["workspace"],
        patchset_file=folder / config["patchset"],
    )
