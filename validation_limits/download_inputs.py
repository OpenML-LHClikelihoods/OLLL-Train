"""Explicitly retrieve pinned HEPData inputs. Never invoked by validate.py."""

import argparse
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

from inputs import choose, digest, pair
from locations import data_paths, load_card


def fetch(url: str, checksum: str) -> bytes:
    if not url.startswith("https://www.hepdata.net/"):
        raise ValueError(f"Expected a HEPData URL: {url}")
    data = subprocess.run(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--max-time",
            "90",
            "--max-filesize",
            str(128 * 1024 * 1024),
            url,
        ],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    if len(data) > 128 * 1024 * 1024 or digest(data) != checksum:
        raise ValueError(f"Size or SHA256 check failed for {url}")
    return data


def publish(path: Path, data: bytes) -> None:
    """Use exclusive creation and accept existing identical files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        print("Already present", path)
        return
    with path.open("xb") as stream:
        stream.write(data)
    print("Verified", path, digest(data))


def unpack(archive: Path, root: Path | None, card: dict) -> None:
    """Read only verified regular JSON members into card-defined destinations."""
    with tarfile.open(archive) as tar:
        names = [m.name for m in tar if m.isfile()]
        for key in ["workspace", "patchset"]:
            target = Path(card["analysis"]) / card[key]
            if target.is_absolute() or ".." in target.parts:
                raise ValueError(f"Unsafe destination {target}")
            member = choose(names, card[key])
            if not member:
                raise ValueError(f"Missing {target}")
            source = tar.getmember(member)
            if not source.isfile() or source.size > 512 * 1024 * 1024:
                raise ValueError(f"Invalid member {member}")
            path = data_paths(root, card)[key + "_file"]
            if root is not None and not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Destination escapes data directory")
            publish(path, tar.extractfile(source).read())


def download(card: dict, root: Path | None, extract: bool = False) -> None:
    analysis = card["analysis"]
    if Path(analysis).name != analysis or analysis in (".", ".."):
        raise ValueError("Unsafe analysis path")
    destination = data_paths(root, card).get("archive")
    try:
        pair(root, card)
        print("Verified existing workspace and patchset", analysis)
    except FileNotFoundError:
        if not destination:
            raise ValueError("Configure archive or pass --data-dir to download")
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            archive = base / (analysis + ".tar.gz")
            archive.write_bytes(fetch(card["archive_url"], card["archive_sha256"]))
            pair(base, card)
            publish(destination, archive.read_bytes())
    if extract and destination and destination.is_file():
        unpack(destination, root, card)
    pair(root, card)
    for ref in card.get("official", []):
        dest = Path(ref["file"])
        if dest.exists():
            if digest(dest.read_bytes()) != ref["sha256"]:
                raise ValueError(f"Existing checksum mismatch: {dest}")
            continue
        data = fetch(ref["url"], ref["sha256"])
        if json.loads(data)["doi"] != ref["doi"]:
            raise ValueError(f"Unexpected table for {dest}")
        publish(dest, data)
    if not card.get("official"):
        print("Official contours unconfigured. Run validate.py with --agent-help.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    download(load_card(args.card), args.data_dir, args.extract)
