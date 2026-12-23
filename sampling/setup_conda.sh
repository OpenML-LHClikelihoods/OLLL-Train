#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

prefix="$HOME/miniforge3"
if ! command -v conda >/dev/null; then
    if [[ ! -x "$prefix/bin/conda" ]]; then
        tmp=$(mktemp -d)
        trap 'rm -rf "$tmp"' EXIT
        installer="Miniforge3-$(uname -s)-$(uname -m).sh"
        url="https://github.com/conda-forge/miniforge/releases/latest/download/$installer"
        (
            cd "$tmp"
            wget -nv "$url" "$url.sha256"
            sha256sum -c "$installer.sha256"
            bash "$installer" -b -p "$prefix"
        )
    fi
    export PATH="$prefix/bin:$PATH"
fi

if conda run -n sampling python -V >/dev/null 2>&1; then
    conda run -n sampling python -c 'import sys; assert sys.version_info[:2] == (3, 11), "Existing sampling environment needs Python 3.11"'
else
    conda create -y -n sampling --override-channels -c conda-forge python=3.11 pip
fi
conda run --no-capture-output -n sampling python -m pip install -r requirements.txt
conda run -n sampling python -m pip check
conda run -n sampling python -c 'import spey; assert "pyhf" in spey.AvailableBackends()'
conda run -n sampling python sample.py --help
printf 'To run from this directory use "%s/bin/conda" run --no-capture-output -n sampling python sample.py\n' "$(conda info --base)"
