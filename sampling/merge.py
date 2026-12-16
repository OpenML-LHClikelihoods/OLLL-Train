#
# Merge many per-scan result files into one final table + metadata.
# Handles both completed runs (results-<suffix>-<n>.csv/.json) and ones
# killed mid-scan (table-<suffix>-<n>.csv + a shared metadata.json).
# x_min/x_max/y_min/y_max, nLL_*_max and lower_limits/upper_limits are
# recomputed from the merged data rather than trusted/backfilled from a
# chunk, since an unfinished chunk may lack them and merged chunks may
# have been sampled over different ranges.
#
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

NAN_PLACEHOLDER = 1e10  # must match likelihood.NAN_PLACEHOLDER
N_LIKELIHOOD_COLUMNS = 8  # must match likelihood.N_LIKELIHOOD_COLUMNS
#: Keys recomputed/reduced from the merged data, not copied from a chunk.
_COMPUTED_KEYS = ("x_min", "x_max", "y_min", "y_max",
                   "nLL_exp_max", "nLL_obs_max", "nLLA_exp_max", "nLLA_obs_max")


def find_input_files(input_patterns):
    all_files = set()
    for pattern in input_patterns:
        matches = glob.glob(pattern)
        if not matches:
            print(f"[WARNING] Pattern matched no files: {pattern!r}")
        all_files.update(matches)
    return sorted(all_files)


def find_metadata_for_csv(csv_path):
    """Completed: <basename>.json. Unfinished: sibling metadata.json."""
    same_name = os.path.splitext(csv_path)[0] + ".json"
    if os.path.isfile(same_name):
        return same_name
    sibling = os.path.join(os.path.dirname(csv_path), "metadata.json")
    if os.path.isfile(sibling):
        return sibling
    return None


def read_csv_robust(path):
    """Drops a truncated final row (NaN means cut off mid-write; real rows never are)."""
    if os.path.getsize(path) == 0:
        print(f"[WARNING] Skipping empty file: {path}")
        return None
    try:
        df = pd.read_csv(path, on_bad_lines="warn", engine="python")
    except Exception as e:  # noqa: BLE001 - genuinely want to catch anything and continue
        print(f"[WARNING] Skipping unreadable file {path}: {e!r}")
        return None

    truncated = df.isna().any(axis=1)
    if truncated.any():
        print(f"[WARNING] Dropping {int(truncated.sum())} truncated/short row(s) from {path} "
              f"(likely a process killed mid-write).")
        df = df.loc[~truncated].reset_index(drop=True)

    if df.shape[0] == 0:
        print(f"[WARNING] Skipping file with no usable data rows: {path}")
        return None
    return df


def drop_placeholder_rows(df):
    """Drops rows carrying the NaN/inf likelihood placeholder (mirrors utils.find_placeholder_rows)."""
    if df.shape[1] < N_LIKELIHOOD_COLUMNS:
        return df, 0
    likelihoods = df.iloc[:, -N_LIKELIHOOD_COLUMNS:].to_numpy(dtype=float)
    bad = np.any(np.abs(likelihoods) >= NAN_PLACEHOLDER * (1.0 - 1e-9), axis=1)
    n_dropped = int(bad.sum())
    return df.loc[~bad].reset_index(drop=True), n_dropped


def merge_csv_files(input_patterns, output_file):
    """Excludes files whose columns don't match the rest, instead of unioning with NaNs."""
    all_files = find_input_files(input_patterns)
    if not all_files:
        print("No CSV files found matching the given patterns.")
        return None, []

    frames = []
    used_files = []
    reference_columns = None
    for file in all_files:
        df = read_csv_robust(file)
        if df is None:
            continue
        if reference_columns is None:
            reference_columns = list(df.columns)
        elif list(df.columns) != reference_columns:
            print(f"[WARNING] Skipping {file}: column layout does not match "
                  f"the other files ({df.shape[1]} columns vs "
                  f"{len(reference_columns)}). Merging different analyses "
                  f"or patchsets together is not supported.")
            continue
        frames.append(df)
        used_files.append(file)

    if not frames:
        print("No usable rows found in any matched file.")
        return None, []

    merged_df = pd.concat(frames, ignore_index=True)
    n_total = len(merged_df)

    merged_df, n_placeholder = drop_placeholder_rows(merged_df)
    if n_placeholder:
        print(f"Dropped {n_placeholder} row(s) carrying the NaN/inf likelihood placeholder.")

    n_before_dedup = len(merged_df)
    merged_df = merged_df.drop_duplicates().reset_index(drop=True)
    n_duplicates = n_before_dedup - len(merged_df)
    if n_duplicates:
        print(f"Removed {n_duplicates} duplicate row(s)")
    else:
        print("No duplicates found")

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    merged_df.to_csv(output_file, index=False)
    print(f"Merged CSV saved to {output_file} "
          f"({len(merged_df)} of {n_total} rows kept, from {len(used_files)} of {len(all_files)} files)")

    return merged_df, used_files


def compute_extrema(df):
    """x_min/x_max/y_min/y_max, recomputed since an unfinished chunk lacks them."""
    if df.shape[1] <= N_LIKELIHOOD_COLUMNS:
        return {"x_min": [], "x_max": [], "y_min": [], "y_max": []}
    values = df.to_numpy(dtype=float)
    data_min = values.min(axis=0)
    data_max = values.max(axis=0)
    return {
        "x_min": data_min[:-N_LIKELIHOOD_COLUMNS].tolist(),
        "x_max": data_max[:-N_LIKELIHOOD_COLUMNS].tolist(),
        "y_min": data_min[-N_LIKELIHOOD_COLUMNS:].tolist(),
        "y_max": data_max[-N_LIKELIHOOD_COLUMNS:].tolist(),
    }


def recompute_channel_limits(df, merged_metadata):
    """lower_limits/upper_limits (+ matching scan_limits entry), recomputed
    since backfilling would keep only one chunk's range, not the union."""
    lower = merged_metadata.get("lower_limits")
    upper = merged_metadata.get("upper_limits")
    channels = merged_metadata.get("channels")
    scan_limits = merged_metadata.get("scan_limits")
    if not lower or not upper or not channels:
        return

    variant_idx = next((i for i, c in enumerate(channels) if len(c) == len(lower)), None)
    if variant_idx is None:
        print("[WARNING] Could not match lower_limits/upper_limits to a channels "
              "variant by length; leaving them as backfilled from the first chunk "
              "(may not bound the full merged data).")
        return

    chnames = list(channels[variant_idx].keys())
    new_lower, new_upper = list(lower), list(upper)
    unmatched = []
    for i, ch in enumerate(chnames):
        cols = [c for c in df.columns if c == ch or c.startswith(f"{ch}-")]
        if not cols:
            unmatched.append(ch)
            continue
        new_lower[i] = float(df[cols].to_numpy(dtype=float).min())
        new_upper[i] = float(df[cols].to_numpy(dtype=float).max())

    merged_metadata["lower_limits"] = new_lower
    merged_metadata["upper_limits"] = new_upper
    if scan_limits is not None and variant_idx < len(scan_limits):
        scan_limits[variant_idx] = [[lo, hi] for lo, hi in zip(new_lower, new_upper)]

    if unmatched:
        print(f"[INFO] {len(unmatched)} channel(s) in lower_limits/upper_limits have no "
              f"matching column in the merged table (e.g. {unmatched[0]!r}) - left at "
              "their backfilled value, likely intentionally excluded via remove_channels.")
    print(f"Recomputed lower_limits/upper_limits for {len(chnames) - len(unmatched)}/"
          f"{len(chnames)} channels from the actual merged data.")


def merge_json_metadata(csv_files, computed_extrema, output_json, merged_df=None):
    """Backfills config fields across chunks; see recompute_channel_limits
    for the lower_limits/upper_limits handling when merged_df is given."""
    metadata_paths = []
    seen = set()
    missing_for = []
    for csv_file in csv_files:
        meta_path = find_metadata_for_csv(csv_file)
        if meta_path is None:
            missing_for.append(csv_file)
            continue
        resolved = os.path.abspath(meta_path)
        if resolved not in seen:
            seen.add(resolved)
            metadata_paths.append(meta_path)

    if missing_for:
        print(f"[WARNING] No metadata found for {len(missing_for)} file(s), e.g. {missing_for[0]}")

    if not metadata_paths:
        print("[WARNING] No metadata files found at all - writing the merged CSV without metadata.")
        return None

    nll_max = {key: None for key in
               ("nLL_exp_max", "nLL_obs_max", "nLLA_exp_max", "nLLA_obs_max")}
    loaded_metadata = []
    any_unfinished = False

    for meta_path in metadata_paths:
        try:
            with open(meta_path, "r") as f:
                metadata = json.load(f)
        except Exception as e:  # noqa: BLE001
            print(f"[WARNING] Skipping unreadable metadata file {meta_path}: {e!r}")
            continue
        loaded_metadata.append((meta_path, metadata))

        if not any(key in metadata for key in ("x_min", "nLL_exp_max")):
            any_unfinished = True  # never updated past creation: run was killed/still running

        for key in nll_max:
            entry = metadata.get(key)
            if isinstance(entry, list) and len(entry) == 2 and entry[1] is not None:
                if nll_max[key] is None or entry[1] < nll_max[key][1]:
                    nll_max[key] = entry

    if not loaded_metadata:
        print("[WARNING] No metadata file could be read - writing the merged CSV without metadata.")
        return None

    merged_metadata = {}
    for meta_path, metadata in loaded_metadata:
        for key, value in metadata.items():
            if key in _COMPUTED_KEYS or key in ("seed", "merged"):
                continue
            if key not in merged_metadata or merged_metadata[key] is None:
                merged_metadata[key] = value
            elif value is not None and merged_metadata[key] != value:
                print(f"[WARNING] Inconsistent value for {key!r} across chunks: "
                      f"{merged_metadata[key]!r} vs {value!r} ({meta_path})")

    # Fallback: min(mu=0, mu=1) nLL in the table is a valid upper bound on
    # nLL_*_max (the free fit is at least as good as either fixed-mu point).
    y_min = computed_extrema.get("y_min") or []
    if len(y_min) == N_LIKELIHOOD_COLUMNS:
        # column order per likelihood.py's likelihoods_to_save: [nLL_exp_mu0,
        # nLL_exp_mu1, nLL_obs_mu0, nLL_obs_mu1, nLLA_exp_mu0, nLLA_exp_mu1,
        # nLLA_obs_mu0, nLLA_obs_mu1]
        fallback_columns = {
            "nLL_exp_max": (0, 1), "nLL_obs_max": (2, 3),
            "nLLA_exp_max": (4, 5), "nLLA_obs_max": (6, 7),
        }
        for key, (i_mu0, i_mu1) in fallback_columns.items():
            if nll_max[key] is None:
                best = min(y_min[i_mu0], y_min[i_mu1])
                nll_max[key] = [None, best]
                print(f"[WARNING] {key} missing from all metadata; approximated as the best "
                      f"value found in the merged table ({best:.6g}). This is an upper bound "
                      "on the true maximum-likelihood fit, not the fit itself - re-run "
                      "calculate_Lmax for an exact value.")

    merged_metadata.update(computed_extrema)
    merged_metadata.update(nll_max)
    merged_metadata["merged"] = True
    merged_metadata["partial_merge"] = any_unfinished
    merged_metadata["n_source_files"] = len(csv_files)

    if merged_df is not None:
        recompute_channel_limits(merged_df, merged_metadata)

    with open(output_json, "w") as f:
        json.dump(merged_metadata, f, indent=4)
    tag = "PARTIAL (source run(s) had not finished)" if any_unfinished else "complete"
    print(f"Merged metadata saved to {output_json} [{tag}]")
    return merged_metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge multiple sampling result CSVs (and their metadata) into one "
                    "final table. Works on completed runs (results-*.csv/.json) and on "
                    "unfinished/killed runs (table-*.csv + metadata.json) alike."
    )
    parser.add_argument("input_patterns", nargs="+",
                        help="Wildcard patterns to locate CSV files, "
                             "e.g. 'tables/1911.12606-*/results-*.csv' or "
                             "'tables/1911.12606-*/table-*.csv' for unfinished runs.")
    parser.add_argument("-o", "--output", required=True,
                        help="Base path for the output files (.csv and .json are appended).")

    args = parser.parse_args()
    merged_csv_file = args.output + ".csv"
    merged_json_file = args.output + ".json"

    merged_df, used_csv_files = merge_csv_files(args.input_patterns, merged_csv_file)
    if merged_df is not None:
        extrema = compute_extrema(merged_df)
        merge_json_metadata(used_csv_files, extrema, merged_json_file, merged_df=merged_df)
