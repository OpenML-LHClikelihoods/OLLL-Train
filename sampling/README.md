# Sampling

Generates training data for surrogate models of ATLAS full statistical models.

Given an ATLAS `pyhf` workspace, the sampler walks a random-walk Metropolis
chain over the **per-bin signal yields** and, at every point it visits, records
the yields together with eight log-likelihood values. One row of the output is
therefore one (yields → likelihood) example: exactly what a surrogate has to
learn.

---

## Setup

With `venv`:

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Or with conda:

```bash
conda create -n sampling python=3.11
conda activate sampling
pip install -r requirements.txt
```

## Contents

| path | what it is |
|---|---|
| `sample.py` | The main script. Run this to generate data. |
| `merge.py` | Merge the per-scan result files into one table + metadata. |
| `correct_csv.py` | Filter a merged table before training. |
| `parameters.yaml` | Example input file: global settings plus one document per analysis. |
| `cards/` | One card per analysis — workspace files, channel roles, published background yields, precomputed scan limits. |
| `default_params.py` | Every scan parameter with its default value. |
| `likelihood.py` | The scan itself: model building, the MCMC proposal, the lower-limit probe. |
| `utils.py` | Scan limits, starting points, result merging, metadata. |
| `misc.py` | Logger setup. |
| `name_dict.py` | arXiv number → ATLAS analysis name. |

Workspaces live outside this directory, under `input_folder` (`../data/` by
default), in a subdirectory named after the analysis.

---

## Running the simplest analysis

From this directory:

```bash
python sample.py parameters.yaml --log_dir logs
```

Optional flags: `--start <file.csv>` starts the chains from points in a CSV
of total yields instead of generating them (`--start_index N` picks one row
from that file).

`parameters.yaml` is a multi-document YAML file: the first document holds
settings that apply to every analysis, and each one after it describes a
single analysis, e.g.

```yaml
---
# global settings, applied to every analysis document below
analyses      : ['1911.06660']
input_folder  : '../data/'
output_folder : '../tables/'
processes     : 1
scans         : 1
points        : 100
---
# one document per analysis
analysis : '1911.06660'
include  : cards/1911.06660.yaml
```

`include` pulls in the card, which supplies the workspace files, the channel
roles and the background yields; anything not set anywhere falls back to
`default_params.py`. `analyses` selects which of the documents actually run —
use `'all'` for every one of them, or list the ones you want, so a file can
carry many analyses and you enable them a few at a time.

This `analysis` key is only read for a **multi-document** file like the one
above. A file with just a single YAML document (no global-settings document
at all) uses `name` instead - copying just the per-analysis block above into
its own one-document file, as written, would run nothing.

Both arguments are optional: `sample.py` reads `parameters.yaml` and logs to
`logs/` when they are omitted.

Each analysis's workspace files are expected at `input_folder/<analysis>/`.
If that folder doesn't exist, `sample.py` unpacks `input_folder/<analysis>.tar.gz`
automatically — nothing needs to be unpacked by hand.

### What you get

Under `output_folder`, one directory per **run** of an analysis (not per
scan/chain): `<analysis>-<dir_index>` (`dir_index` just enumerates existing
output folders for that analysis, so a second run doesn't overwrite the
first). With `cluster: True`, a third component is appended,
`<analysis>-<dir_index>-<task_id>`, `task_id` being `SLURM_ARRAY_TASK_ID` (or
`0` outside an array job) — this project's own sweep scripts run this way,
but a local run is simpler with `cluster: False`.

All of that run's chains (`scans`) are merged into one result CSV per
background/patchset pair inside that one directory — an analysis with
several patchsets writes several CSVs there, not several directories. Each
is named after the background file and patchset used, e.g.
`results-BkgOnly-patchset-0.csv` and `results-BkgOnly-patchset-0.json`:

```
SR1cut_cuts-0,SR2cut_cuts-0,nLL_exp_mu0,nLL_exp_mu1,nLL_obs_mu0,nLL_obs_mu1,nLLA_exp_mu0,nLLA_exp_mu1,nLLA_obs_mu0,nLLA_obs_mu1
+4.62152246,+15.64553721,+98.96541935,+100.07598029,+99.58629306,+101.80678991,+98.96541935,+100.07598020,+99.05921692,+100.09343131
```

(the shipped `parameters.yaml` sets `removeCRsVRs: true` for this analysis,
so the three control-region bins aren't sampled or written out — only the
two signal-region columns appear.)

One column per bin, holding the **total yield** (background + sampled signal),
followed by the eight likelihood columns: negative log-likelihood at `mu=0` and
`mu=1`, expected (`nLL_exp`), observed (`nLL_obs`), expected Asimov (`nLLA_exp`), and observed Asimov (`nLLA_obs`). The JSON beside it records the settings, the scan
box and the per-column extrema.

---

## Merging

One scan produces one chunk. Merge chunks from one or more scans/analyses
into a single table + metadata:

```bash
python merge.py '../tables/<analysis>-*/results-*.csv' -o ../tables/<analysis>-merged
```

Also works directly on unfinished runs (`table-*.csv` + `metadata.json`, left
behind by a killed job), so a scan doesn't need to finish to be usable.

---

## Cleaning

Before training a surrogate, filter out points where the optimizer likely
failed to converge. For example:

```bash
python correct_csv.py ../tables/<analysis>-merged.csv -o ../tables/<analysis>-clean.csv \
    --z 5 --nll 400 --delta 100
```

`--z` drops rows by per-column z-score, `--nll` drops rows where any `*_mu1`
likelihood exceeds the threshold, `--delta` drops rows where any
`2*(mu1-mu0)` exceeds it; filters apply in that order. Use `--dry-run` to
preview without writing, `--save-plot`/`--no-plot` to control diagnostic
plots.

---

## The parameters worth knowing

Everything has a default; these are the ones that change what you get.

| parameter | meaning |
|---|---|
| `scans`, `points` | Number of chains and points per chain. `processes` runs chains in parallel. |
| `SR_sigma`, `CR_sigma`, `VR_sigma` | Proposal step size, as a fraction of each bin's range. |
| `start_method` | `'random'`, `'fine-tune'`, `'edges'` or `'default'`. |
| `scan_criterion` | Which likelihood the chain accepts on; `'mu1'` picks one of the `nLL_*_mu1` at random per scan. |
| `sig_rel_unc` | Relative uncertainty on the injected signal. Set it in the **card**, not here — the card wins. |
| `signal_leakage_CR/VR` | Whether signal may appear in control/validation regions; `*_spread` sets how much. |
| `CR_center`, `VR_center` | `'obs'` or `'exp'`. Only steers a one-time warning about a too-small leakage spread — it doesn't change the computed scan limits, and isn't checked against the card's stored `scan_limits_context`. |
| `removeCRsVRs` | Drop every CR/VR channel from the fit entirely. Requires `signal_leakage_CR` and `signal_leakage_VR` both off. |
| `remove_channels` | Drop specific named channels from the fit. No signal-leakage requirement (unlike `removeCRsVRs`). |
| `low_lim_samples` | Bisection steps in the lower-limit probe. See below. |
| `fit_bkg` | `False` (default): use the card's `bkg_yields`/`bkg_unc` directly. `True`: fit them from the workspace instead, using `bkg_unc_samples` samples. |
| `bkg_unc_samples` | Only read when `fit_bkg: True` (see above) — otherwise it has no effect at all. |

---

## Cards

A card describes one analysis. The essentials:

```yaml
bkgfiles  :                       # background-only workspace, one per patchset
    - Region-combined/BkgOnly.json
patchsets :                       # signal patchsets
    - Region-combined/patchset.json
channels  :                       # channel -> role, in the order below
    -   QCR1cut_cuts : 'CR'
        SR1cut_cuts  : 'SR'
bkg_yields :                      # published background, one entry per BIN
    - 73.0
bkg_unc :                         # its uncertainty, same order
    - 8.0
```

Two things to watch:

- `bkg_yields` and `bkg_unc` are indexed **per bin**, not per channel. A channel
  split into three bins needs three entries.
- The order that matters is **this card's own `channels` list**, not the
  workspace JSON's internal order: `sample.py` matches each bin to the model
  by name, then reads `bkg_yields`/`bkg_unc` off in the card's order. That
  order is also often not the order the paper's table uses. Reorder when
  copying published numbers to match the card's `channels` list; getting this
  wrong puts one region's uncertainty on another and silently distorts its
  scan box.

`bkgfiles` and `patchsets` are paired up by position, one background file
per patchset. If `bkgfiles` has a single entry but `patchsets` has several,
that one background file is reused for all of them (e.g. `1908.08215.yaml`:
one `bkgonly.json` shared by three patchsets). A `patchsets` entry can also
be written `[file.json, True/False]` instead of a bare filename, to enable
or skip that patchset without deleting the line.

Control and validation regions are centred on their *observed* count with a
range of `± obs * spread`, so their `bkg_yields` entries never reach the scan
limits — they appear only in the printed table and the metadata.

Everything below the `# --- scan limits` marker is the precomputed scan box and
the settings it belongs to. Edit it only as described below — the two blocks
have to stay consistent with each other.

### A card always wins

The card is merged **on top of** the analysis document, so a value set in both
places takes the card's. The sampler warns when a document sets a key the card then overrides.

___

# Advanced settings

## Scan limits, and why the first run can be slow

Each bin is scanned over a box. The upper end is a closed-form estimate. The
lower end starts from a closed-form candidate and is then **probed**: signal is
injected and the likelihood evaluated, because a background subtraction that is
too aggressive makes the model undefined. That probe is by far the most
expensive part of a scan — hours on a large workspace.

The cards ship with the answer precomputed, so a normal run just loads it:

```
Scan limits mode: LOADED from the parameter card (5 bins, computed for sig_rel_unc=0.0,
CR/VR spread 0.1/0.1). Skipping the lower-limit probe.
```

The card records what those limits were computed with in `scan_limits_context`,
and the sampler checks your run against it. Change `sig_rel_unc`, or widen a
leakage spread, and the stored limits no longer describe your run, so it works
them out itself:

```
Not using the card's scan limits for patchset.json (card->run: sig_rel_unc 0.0->0.2).
Computing them now, which can be slow. See README to store them in the card.
```

Two settings are reported but do **not** discard the stored limits:

- `low_lim_samples` — how finely the lower limit is searched for. Asking for
  more than the card was built with only warns: a coarser search returns a limit
  that is conservative, never unsafe.
- `removeCRsVRs` / `remove_channels` — the lower-limit search always evaluates
  the full model, so recomputing after a removal returns the same numbers. Note
  that the scan itself *does* drop the channels, so the limits were established
  on a slightly larger model than the one being sampled.

### Keeping limits for a configuration you use often

The recomputed values are printed as the `Scan limits` table and saved in the
run's metadata JSON as `lower_limits` / `upper_limits`. To stop paying for them
every time, copy them into the card:

1. Run once with your settings and let the sampler compute the limits.
2. Open the run's metadata JSON (named after the result CSV, e.g.
   `results-BkgOnly-patchset-0.json`) and take `lower_limits` and
   `upper_limits` — they are TOTAL yields, in the card's bin order, exactly
   the form the card wants.
3. Replace the `scan_limits` entry for that patchset with `[min, max]` pairs
   built from them, one per bin.
4. Update `scan_limits_context` to the settings you just ran with, so the
   sampler can confirm the two match.

Steps 3 and 4 go together: a `scan_limits` block that does not agree with its
context is the one thing the sampler cannot detect.

---

## Switching the GPU on

The scan runs on CPU by default: `likelihood.py` sets `CUDA_VISIBLE_DEVICES=-1`
and `sample.py` forces JAX onto `cpu`. To use a GPU instead, remove/comment
out the `os.environ["CUDA_VISIBLE_DEVICES"] = "-1"` line near the top of
`likelihood.py`, and the `jax.config.update('jax_platforms', 'cpu')` line in
`sample.py`; TensorFlow will then pick up a visible GPU automatically. Note
that the `jax` build pinned in `requirements.txt` is CPU-only, so using a GPU
for the JAX-backed parts also needs a CUDA-enabled `jaxlib` installed
separately. In testing, this made the scan slower rather than faster: each point is a
small, independent evaluation, so GPU kernel-launch and data-transfer
overhead outweighs the actual compute, and the scan's parallel worker
processes would all contend for the same GPU instead of really running in
parallel. So it isn't the default - but it's there to try.

---
## Author

Rafał Maselek
[rafal.maselek@ijs.si](mailto:rafal.maselek@ijs.si)
ORCID [0000-0002-5558-8249](https://orcid.org/0000-0002-5558-8249)

