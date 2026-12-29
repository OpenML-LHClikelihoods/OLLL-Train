# Run the paper models

Run the commands from `OLLL-Train/validation_limits`. The cards use ONNX
filenames and resolve relative paths from the directory containing each YAML file.
Each card selects one exact export and its official ATLAS reference.

Validating a different export? See [Validate a new ONNX model](#validate-a-new-onnx-model).

## Start a session

From the repository root, use the existing environment on this machine.

```bash
conda activate sampling
cd validation_limits
export OPENBLAS_NUM_THREADS=1
```

On a new machine follow the [installation steps](#installation-and-quickstart).
Place or symlink each ONNX file beside its YAML card to use the commands
below unchanged. Model files and links under `cards/` are ignored by Git.
To keep your exports elsewhere, pass the model directory on each run.

```bash
python validate.py cards/1911.06660.yaml --onnx-dir /path/to/models --check-inputs
```

See the
[card path examples](#reading-and-adding-cards) for data and reference paths.

## Choose a model

The last two columns give the number of published points and an example
mass pair in GeV. Use the two absolute masses even for a mass-splitting plot.
For example, `175,160` gives a 15 GeV splitting. The `unc22` cards load
separate networks trained with 22% relative signal uncertainty. All other
cards use no additional signal uncertainty.

| Card | ATLAS SUSY | Process | Figure | Points | Example |
|---|---|---|---|---:|---|
| [1908.08215](cards/1908.08215.yaml) | 2018-32 | Chargino pairs via WW | 7(a) | 106 | 125,1 |
| [1909.09226](cards/1909.09226.yaml) | 2019-08 | Chargino–neutralino via Wh | 6 | 125 | 1000,0 |
| [1911.06660](cards/1911.06660.yaml) | 2018-04 | Direct staus, L + R | 7(a) | 57 | 120,1 |
| [1911.12606-EWKinos-unc22](cards/1911.12606-EWKinos-unc22.yaml) | 2018-16 | Wino–bino, same signs | 14(c) | 82 | 175,160 |
| [1911.12606-EWKinos](cards/1911.12606-EWKinos.yaml) | 2018-16 | Wino–bino, same signs | 14(c) | 82 | 175,160 |
| [1911.12606-Sleptons-unc22](cards/1911.12606-Sleptons-unc22.yaml) | 2018-16 | Degenerate sleptons | 16(a) | 75 | 60,59.5 |
| [1911.12606-Sleptons](cards/1911.12606-Sleptons.yaml) | 2018-16 | Degenerate sleptons | 16(a) | 75 | 60,59.5 |
| [2106.01676-Offshell](cards/2106.01676-Offshell.yaml) | 2019-09 | Off-shell WZ, wino–bino (+) | 16(a) | 125 | 200,180 |
| [2106.01676-Onshell](cards/2106.01676-Onshell.yaml) | 2019-09 | On-shell WZ, wino–bino (+) | 16(a) | 117 | 200,50 |

## Prepare local inputs

Edit the paths in your chosen card first. Supply the ONNX export locally.
Downloaded HEPData tables, digitized bands and run outputs stay outside
Git. To fetch the pinned archive and numerical contours and verify the
inputs, substitute your card in these commands.

```bash
python download_inputs.py cards/1911.12606-EWKinos.yaml
python validate.py cards/1911.12606-EWKinos.yaml --check-inputs --agent-help
```

For the optional experimental band, follow [the digitization instructions](#digitization-provenance).

## Run one model

In each block the first command is an optional one-point test. The second
runs the full grid. Run either line independently. Trial results stay in
`outputs/trial/`, separate from the full comparison. Use `--workers 1` if memory is tight.

### 2018-32 · Chargino pairs via WW · no extra uncertainty

```bash
python validate.py cards/1908.08215.yaml --mass 125,1 --output-dir outputs/trial/1908.08215 --resume
python validate.py cards/1908.08215.yaml --workers 2 --resume
```

### 2019-08 · Chargino–neutralino via Wh · no extra uncertainty

```bash
python validate.py cards/1909.09226.yaml --mass 1000,0 --output-dir outputs/trial/1909.09226 --resume
python validate.py cards/1909.09226.yaml --workers 2 --resume
```

### 2018-04 · Direct staus, L + R · no extra uncertainty

```bash
python validate.py cards/1911.06660.yaml --mass 120,1 --output-dir outputs/trial/1911.06660 --resume
python validate.py cards/1911.06660.yaml --workers 2 --resume
```

### 2018-16 · Wino–bino, same signs · 22%

```bash
python validate.py cards/1911.12606-EWKinos-unc22.yaml --mass 175,160 --output-dir outputs/trial/1911.12606-EWKinos-unc22 --resume
python validate.py cards/1911.12606-EWKinos-unc22.yaml --workers 2 --resume
```

### 2018-16 · Wino–bino, same signs · no extra uncertainty

```bash
python validate.py cards/1911.12606-EWKinos.yaml --mass 175,160 --output-dir outputs/trial/1911.12606-EWKinos --resume
python validate.py cards/1911.12606-EWKinos.yaml --workers 2 --resume
```

### 2018-16 · Degenerate sleptons · 22%

```bash
python validate.py cards/1911.12606-Sleptons-unc22.yaml --mass 60,59.5 --output-dir outputs/trial/1911.12606-Sleptons-unc22 --resume
python validate.py cards/1911.12606-Sleptons-unc22.yaml --workers 2 --resume
```

### 2018-16 · Degenerate sleptons · no extra uncertainty

```bash
python validate.py cards/1911.12606-Sleptons.yaml --mass 60,59.5 --output-dir outputs/trial/1911.12606-Sleptons --resume
python validate.py cards/1911.12606-Sleptons.yaml --workers 2 --resume
```

### 2019-09 · Off-shell WZ, wino–bino (+) · no extra uncertainty

```bash
python validate.py cards/2106.01676-Offshell.yaml --mass 200,180 --output-dir outputs/trial/2106.01676-Offshell --resume
python validate.py cards/2106.01676-Offshell.yaml --workers 2 --resume
```

### 2019-09 · On-shell WZ, wino–bino (+) · no extra uncertainty

```bash
python validate.py cards/2106.01676-Onshell.yaml --mass 200,50 --output-dir outputs/trial/2106.01676-Onshell --resume
python validate.py cards/2106.01676-Onshell.yaml --workers 2 --resume
```

## Alternate EWKino hypothesis

Figure 14(c) is the default. For the opposite-sign interpretation in Figure
14(b), these cards use the corresponding patches and HEPData tables.

```bash
python validate.py cards/alternate/1911.12606-EWKinos-14b.yaml --workers 2 --resume
python validate.py cards/alternate/1911.12606-EWKinos-unc22-14b.yaml --workers 2 --resume
```

## Test four and eight outputs

The [MSE](cards/local/stau470-MSE.yaml) and
[HETEROSC](cards/local/stau470-HETEROSC.yaml) cards target the 470-row
stau experiment. Supply the corresponding exports locally. Both use the
same 57 published mass points.

```bash
python validate.py cards/local/stau470-MSE.yaml --workers 2 --resume
python validate.py cards/local/stau470-HETEROSC.yaml --workers 2 --resume
```

## Check or run all nine

The first loop checks local files and reference checksums without fits.
The second runs each default card sequentially and stops on a command error.

```bash
for card in cards/*.yaml; do
    python validate.py "$card" --check-inputs --agent-help || break
done
```

```bash
for card in cards/*.yaml; do
    python validate.py "$card" --workers 2 --resume || break
done
```

Use **Ctrl+C** to interrupt. Repeat the same command or loop to reuse
completed points. Fitting all nine grids can take substantial time.

## Read the results

Open `outputs/<card name without .yaml>/`. For example, the default EWKino
run writes `outputs/1911.12606-EWKinos/expected_bands.pdf`.

- **`expected_bands.pdf` and `expected_bands.png`** compare a priori expected,
  a posteriori expected and observed limits from left to right. Full pyhf
  appears above training-matched pyhf. Both expected columns show pyhf
  ±1σ and ±2σ bands and the optional digitized ATLAS ±1σ band. Observed
  contours have no bands. See [expected exclusion bands](#expected-exclusion-bands)
  to replot saved fits.
- `limits.pdf` compares ONNX and training-matched pyhf with ATLAS.
- `full.pdf` adds original pyhf. For compressed spectra use `splitting.pdf`
  for the parent mass versus mass splitting view. Only complete grids
  produce calculated contours.
- `report.json` lists failed fits, out-of-range predictions, agreement and
  boundary distances. Inspect this even after a successful command.
- `results.csv` contains pointwise CLs. `grid.csv` contains signal yields.

## Installation and quickstart

Install the external `hep_olll` package. The examples use a sibling checkout
for installation. The model can live anywhere.
The tested environment used Python 3.11.18, [these pins](requirements.txt) and
hep-olll 0.1.2 at commit `dce939b23a44f8d5032d88b5ce189ed0a02f6c3c`.
From the OLLL-Train root run

```bash
cd validation_limits
python3.11 -m venv /tmp/olll-validation
source /tmp/olll-validation/bin/activate
python -m pip install -r requirements.txt -e ../../OLLL
export OPENBLAS_NUM_THREADS=1
python validate.py cards/1911.06660.yaml --check-inputs
python validate.py cards/1911.06660.yaml --extract-grid
python validate.py cards/1911.06660.yaml --workers 2 --resume
python validate.py cards/1911.12606-EWKinos.yaml --workers 2 --resume
python -m unittest -v
```

Run all examples from this directory. Tests include the nine local exports,
seven workspace pairs, a Table 7 yield check, real native pyhf comparisons
and controlled multi-bin, leakage, cache and archive cases.

Use `--onnx PATH` for an individual export. The stau comparison uses only the
paper file named in its card. Use `--output-dir PATH` to isolate runs, especially
when changing subsets. The default directory is `outputs/<card stem>/`.
`--workers` selects processes, default one. Large workspaces can require
substantial RAM per worker. Workers retire after one large or four small
points. Each finished result is saved atomically. `--resume` reuses successful
points with the same resolved configuration, input hashes, calculation source
hashes and package versions. A point selected for a new native cross-check
is refitted if its cached result lacks that check.

```bash
python validate.py cards/1911.06660.yaml --mass 120,1 --mass 280,1 --output-dir outputs/check
python validate.py cards/1911.12606-EWKinos.yaml --process Higgsino \
    --extract-grid --output-dir outputs/higgsino
python validate.py cards/1911.12606-EWKinos-unc22.yaml --mass 175,160
```

Repeat `--mass x,y` in GeV in card order. `--process` accepts the card's
process name or an exact category for cards with one discrete coordinate.
Changing category or using an alpha other than 0.05 disables the default reference. Use a new card for a
different reference. Input checks resolve and verify the pair without fitting.
Grid extraction saves one row per patch with all original channel bins,
including those later dropped for training.

## Validate a new ONNX model

Start with the [installation steps](#installation-and-quickstart) and run the
commands below from `validation_limits/`. The example uses a new export of
the Figure 14(c) EWKino model. Replace the template and mass point if your
analysis or signal hypothesis differs.

### 1. Choose a starting card

**For a retrained model with the same physics selection**, copy the matching
card and give the export its own name. Keeping local cards in a subdirectory
also keeps them out of the nine-model loop above.

```bash
mkdir -p cards/local
card=cards/local/my-ewkino-v2.yaml
cp -n cards/1911.12606-EWKinos.yaml "$card"
out=outputs/my-ewkino-v2
```

Edit `model` in the copy to point to the new ONNX file. Moving the card
one directory deeper requires adding `../` to each relative data and
reference path, including the optional band file. For a one-off comparison you
can instead pass `--onnx /absolute/path/to/export.onnx` on **every** validation
command using the original card. Always choose a distinct `--output-dir`
in that case because the default output name comes from the card.

**For a new analysis or hypothesis**, use the [card field guide](#reading-and-adding-cards)
and work through these checks before fitting.

1. Match `analysis` to the export's `source.arxiv`. Identify the background
   workspace and signal patchset used for training. Check the published
   member names and local paths separately. The validator reads the workspace
   filename from the export and uses the first entry of `patchsets` when present.
2. Set `bsm_process`, `masses` and `select` from the patchset metadata.
   Select one hypothesis per mass pair. For example, opposite and same
   neutralino signs can share masses but have different signal yields.
   The validator interpolates in log splitting for `delta_mass: true` tables,
   for `[mN2, mN1]` and for the 1911.12606 slepton grid `[mL, mN1]`.
   Check the axis convention before using those labels for another search.
3. Replace the template's archive URL, DOI, checksums and official references.
   Match the process, selection, confidence level and axes to the published
   figure. Use `official: []` if no compatible contour exists. You can still
   compare ONNX with pyhf. For missing tables or optional bands, use the
   [input discovery skill](../.agents/skills/find-validation-inputs/SKILL.md).
4. Confirm the export works with the OLLL adapter and uses `total_yields`.
   Check channel order, removed regions, CR/VR centers, signal leakage and
   `sig_rel_unc` against the training run. Supply missing settings only from
   that run. A copied fallback value can silently change the matched model.

### 2. Check the inputs and inspect the signal grid

```bash
python validate.py "$card" --output-dir "$out" --check-inputs --agent-help
python validate.py "$card" --output-dir "$out" --extract-grid
head -n 3 "$out/grid.csv"
```

These steps perform no fits. Check `report.json` for the resolved
`config.onnx`, input hashes, metadata overrides, point count and reference
status. If results already exist, look in `inputs.json` instead. Review
`missing.json` for unavailable inputs. A missing optional band leaves
the experimental shading out of the plot.

Check the selected patch names and a few per-bin yields in `grid.csv`.
Choose an actual `x,y` pair from that file. Even on a splitting plot,
`--mass 175,160` means two absolute masses in GeV, giving a 15 GeV splitting.

### 3. Test one point before running the full grid

```bash
python validate.py "$card" --mass 175,160 --output-dir "$out/trial" --resume
```

Inspect `trial/report.json` for fit failures and warnings. In
`trial/results.json`, check that `original`, `matched` and `onnx` all
returned results. Investigate out-of-range inputs and unexpected differences
in the [signal construction](#signal-direction-and-likelihoods) before scaling up.

### 4. Run and interpret the full comparison

```bash
python validate.py "$card" --output-dir "$out" --workers 2 --resume
```

Open `expected_bands.pdf` and compare ONNX with **matched pyhf** first.
This comparison tests the network against the likelihood it was trained
to approximate. Compare **matched pyhf with full pyhf** to see how the
training choices affect the limit. Finally, compare full pyhf with the
published contours where available. Check all three columns and review
[failed fits, grid coverage and boundary distances](#outputs-and-limitations)
before quoting a result. A single-point run cannot establish contour agreement.

## Reading and adding cards

The minimal physics selection for the same-sign wino–bino model is

```yaml
analysis: '1911.12606'
bsm_process: EWKinos
masses: [mN2, mN1]
select: {kind: WinoBino_noWeight}
alpha: 0.05
```

Copy a complete card and edit the selection and input fields together.
The supplied cards use filenames for models and relative paths for data
and references. Absolute paths also work in private cards. `--onnx` overrides the card's model, and `--onnx-dir` replaces
only its parent directory. `--data-dir` explicitly requests the conventional
analysis subdirectory and archive under that root.

Example local inputs for a custom installation

```yaml
model: /srv/olll/models/compressed.onnx
archive: /srv/atlas/1911.12606.tar.gz
workspace_file: /srv/atlas/extracted/EWKinos_bkgonly.json
patchset_file: /srv/atlas/extracted/EWKinos_patchset.json
workspace: statistical_models/EWKinos_bkgonly.json
patchset: statistical_models/EWKinos_patchset.json
```

Keep `workspace` and `patchset` as the published member names.
Use `workspace_file` and `patchset_file` for the actual files on disk.
The archive is optional with both extracted files. The two extracted
paths are optional with an archive, except when requesting `--extract`.

| Field | Meaning |
|---|---|
| `analysis`, `model` | Quoted arXiv identifier and ONNX filename or path |
| `workspace`, `patchset` | Published JSON member names inside the archive |
| `reference`, `archive_url`, `archive_sha256` | Published resource DOI, direct HEPData resource and verified archive digest |
| `bsm_process`, `select` | Process label and exact coordinate filters such as `{chirality: degenerate}` |
| `masses` | Two patchset labels in parent, daughter order. Require distinct points with parent mass above daughter mass |
| `alpha` | Exclusion threshold. The supplied official tables correspond to 0.05 |
| `official` | List of tables with file, convention, process, optional select, figure, DOI, URL and SHA256. Set `delta_mass: true` for a mass-splitting ordinate. Use an empty list without a compatible table |

Metadata wins over conflicting training settings. Warnings retain both values.
Fallback fields use the ONNX names `channels`, `obs_yields`, `bkg_yields`,
`input_type`, `x_min`, `x_max`, `remove_channels`, `removeCRsVRs`, `fit_bkg`,
`sig_rel_unc`, `CR_center`, `VR_center`, `signal_leakage_CR` and
`signal_leakage_VR`. The default `sig_rel_unc: 0` disables the additional signal systematic.
Legacy `null` values are read as zero. A null region center carries no location. The two older
retained-CR exports use card value `obs` consistent with their recorded
scan intervals and the sampler's central values. Missing required settings
stop calculation. The external adapter also requires its preprocessing metadata.

### Signal direction and likelihoods

* **Original** applies every JSON Patch operation to a copy of the background.
  The published signal systematics, control channels and correlations survive.
  Each channel's added sample names identify its signal. Sum their values by
  bin index. There is no further luminosity or cross-section scaling.
* **Matched** uses the same Spey-pyhf workspace interpreter and
  [modifier builder](../sampling/signal_modifiers.py) as sampling. Inject the
  signal once, with `mu_SIG` and shared luminosity. A nonzero uncertainty adds
  one correlated `signalUncertainty` histosys with relative up/down shifts
  and a zero floor. Remove whole configured channels after injection.
  `fit_bkg` concerns sampling background estimates. Channel retention controls
  which data constrain nuisance parameters during validation.
* **ONNX** calls the external NNAdapter on explicit totals
  $x_i(\mu)=c_i+\mu s_i$ with `yields_are_signal_yields=False`. Use the
  `obs_yields` order after dropping removed channels. Signal regions use
  `bkg_yields`. Retained CR/VR centers use observations for `obs` or background
  for `exp`. Both matched calculations retain published leakage when enabled
  and set only the disabled signal components to zero. Never inject the
  center into pyhf as signal. The uncertainty model is already learned.

### Test statistic

Use the bounded one-sided profile statistic of
[Cowan et al., sections 2 and 3](https://arxiv.org/abs/1007.1727) at
$\mu=1$. With $f=-\log L$ profiled over nuisance parameters, evaluate

$$q=2[f(1)-\min_{0\leq\mu\leq1} f(\mu)].$$

The bounded search gives zero for an increasing likelihood up to the test
point and uses the physical zero boundary for a deficit. pyhf profiles the
observations from two starts and includes the endpoints. For Asimov data the
generating background parameters attain the minimum. The network uses 21
samples on the signal direction and bounded scalar refinement of every local
minimum including endpoint brackets. Its four outputs are offsets from the
corresponding zero-strength NLL, with an arbitrary additive constant removed
again through profiling.

| NNAdapter pair (suffixes 0 and 1) | Dataset |
|---|---|
| `nll_obs` | Observations |
| `nll_exp` | Nominal background expectation |
| `nllA_exp` | Background Asimov at nominal nuisance values |
| `nllA_obs` | Background Asimov at the conditional fit to observed data with signal fixed to zero |

For observed CLs use $q$ from observations and $q_A$ from the conditional
Asimov likelihood. For a priori expectations pair nominal and nominal Asimov.
For a posteriori expectations use conditional Asimov for both. All pyhf
Asimov vectors include auxiliary observations. With $a=\sqrt{q_A}$ and
$z=\sqrt q$ for $q\leq q_A$, otherwise $z=(q+q_A)/(2a)$, compute

$$\mathrm{CL}_s=\Phi(-z)/\Phi(a-z).$$

Use log Gaussian tails and return one for zero Asimov sensitivity. Exclude
when CLs is below alpha. Compare first, middle and last selected points with
`pyhf.infer.hypotest` on observed and nominal data, using the conditional
median expected return for the posterior comparison. Small discrepancies
can arise from optimizer tolerances. Multiple local optima and weakly
constrained normalizations deserve attention after removing control regions.

## Official references and retrieval

The [stau paper](https://arxiv.org/abs/1911.06660) Table 7 gives 9.8 and 7.2
events at (120, 1) GeV, consistent with the combined patch. Figure 7(a)
covers degenerate left- and right-handed staus. Use its [observed](https://doi.org/10.17182/hepdata.92006.v2/t3)
and [expected](https://doi.org/10.17182/hepdata.92006.v2/t4) tables.
The archive omits (100, 60) and (120, 80) for zero sensitivity.
The [compressed search](https://arxiv.org/abs/1911.12606) likelihood README
identifies `WinoBino_noWeight` with a positive product of signed neutralino
mass eigenvalues, as in Figure 14(c) [observed](https://doi.org/10.17182/hepdata.91374.v5/t6)
and [expected](https://doi.org/10.17182/hepdata.91374.v5/t5). Both EWKino
exports use this default. The separate `cards/alternate/` cards pair
`WinoBino_MllWeight` with Figure 14(b) [observed](https://doi.org/10.17182/hepdata.91374.v5/t4)
and [expected](https://doi.org/10.17182/hepdata.91374.v5/t3). The hypotheses
have different dilepton spectra, so each needs its own signal patches and fits.

The `splitting` plot shows the common chargino and second neutralino mass
$m(\tilde\chi^\pm_1)=m(\tilde\chi^0_2)$ on the horizontal axis and
$m(\tilde\chi^0_2)-m(\tilde\chi^0_1)$ on the vertical axis. For example,
`--mass 175,160` selects the plotted point (175, 15) GeV.
The CSV files retain the two absolute masses. Both publications' tables
label the expected contour without specifying a conditional or nominal fit.
It appears as contextual information in both expected panels. A card may
instead assign `prior` or `posterior` when documented.

The other default selections have their own numerical HEPData tables.
Use the card's DOI and checksum for the exact version.

| Analysis | Hypothesis | Observed and expected tables |
|---|---|---|
| 1908.08215 | W-mediated chargino pairs, Fig. 7(a) | [Observed](https://doi.org/10.17182/hepdata.89413.v4/t19), [expected](https://doi.org/10.17182/hepdata.89413.v4/t20) |
| 1909.09226 | Wh, Fig. 6 | [Observed](https://doi.org/10.17182/hepdata.90607.v4/t13), [expected](https://doi.org/10.17182/hepdata.90607.v4/t16) |
| 1911.12606 | Degenerate sleptons, Fig. 16(a) | [Observed](https://doi.org/10.17182/hepdata.91374.v5/t10), [expected](https://doi.org/10.17182/hepdata.91374.v5/t9) |
| 2106.01676 | Positive-sign off-shell WZ, Fig. 16(a) | [Observed](https://doi.org/10.17182/hepdata.95751.v2/t29), [expected](https://doi.org/10.17182/hepdata.95751.v2/t30) |
| 2106.01676 | Positive-sign on-shell WZ, Fig. 16(a) | [Observed](https://doi.org/10.17182/hepdata.95751.v2/t31), [expected](https://doi.org/10.17182/hepdata.95751.v2/t32) |

The resolver tries each configured extracted file, then searches the
configured archive by suffix, allowing a unique basename fallback. It verifies the canonical
background digest stored in the patchset. The report records raw SHA256 hashes
separately. The only network entry point is the explicit downloader.

```bash
python download_inputs.py cards/1911.06660.yaml
python download_inputs.py cards/1911.12606-EWKinos.yaml --extract
python validate.py cards/1908.08215.yaml --check-inputs --agent-help
```

The downloader requires `curl` on PATH. It verifies archive and table hashes and checks table DOIs.
Optional extraction reads only the two requested regular JSON members into
card-defined paths. Existing different files are refused. If ATLAS updates
a resource, inspect the version, hypothesis and numerical contents before
changing any pin. Point `model` at the desired local ONNX export.
Missing or mismatched official files leave reference status incomplete while
fits proceed. In Codex ask “Use $find-validation-inputs with
`validation_limits/outputs/1908.08215/missing.json` and the matching card.”
The [skill](../.agents/skills/find-validation-inputs/SKILL.md) searches
authoritative sources and attempts digitization of a matching experimental
band if numerical edges are unavailable. It records approximation provenance.
For numerical inputs only, say so when invoking the skill.

## Outputs and limitations

* `grid.{json,csv}`, `results.{json,csv}` and `report.json` preserve inputs,
  settings, versions, individual failures, optimizer boundaries, native checks,
  classification counts and deviations. The report lists disagreeing
  coordinates with both CLs values and any out-of-domain bins. Raw network scans and zero-input
  offsets use twice-NLL units. An expected profile falling more than 0.01
  below its zero-input value is flagged. `outside` lists active bin indices
  leaving the recorded feature box. These predictions remain in comparisons.
* `limits` and `full` show the same calculated grid with the latter adding
  the original pyhf result. Blue dashes overlay red where the curves coincide.
  `signals`, `pointwise`, `profile_*`, `disagreement` and `displacement`
  are diagnostics. For compressed spectra, `splitting` projects the same
  vertices onto a mass-splitting axis. All figures have PNG and PDF versions.
* `boundaries.json` contains polyline vertices from linear CLs interpolation
  on one Delaunay mesh. For EWKinos and compressed sleptons, normalize parent mass and log mass
  splitting by their respective ranges before triangulation. Evaluate CLs on
  a 601 × 601 grid augmented with all published coordinates. Stay inside the
  convex hull and mask triangles spanning more log splitting than the largest
  adjacent step in any fixed-parent column. This avoids bridging the gap
  between 5 and 60 GeV at the low-mass edge. The mesh is shared by both
  pyhf models and ONNX. Official tables keep their published vertices.
  The contour is free to bend inside the hull. Grid refinement adds no fits.
  Mask triangles touching failed or unphysical vertices.
  No extrapolation beyond the hull or smoothing is applied. Explicit mass subsets
  skip contour interpolation. Use the complete grid for quoted limits.
  Bidirectional nearest-point distances sample each segment at intervals
  of at most 1 GeV in the plotted mass plane. Median and maximum distances
  include differences in endpoints and coverage. A missing crossing has
  no distance. Geometric comparisons with unspecified expected curves
  cannot identify their statistical convention.
* Inspect failed point names, native deviations above 0.0002, and training
  range flags before interpreting a shift. Decrease workers for memory
  pressure. Resume after fixing an input or optimizer problem. Asymptotic
  statistics may be inaccurate with sparse counts. Neither a small network
  error nor agreement with the training likelihood guarantees reproduction
  of the experimental contour.

## Expected exclusion bands

For Figure 14(c), the full model has 44 signal regions and six control regions. Matching
removes the six one-lepton plus one-track signal regions and retains
the six control regions with signal leakage. The matched signal uses
the training modifiers described above. The 22% model adds its shared
uncertainty to this signal. The full ATLAS model is unchanged.

Full-grid validation creates `expected_bands.pdf` and `expected_bands.png`.
Replot completed runs without any fits using

```bash
python bands.py outputs/1911.12606-EWKinos outputs/1911.06660
```

The CSV and JSON files named `expected_bands` contain the five background-only
CLs quantiles at signal strength one. With the pyhf normal asymptotic
convention, compute $\Phi(n-\sqrt{q_A})/\Phi(n)$ for $n=-2,-1,0,1,2$.
The nominal and conditional Asimov statistics give the two expected columns.
Inside each supported triangle the shaded area satisfies
$CL_{s,-n} \leq \alpha \leq CL_{s,+n}$ under linear interpolation.
These are pointwise expected-limit bands under repeated background-only
experiments. They do not measure network error or the precision of a
fitted likelihood. A band can end at the edge of the signal grid.

The black ATLAS expected curve uses the numerical HEPData table. Gold
hatching is a **digitized approximation** of the published experimental
±1σ polygon. The same reference appears in both expected columns when the
expected convention is unspecified. No experimental ±2σ band is inferred.
For 2106.01676 the published combined WZ envelope is inapplicable to the
individual on-shell and off-shell selections, so those plots show pyhf
bands only.

### Digitization provenance

The files under `references/bands/` contain the arXiv PDF URL and SHA256,
page, drawing indices, axis calibration and numerical median DOI for each
polygon. PDFs retrieved 2026-12-29. Figure 14(b), 14(c) and 16(a) of
1911.12606 use log splitting. Other figures use linear masses.
Only the [input skill](../.agents/skills/find-validation-inputs/SKILL.md)
handles PDF extraction. Ordinary validation stays offline and requires
no PDF tools. To request a missing band, ask Codex “Use
$find-validation-inputs to obtain the expected uncertainty band for
`validation_limits/cards/1911.12606-EWKinos.yaml`.”

On the corresponding expected item under `official`, `file` points to the
numerical median and `band_file` points to a separate digitized polygon.
`band_sha256` pins that polygon. Omit `band_file` or set it to null to
disable the overlay. Missing or invalid polygons leave the pyhf bands
and official median available. With `--agent-help` the manifest includes
unavailable bands. To refresh only the band on an older run, supply the
matching card explicitly. The fit inputs and median stay unchanged.

```bash
python bands.py outputs/1911.12606-EWKinos --card cards/1911.12606-EWKinos.yaml
```

Compare the PDF hashes before reusing drawing indices. The script aligns
the expected median in PDF coordinates to the HEPData polyline in both
directions and applies that transformation to the colored polygon. The
maximum coordinate discrepancy for the six calibrations was below 0.052
PDF points. This measures median alignment only. The extracted polygon
has no independent experimental precision guarantee.
