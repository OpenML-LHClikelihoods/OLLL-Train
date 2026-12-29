---
name: find-validation-inputs
description: Find and verify missing OLLL-Train workspaces, numerical contours and expected uncertainty bands. Attempt digitization of compatible ATLAS experimental bands when numerical edges are unavailable.
---

Read the requested YAML card and any report or missing.json manifest. Work on the requested inputs. For expected uncertainty bands, attempt the extraction here, even when the median is already available and no manifest exists. Validation itself runs offline.

Match the ONNX source, publication, luminosity, energy, figure panel, mass axes, decay chain, discrete hypothesis, signs, chirality and region combination. Prefer versioned HEPData tables and HistFactory archives. Check the patchset background digest. Record full absolute local paths, source URLs, figure, hypothesis, retrieval date and SHA256. Preserve existing inputs.

For exclusion bands, first check numerical tables and the collaboration page. Distinguish the expected experimental ±1σ band from observed theory variations. Check whether the expectation is nominal or conditional. Leave an unspecified fit convention as expected. Never transfer a combined band to an individual selection, including the separate 2106.01676 WZ cards.

If numerical edges are unavailable, attempt digitization from the matching paper PDF. Respect requests for numerical data only. Keep digitized polygons separate from official numerical tables. Use [scripts/digitize_bands.py](scripts/digitize_bands.py) with Python, PyMuPDF, NumPy, SciPy and PyYAML in an isolated environment. Supply the absolute card, local paper PDF and a new destination JSON path in that order. The helper checks the median checksum, aligns the expected line with HEPData and extracts the colored vector polygon. It supports the known paper panels using drawing indices. For a new panel or changed PDF, inspect the drawing indices, coordinate scales and clipping first. If no compatible figure exists, leave the band unset and report the gap.

Check the calibration residual, axis direction, any log splitting transform and visual overlay against the source. Record the PDF hash, page, axis mapping and digitization accuracy. Write the verified path and SHA256 under the expected reference as band_file and band_sha256. Never label an approximation as an official numerical uncertainty. Use validation_limits/validate.py with --check-inputs --agent-help from validation_limits and inspect the status. If a completed run exists, replot using bands.py with --card and verify the overlay without refitting.
