"""Shared sampling and validation signal model."""

import numpy as np


def build_signal_modifiers(bin_vals, sig_rel_unc):
    """Build the modifier list attached to an injected signal.

    Used by BOTH the scan and the lower-limit probe, so the two cannot drift
    apart: whatever uncertainty the scan evaluates the likelihood with, the
    probe has to respect when deciding how negative the signal may go.

    Args:
        bin_vals (numpy.ndarray): Signal yields for the channel's bins.
        sig_rel_unc (float): Relative uncertainty on the injected signal. When
            negligible, only the ``lumi`` and ``mu_SIG`` modifiers are used.

    Returns:
        list[dict]: Modifiers for ``WorkspaceInterpreter.inject_signal``.
    """
    base = [
        {"data": None, "name": "mu_SIG", "type": "normfactor"},
        {"data": None, "name": "lumi", "type": "lumi"},
    ]
    if abs(sig_rel_unc) <= 1e-17:
        return base
    return base + [
        {
            "name": "signalUncertainty",
            "type": "histosys",
            "data": {
                "hi_data": [float(bval * (1.0 + sig_rel_unc)) for bval in bin_vals],
                "lo_data": [
                    float(np.max([0.0, bval * (1.0 - sig_rel_unc)]))
                    for bval in bin_vals
                ],
            },
        },
    ]
