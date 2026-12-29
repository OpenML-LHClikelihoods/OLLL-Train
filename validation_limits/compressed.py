"""Contour compressed spectra in the coordinates of the experimental plot."""

import contourpy
import matplotlib.tri as tri
import numpy as np


def uses_splitting(config):
    """Keep the compressed grids in log splitting even without ATLAS tables."""
    return (
        config["masses"] == ["mN2", "mN1"]
        or (config["analysis"] == "1911.12606" and config["masses"] == ["mL", "mN1"])
        or any(ref.get("delta_mass") for ref in config.get("official", []))
    )


def splitting_labels(config):
    if config["masses"][0] == "mL":
        return (
            r"$m_{\tilde{\ell}}$ [GeV]",
            r"$m_{\tilde{\ell}}-m_{\tilde{\chi}^0_1}$ [GeV]",
        )
    if config["select"].get("kind", "").startswith("WinoBino"):
        return (
            r"$m(\tilde{\chi}^{\pm}_1)=m(\tilde{\chi}^0_2)$ [GeV]",
            r"$m(\tilde{\chi}^0_2)-m(\tilde{\chi}^0_1)$ [GeV]",
        )
    return config["masses"][0] + " [GeV]", "Mass splitting [GeV]"


def splitting_ticks(ax, *, logged=False):
    ticks = np.array([0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10, 15, 25, 40, 60])
    positions = np.log(ticks) if logged else ticks
    bottom, top = ax.get_ylim()
    keep = (positions >= bottom) & (positions <= top)
    ax.set_yticks(positions[keep], labels=[f"{v:g}" for v in ticks[keep]])


class SplittingMesh:
    """One normalized Delaunay mesh for all models and test statistics."""

    def __init__(self, x: np.ndarray, y: np.ndarray, resolution: int = 601):
        self.indices = np.flatnonzero((x > y) & (y >= 0))
        x, y = x[self.indices], y[self.indices]
        log_gap = np.log(x - y)
        self.mesh = tri.Triangulation(x / np.ptp(x), log_gap / np.ptp(log_gap))
        # The low-mass column stops at 5 GeV. Its hull edge to 60 GeV
        # spans many missing rows and otherwise creates a false vertical branch.
        steps = [np.diff(np.sort(log_gap[x == mass])) for mass in np.unique(x)]
        largest_step = max((s.max() for s in steps if s.size), default=np.inf)
        self.unsupported = (
            np.ptp(log_gap[self.mesh.triangles], axis=1) > largest_step + 1e-12
        )

        # Keep every measured coordinate in the evaluation grid.
        def axis(values):
            return np.unique(
                np.r_[values, np.linspace(values.min(), values.max(), resolution)]
            )

        self.mass, self.log_gap = np.meshgrid(axis(x), axis(log_gap))
        self.u = self.mass / np.ptp(x)
        self.v = self.log_gap / np.ptp(log_gap)

    def paths(self, cls: np.ndarray, alpha: float) -> list[np.ndarray]:
        """Trace supported crossings and convert back to parent/daughter GeV."""
        values = cls[self.indices]
        invalid = ~np.isfinite(values)
        mask = self.unsupported | invalid[self.mesh.triangles].any(axis=1)
        if mask.all():
            return []
        self.mesh.set_mask(mask)
        field = tri.LinearTriInterpolator(self.mesh, values)(self.u, self.v)
        contours = contourpy.contour_generator(
            x=self.mass, y=self.log_gap, z=field, corner_mask=False
        )
        return [
            np.column_stack((u, u - np.exp(gap)))
            for u, gap in (line.T for line in contours.lines(alpha))
            if len(u) > 1
        ]
