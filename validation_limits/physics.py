"""Bounded profile likelihoods and asymptotic CLs (Cowan et al., 1007.1727)."""

import os
import sys

os.environ["SPEY_CHECKUPDATE"] = "OFF"
from pathlib import Path

import numpy as np
import pyhf
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr
from spey_pyhf.helper_functions import WorkspaceInterpreter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampling"))
from signal_modifiers import build_signal_modifiers


def cls(q: float, qa: float) -> float:
    """Ratio of Gaussian tails for q-tilde, including the deficit branch."""
    a = np.sqrt(qa)
    if not a:
        return 1.0
    z = np.sqrt(q) if q <= qa else (q + qa) / (2 * a)
    return float(np.exp(log_ndtr(-z) - log_ndtr(a - z)))


def summarize(profiles: dict) -> dict:
    q = {k: v["q"] for k, v in profiles.items()}
    return dict(
        profiles=profiles,
        observed=cls(q["obs"], q["A_obs"]),
        prior=cls(q["exp"], q["A_exp"]),
        posterior=cls(q["A_obs"], q["A_obs"]),
    )


def matched(background: dict, signal: dict, config: dict) -> dict:
    """Use the sampling interpreter with one shared luminosity and signal nuisance."""
    w = WorkspaceInterpreter(background)
    for name, bins in signal.items():
        w.inject_signal(
            name,
            np.asarray(bins),
            modifiers=build_signal_modifiers(bins, config["sig_rel_unc"] or 0.0),
        )
    for name in config["remove_channels"]:
        w.remove_channel(name)
    import jsonpatch

    return jsonpatch.apply_patch(w.background_only_model, w.make_patch())


def direct(spec: dict, native: bool = False) -> dict:
    """Profile observed, nominal and conditional background datasets independently."""
    w = pyhf.Workspace(spec, validate=False)
    model = w.model(validate=False)
    i = model.config.poi_index
    init = model.config.suggested_init()
    init[i] = 0.0
    obs = w.data(model)
    nominal = model.expected_data(init)
    fit = pyhf.infer.mle
    opts = dict(return_fitted_val=True, tolerance=1e-7)
    p0, n0 = fit.fixed_poi_fit(0.0, obs, model, **opts)
    post = model.expected_data(p0)
    bounds = model.config.suggested_bounds()
    bounds[i] = (0.0, 1.0)

    def profile(data, start, zero, asimov=False):
        # A generating point maximizes its own Asimov likelihood.
        if asimov:
            best, low = start, zero
        else:
            best, low = fit.fit(data, model, par_bounds=bounds, **opts)
            # HistFactory may have distinct local minima after removing CRs.
            alternate, alt = fit.fit(
                data, model, init_pars=list(start), par_bounds=bounds, **opts
            )
            if alt < low:
                best, low = alternate, alt
            if zero < low:
                best, low = start, zero

        def at(mu):
            _, value = fit.fixed_poi_fit(mu, data, model, init_pars=list(best), **opts)
            if not asimov and model.config.nmaindata <= 2:
                _, other = fit.fixed_poi_fit(mu, data, model, **opts)
                value = min(value, other)
            return value

        one = at(1.0)
        if one < low:
            best = list(best)
            best[i] = 1.0
            low = one
        scan = []
        if native:
            scan = [float(zero - low)]
            for mu in (0.25, 0.5, 0.75):
                n = at(mu)
                scan.append(float(n - low))
            scan.append(float(one - low))
        return dict(
            scan=scan,
            mu=float(best[i]),
            q=max(0.0, float(one - low)),
            zero=float(zero - low),
            one=float(one - low),
            boundary=bool(min(best[i], 1 - best[i]) < 1e-5),
            nonphysical=bool(min(one, zero) < low - 1e-5),
            converged=True,
        )

    prior = profile(nominal, init, -2 * model.logpdf(init, nominal)[0], True)
    result = summarize(
        dict(
            obs=profile(obs, p0, n0),
            exp=prior,
            A_exp=prior,
            A_obs=profile(post, p0, -2 * model.logpdf(p0, post)[0], True),
        )
    )
    if native:
        o, e = pyhf.infer.hypotest(1.0, obs, model, return_expected=True)
        result["native"] = dict(
            observed=float(o),
            posterior=float(e),
            prior=float(pyhf.infer.hypotest(1.0, nominal, model)),
        )
    return result


def neural(adapter, centers: list, slopes: list, config: dict) -> dict:
    """Scan for local minima, refine brackets, and include both physical endpoints."""
    from functools import cache

    @cache
    def evaluate(mu):
        x = np.array(centers) + mu * np.array(slopes)
        return adapter.predict(x.tolist(), yields_are_signal_yields=False)

    grid = np.linspace(0, 1, 21)
    profiles = {}
    for key in ["exp", "obs", "A_exp", "A_obs"]:
        prefix = "nll" + ("" if key.startswith("A") else "_") + key

        def value(mu):
            out = evaluate(mu)
            return 2 * (out[prefix + "_1"] - out[prefix + "_0"])

        values = list(map(value, grid))
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite neural profile")
        candidates = list(zip(values, grid))
        for i in range(len(grid)):
            if values[i] == min(values[max(i - 1, 0) : i + 2]):
                fit = minimize_scalar(
                    value,
                    bounds=(grid[max(0, i - 1)], grid[min(i + 1, len(grid) - 1)]),
                    method="bounded",
                )
                if not fit.success:
                    raise RuntimeError(fit.message)
                candidates.append((fit.fun, fit.x))
        low, mu = min(candidates)
        profiles[key] = dict(
            mu=float(mu),
            q=values[-1] - low,
            zero=values[0] - low,
            one=values[-1] - low,
            boundary=bool(mu == 0 or mu == 1),
            offset=values[0],
            nonphysical=bool(key != "obs" and values[0] - low > 0.01),
            converged=True,
            scan=values,
        )
    result = summarize(profiles)
    end = np.add(centers, slopes)
    result["outside"] = np.flatnonzero(
        (np.minimum(centers, end) < config["x_min"])
        | (np.maximum(centers, end) > config["x_max"])
    ).tolist()
    return result
