"""Orbital mechanics (universal-variable conic propagation) and Marsden g(r) radial laws."""

from __future__ import annotations

import datetime as dt
import math
from typing import Dict, Optional, Tuple

import numpy as np

# Gaussian gravitational constant (au^(3/2) / day)
K_GAUSS = 0.01720209895
MU_SUN_AU_DAY = K_GAUSS ** 2  # au^3 / day^2

# Unit conversions
AU_METERS = 1.495978707e11
DAY_SECONDS = 86400.0
AU_PER_DAY2_TO_M_PER_S2 = AU_METERS / (DAY_SECONDS ** 2)  # 20.0400096...

# Standard Marsden et al. (1973) H2O sublimation law defaults
MARSDEN_H2O_DEFAULTS: Dict[str, float] = {
    "ALN": 0.1112620426,
    "R0": 2.808,
    "NM": 2.15,
    "NN": 5.093,
    "NK": 4.6142,
}


def stumpff_c_s(z: float) -> Tuple[float, float]:
    """Compute Stumpff functions C(z) and S(z) stably across elliptic, parabolic, and hyperbolic z."""
    if abs(z) < 1e-4:
        c = 0.5 - z / 24.0 + (z * z) / 720.0 - (z * z * z) / 40320.0
        s = (1.0 / 6.0) - z / 120.0 + (z * z) / 5040.0 - (z * z * z) / 362880.0
        return c, s
    if z > 0.0:
        sz = math.sqrt(z)
        c = (1.0 - math.cos(sz)) / z
        s = (sz - math.sin(sz)) / (sz * z)
        return c, s
    # z < 0 (hyperbolic)
    sz = math.sqrt(-z)
    # Clamp sz to avoid overflow in cosh/sinh during extreme Newton steps
    if sz > 50.0:
        # Asymptotic fallback for huge hyperbolic anomaly during bracket search
        log_half = sz - math.log(2.0)
        val = math.exp(min(log_half, 500.0))
        c = (val - 1.0) / (-z)
        s = (val - sz) / (sz * (-z))
        return c, s
    c = (math.cosh(sz) - 1.0) / (-z)
    s = (math.sinh(sz) - sz) / (sz * (-z))
    return c, s


def heliocentric_distance_au(dt_days: float, q_au: float, e: float, tol: float = 1e-11) -> float:
    """Compute heliocentric distance r(t) [au] at time offset dt_days from perihelion (tp).

    Uses the universal-variable Kepler equation from perihelion:
        sqrt(mu) * dt = q * chi + e * chi^3 * S(alpha * chi^2)
        r(chi) = q + e * chi^2 * C(alpha * chi^2)
    where alpha = (1 - e) / q. Smooth and exact for all e >= 0 (elliptic, parabolic, hyperbolic).
    """
    if q_au <= 0.0:
        raise ValueError(f"Perihelion q_au must be positive, got {q_au}")
    if e < 0.0:
        raise ValueError(f"Eccentricity e must be non-negative, got {e}")

    target = K_GAUSS * abs(dt_days)
    if target == 0.0:
        return float(q_au)

    alpha = (1.0 - e) / q_au

    # Initial bracket [lo, hi] since f(chi) is strictly monotonically increasing for chi >= 0
    lo = 0.0
    # Reasonable initial guess
    if e > 1.05:
        a_abs = q_au / (e - 1.0)
        mh = target / (a_abs ** 1.5)
        h_est = math.asinh(mh / e) if mh < 1e6 else math.log(2.0 * mh / e)
        chi = math.sqrt(a_abs) * h_est
    elif e < 0.95:
        a = q_au / (1.0 - e)
        chi = min(target / q_au, math.sqrt(a) * math.pi)
    else:
        # Parabolic cubic approximation: (1/6)*chi^3 + q*chi = target
        chi = (6.0 * target) ** (1.0 / 3.0)

    def f_and_df(x: float) -> Tuple[float, float]:
        z = alpha * x * x
        c, s = stumpff_c_s(z)
        fval = q_au * x + e * (x ** 3) * s - target
        dfval = q_au + e * (x * x) * c
        return fval, dfval

    # Ensure valid upper bracket
    hi = max(chi * 1.5, 1.0)
    for _ in range(100):
        f_hi, _ = f_and_df(hi)
        if f_hi >= 0.0:
            break
        hi *= 2.0

    # Safeguarded Newton-Raphson (Newton + bisection fallback)
    if not (lo <= chi <= hi):
        chi = 0.5 * (lo + hi)

    for _ in range(80):
        fval, dfval = f_and_df(chi)
        if abs(fval) <= tol * max(1.0, target):
            break
        if fval < 0.0:
            lo = chi
        else:
            hi = chi
        if dfval > 0.0:
            chi_new = chi - fval / dfval
        else:
            chi_new = 0.5 * (lo + hi)
        if not (lo < chi_new < hi):
            chi_new = 0.5 * (lo + hi)
        if abs(chi_new - chi) <= tol * max(1.0, abs(chi)):
            chi = chi_new
            break
        chi = chi_new

    z = alpha * chi * chi
    c, _ = stumpff_c_s(z)
    return float(q_au + e * chi * chi * c)


def date_str_to_jd(date_str: str) -> float:
    """Convert YYYY-MM-DD (or ISO timestamp) to Julian Date (UTC noon = .0, midnight = .5)."""
    s = date_str.strip().split("T")[0].split(" ")[0]
    y, m, d = (int(p) for p in s.split("-"))
    d_obj = dt.date(y, m, d)
    # 2000-01-01 00:00 UTC is JD 2451544.5
    delta = (d_obj - dt.date(2000, 1, 1)).days
    return 2451544.5 + float(delta)


def sample_arc_distances(
    q_au: float,
    e: float,
    tp_jd: float,
    t_first_jd: float,
    t_last_jd: float,
    n_points: int = 51,
) -> np.ndarray:
    """Sample heliocentric distances r(t) [au] uniformly in time across [t_first_jd, t_last_jd]."""
    if t_last_jd <= t_first_jd:
        return np.array([heliocentric_distance_au(t_first_jd - tp_jd, q_au, e)], dtype=float)
    times = np.linspace(t_first_jd, t_last_jd, n_points)
    return np.array([heliocentric_distance_au(float(t - tp_jd), q_au, e) for t in times], dtype=float)


def marsden_g(
    r_au: np.ndarray | float,
    aln: float = MARSDEN_H2O_DEFAULTS["ALN"],
    r0: float = MARSDEN_H2O_DEFAULTS["R0"],
    nm: float = MARSDEN_H2O_DEFAULTS["NM"],
    nn: float = MARSDEN_H2O_DEFAULTS["NN"],
    nk: float = MARSDEN_H2O_DEFAULTS["NK"],
) -> np.ndarray:
    """Evaluate generalized Marsden g(r) radial non-gravitational scaling law."""
    r = np.asarray(r_au, dtype=float)
    ratio = r / float(r0)
    if nk == 0.0:
        return float(aln) * np.power(ratio, -float(nm))
    return float(aln) * np.power(ratio, -float(nm)) * np.power(1.0 + np.power(ratio, float(nn)), -float(nk))


def normalized_marsden_law(r_au: np.ndarray | float, r0: float, nm: float = 2.15, nn: float = 5.093, nk: float = 4.6142) -> np.ndarray:
    """Marsden g(r) normalized so that g(1 au) == 1.0."""
    raw_1au = float(marsden_g(1.0, aln=1.0, r0=r0, nm=nm, nn=nn, nk=nk))
    aln = 1.0 / raw_1au
    return marsden_g(r_au, aln=aln, r0=r0, nm=nm, nn=nn, nk=nk)


def radial_law_preset(name: str, r_au: np.ndarray | float) -> np.ndarray:
    """Evaluate preset radial acceleration law normalized to g(1 au) = 1."""
    if name == "SRP":
        return np.power(np.asarray(r_au, dtype=float), -2.0)
    if name == "H2O":
        return marsden_g(
            r_au,
            aln=MARSDEN_H2O_DEFAULTS["ALN"],
            r0=MARSDEN_H2O_DEFAULTS["R0"],
            nm=MARSDEN_H2O_DEFAULTS["NM"],
            nn=MARSDEN_H2O_DEFAULTS["NN"],
            nk=MARSDEN_H2O_DEFAULTS["NK"],
        )
    if name == "CO2":
        return normalized_marsden_law(r_au, r0=6.0)
    if name == "CO":
        return normalized_marsden_law(r_au, r0=15.0)
    raise ValueError(f"Unknown radial law preset: {name}")


def extract_jpl_law_params(model_pars: Optional[list]) -> Dict[str, float]:
    """Extract (ALN, R0, NM, NN, NK) from JPL sbdb.api orbit.model_pars, with Marsden H2O defaults."""
    params = dict(MARSDEN_H2O_DEFAULTS)
    if not model_pars:
        return params
    found_any_law_par = False
    for mp in model_pars:
        name = mp.get("name")
        val = mp.get("value")
        if name in params and val is not None:
            params[name] = float(val)
            found_any_law_par = True
    # Special check: if JPL sets NK=0, NM=2, R0=1, ALN=1, that is pure r^-2 (e.g. SRP)
    if found_any_law_par and params["NK"] == 0.0 and params["R0"] == 1.0 and params["ALN"] == 1.0:
        params["NN"] = 0.0
    return params


def is_pure_r_minus_2(law_params: Dict[str, float]) -> bool:
    """Return True if the JPL model parameters correspond to pure r^-2 scaling."""
    return (
        abs(law_params.get("NK", 4.6142)) < 1e-9
        and abs(law_params.get("NM", 2.15) - 2.0) < 1e-6
    )


def effective_a1_r2(a1: float, r_med_au: float, law_params: Dict[str, float]) -> float:
    """Convert JPL fitted A1 under g_JPL(r) to equivalent 1 au r^-2 acceleration A1_eff.

    Defined at the arc median heliocentric distance r_med_au so that:
        A1_eff * r_med^(-2) == A1 * g_JPL(r_med)
    When JPL used pure r^-2 (NK=0, NM=2, ALN=1, R0=1), A1_eff == A1 identically.
    """
    g_val = float(
        marsden_g(
            r_med_au,
            aln=law_params["ALN"],
            r0=law_params["R0"],
            nm=law_params["NM"],
            nn=law_params["NN"],
            nk=law_params["NK"],
        )
    )
    return float(a1 * g_val * (r_med_au ** 2))


def profile_collinearity(r_samples: np.ndarray, law_a: str, law_b: str) -> Dict[str, float]:
    """Compute uncentered cosine-similarity R^2 and best-fit amplitude ratio between two radial laws over an arc.

    If true acceleration is a_true * g_a(r) and we fit a_fit * g_b(r) by least squares over r_samples,
        a_fit / a_true = <g_a, g_b> / <g_b, g_b>
        R^2 = <g_a, g_b>^2 / (<g_a, g_a> <g_b, g_b>)
        frac_resid_rms = sqrt(1 - R^2)
    """
    ga = radial_law_preset(law_a, r_samples)
    gb = radial_law_preset(law_b, r_samples)
    aa = float(np.dot(ga, ga))
    bb = float(np.dot(gb, gb))
    ab = float(np.dot(ga, gb))
    if aa <= 0.0 or bb <= 0.0:
        return {"r2": 0.0, "amp_ratio": 0.0, "frac_resid_rms": 1.0}
    r2 = min(1.0, max(0.0, (ab * ab) / (aa * bb)))
    return {
        "r2": r2,
        "amp_ratio": ab / bb,
        "frac_resid_rms": math.sqrt(max(0.0, 1.0 - r2)),
    }
