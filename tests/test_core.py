"""Core unit and regression tests for orbit propagation and Models A, B, and C."""

from __future__ import annotations

import math
import numpy as np
import pytest

from src.models import (
    P_RAD_1AU,
    bh_fdr,
    model_a_bayesian_srp_vs_outgas,
    model_b_population_regression,
    model_c_physical_bounds,
    photometric_radius_m,
)
from src.orbit import (
    AU_PER_DAY2_TO_M_PER_S2,
    K_GAUSS,
    MARSDEN_H2O_DEFAULTS,
    date_str_to_jd,
    effective_a1_r2,
    extract_jpl_law_params,
    heliocentric_distance_au,
    is_pure_r_minus_2,
    marsden_g,
    profile_collinearity,
    radial_law_preset,
)


def test_universal_kepler_elliptic_parabolic_hyperbolic():
    """Verify exact conic solutions and smoothness across e = 1.0."""
    q = 0.8
    # At perihelion dt=0, r == q for all eccentricities
    for e in [0.0, 0.5, 0.9999, 1.0, 1.0001, 1.2, 3.36]:
        assert math.isclose(heliocentric_distance_au(0.0, q, e), q, rel_tol=1e-12)

    # Exact parabolic check: Barker's equation for nu = 90 deg (tan(nu/2) = 1)
    # r = 2*q, sqrt(mu)*dt = sqrt(2)*q^(3/2)*(1 + 1/3) = (4/3)*sqrt(2)*q^(3/2)
    dt_parab = ((4.0 / 3.0) * math.sqrt(2.0) * (q ** 1.5)) / K_GAUSS
    r_parab = heliocentric_distance_au(dt_parab, q, 1.0)
    assert math.isclose(r_parab, 2.0 * q, rel_tol=1e-9)

    # Smoothness across e = 1.0 (no singularity at 1 - e == 0)
    r_lo = heliocentric_distance_au(50.0, q, 0.99999)
    r_mid = heliocentric_distance_au(50.0, q, 1.0)
    r_hi = heliocentric_distance_au(50.0, q, 1.00001)
    assert abs(r_mid - r_lo) < 1e-4
    assert abs(r_hi - r_mid) < 1e-4
    assert r_lo < r_mid < r_hi

    # Exact hyperbolic check: e = 1.2, H = 1.0 => r = a_abs*(e*cosh(1) - 1)
    e_hyp = 1.2
    a_abs = q / (e_hyp - 1.0)
    H = 1.0
    dt_hyp = (a_abs ** 1.5) * (e_hyp * math.sinh(H) - H) / K_GAUSS
    r_hyp_expected = a_abs * (e_hyp * math.cosh(H) - 1.0)
    r_hyp = heliocentric_distance_au(dt_hyp, q, e_hyp)
    assert math.isclose(r_hyp, r_hyp_expected, rel_tol=1e-9)


def test_marsden_g_and_effective_a1():
    """Verify g(1 au) == 1 for all presets and A1_eff == A1 for pure r^-2."""
    for name in ["SRP", "H2O", "CO2", "CO"]:
        assert math.isclose(float(radial_law_preset(name, 1.0)), 1.0, rel_tol=1e-5)

    srp_pars = extract_jpl_law_params(
        [
            {"name": "ALN", "value": "1."},
            {"name": "NK", "value": "0."},
            {"name": "NM", "value": "2."},
            {"name": "R0", "value": "1."},
        ]
    )
    assert is_pure_r_minus_2(srp_pars)
    assert math.isclose(effective_a1_r2(2.5e-7, 1.75, srp_pars), 2.5e-7, rel_tol=1e-12)

    h2o_pars = extract_jpl_law_params([])
    assert not is_pure_r_minus_2(h2o_pars)
    assert math.isclose(effective_a1_r2(1.0e-8, 1.0, h2o_pars), 1.0e-8, rel_tol=1e-5)
    # At r = 4 au (beyond H2O snowline 2.808 au), H2O drops much faster than r^-2
    assert effective_a1_r2(1.0e-8, 4.0, h2o_pars) < 0.05 * 1.0e-8


def test_profile_collinearity_short_vs_long_arc():
    """H2O vs r^-2 is highly collinear inside 1.5 au, distinguishable across 1-4 au."""
    r_short = np.linspace(1.1, 1.6, 40)
    c_short = profile_collinearity(r_short, "H2O", "SRP")
    assert c_short["r2"] > 0.995

    r_long = np.linspace(0.8, 4.5, 80)
    c_long = profile_collinearity(r_long, "H2O", "SRP")
    assert c_long["r2"] < 0.995


def test_model_a_pure_srp_vs_outgassing_and_1d_edge_case():
    """Model A favors pure radial SRP when A2=A3=0 at high SNR, and outgassing when A2!=0."""
    # Pure radial SRP at SNR = 50
    a_srp = np.array([2.0e-7, 0.0, 0.0])
    cov = np.diag([4.0e-9, 4.0e-9, 4.0e-9]) ** 2
    res_srp = model_a_bayesian_srp_vs_outgas(a_srp, cov)
    assert res_srp["log10_bf_rad_vs_out"] > 1.5
    assert res_srp["p_rad"] > 0.99

    # Strong transverse outgassing (A2 = 0.4 * A1 at SNR = 50)
    a_out = np.array([2.0e-7, 8.0e-8, -4.0e-8])
    res_out = model_a_bayesian_srp_vs_outgas(a_out, cov)
    assert res_out["log10_bf_rad_vs_out"] < -10.0
    assert res_out["p_rad"] < 1e-10

    # 1D edge case (only A1 estimated)
    res_1d = model_a_bayesian_srp_vs_outgas([1.0e-7], np.array([[1.0e-16]]), labels=("A1",))
    assert not res_1d["has_transverse"]
    assert res_1d["k_params"] == 1
    assert np.isfinite(res_1d["log10_bf_rad_vs_out"])


def test_model_b_planted_outlier_detection():
    """Model B flags a planted +4 dex outlier cleanly in LOO z-score and Mahalanobis."""
    rng = np.random.default_rng(42)
    recs = []
    for i in range(40):
        q = 10.0 ** rng.uniform(-0.3, 0.3)
        mag = float(rng.normal(12.0, 2.0))
        a1 = 10.0 ** (-8.5 - 0.3 * math.log10(q) + rng.normal(0.0, 0.3))
        recs.append(
            {
                "id": f"c_{i}",
                "a1_eff": a1,
                "sigma_a1_eff": 0.1 * a1,
                "q": q,
                "r_med": q * 1.4,
                "data_arc": 150.0,
                "mag": mag,
                "is_active": True,
                "trans_ratio": float(abs(rng.normal(0.25, 0.08))),
            }
        )
    # Plant extreme radial outlier
    recs.append(
        {
            "id": "PLANTED_OUTLIER",
            "a1_eff": 1.0e-5,
            "sigma_a1_eff": 1.0e-7,
            "q": 1.0,
            "r_med": 1.4,
            "data_arc": 150.0,
            "mag": 22.0,
            "is_active": False,
            "trans_ratio": 0.0,
        }
    )
    res = model_b_population_regression(recs, mode="B2")
    out_row = [r for r in res["rows"] if r["id"] == "PLANTED_OUTLIER"][0]
    assert out_row["z_loo"] > 5.0
    assert out_row["pct_abs_z"] == 100.0
    assert out_row["q_fdr_loo"] < 1e-4


def test_model_c_exact_am_inversion_and_units():
    """Verify exact (A/m) inversion from A1_eff and photometric radius relation."""
    # Exact A/m = 1.0 m^2/kg at (1+eta) = 1.1
    a1_au_d2 = (1.0 * P_RAD_1AU * 1.1) / AU_PER_DAY2_TO_M_PER_S2
    res = model_c_physical_bounds(a1_eff=a1_au_d2, sigma_a1_eff=0.05 * a1_au_d2, h_nuc=22.4, eta_nominal=0.10)
    assert math.isclose(res["am_srp_nominal_m2_kg"], 1.0, rel_tol=1e-9)
    assert math.isclose(res["h_eff_porous_mm"], 2.0, rel_tol=1e-9)  # 1 / (500 * 1.0) = 2 mm
    assert res["is_thin_sail_5mm"] is True
    # H = 22.4, p_V = 0.04 => D = 1329/0.2 * 10^-4.48 = 220.2 m => R = 110.1 m
    r_expected = photometric_radius_m(22.4, 0.04)
    assert math.isclose(res["radius_nom_m"], r_expected, rel_tol=1e-9)
    assert "H2O" in res["volatiles"] and "CO" in res["volatiles"] and "H2" in res["volatiles"]


def test_date_str_to_jd_and_bh_fdr():
    """Check JD conversion on J2000 and BH-FDR monotonicity."""
    assert math.isclose(date_str_to_jd("2000-01-01"), 2451544.5, abs_tol=1e-9)
    q = bh_fdr(np.array([0.001, 0.02, 0.5, 0.9]))
    assert q[0] <= q[1] <= q[2] <= q[3]
    assert math.isclose(q[0], 0.004, rel_tol=1e-9)


def test_regression_model_b_handles_none_sigma_a1():
    """Regression test: JPL objects with fixed A1 and A1_sigma=None must not crash Model B."""
    rng = np.random.default_rng(7)
    recs = []
    for i in range(12):
        q = 10.0 ** rng.uniform(-0.2, 0.2)
        a1 = 10.0 ** (-8.0 + rng.normal(0.0, 0.2))
        recs.append(
            {
                "id": f"r_{i}",
                "a1_eff": a1,
                "sigma_a1_eff": None if i == 0 else 0.1 * a1,
                "q": q,
                "r_med": q * 1.2,
                "data_arc": 100.0,
                "mag": 12.0,
                "is_active": True,
                "trans_ratio": 0.1,
            }
        )
    res = model_b_population_regression(recs, mode="B1")
    assert res["n_valid"] == 12
    assert all(np.isfinite(r["z_loo"]) for r in res["rows"])


def test_regression_model_b1_singleton_inactive_no_leverage_blowup():
    """Regression test: a single inactive object in an all-active B1 sample must not suffer 1e10 leverage blowup."""
    rng = np.random.default_rng(99)
    recs = []
    for i in range(25):
        q = 10.0 ** rng.uniform(-0.3, 0.3)
        a1 = 10.0 ** (-8.0 + rng.normal(0.0, 0.25))
        recs.append(
            {
                "id": f"act_{i}",
                "a1_eff": a1,
                "sigma_a1_eff": 0.1 * a1,
                "q": q,
                "r_med": q * 1.2,
                "data_arc": 120.0,
                "mag": 12.0 + float(rng.normal(0.0, 1.5)),
                "is_active": True,
                "trans_ratio": 0.2,
            }
        )
    # Single inactive outlier
    recs.append(
        {
            "id": "SINGLETON_INACTIVE",
            "a1_eff": 1.0e-5,
            "sigma_a1_eff": 1.0e-7,
            "q": 0.5,
            "r_med": 1.0,
            "data_arc": 80.0,
            "mag": 22.0,
            "is_active": False,
            "trans_ratio": 0.05,
        }
    )
    res = model_b_population_regression(recs, mode="B1")
    row = [r for r in res["rows"] if r["id"] == "SINGLETON_INACTIVE"][0]
    assert abs(row["z_loo"]) > 2.0  # Previously collapsed to ~1e-4 due to singular is_active column
    assert abs(row["y_pred_loo"]) < 20.0


def test_regression_model_a_quadrature_matches_scipy_quad():
    """Regression test (MINOR-1): Model A quadrature matches scipy.integrate.quad to < 1e-4 dex
    both when SNR < 8 (previously clamped lo_loc to a1_min) and under strong off-diagonal covariance."""
    from scipy import integrate, stats

    def _quad_ref(a_hat: np.ndarray, cov: np.ndarray) -> float:
        k = len(a_hat)
        e1 = np.zeros(k)
        e1[0] = 1.0
        tmask = np.diag([0.0] + [1.0] * (k - 1))
        a_min, a_max = 1e-13, 1e-5
        span = math.log(a_max) - math.log(a_min)

        inv_cov = np.linalg.inv(cov)
        a1_gls = max(a_min, min(a_max, float((e1 @ inv_cov @ a_hat) / (e1 @ inv_cov @ e1))))
        a1_c = max(a_min, min(a_max, abs(float(a_hat[0]))))
        pts = sorted({math.log(a1_gls), math.log(a1_c)})

        c_rad = float(stats.multivariate_normal.logpdf(a_hat, mean=a1_gls * e1, cov=cov))
        val_rad, _ = integrate.quad(
            lambda la: math.exp(
                float(stats.multivariate_normal.logpdf(a_hat, mean=math.exp(la) * e1, cov=cov)) - c_rad
            ),
            math.log(a_min),
            math.log(a_max),
            points=pts,
            limit=200,
        )
        log_ev_rad = math.log(val_rad) + c_rad - math.log(span)

        c_out = max(
            float(stats.multivariate_normal.logpdf(a_hat, mean=a1_c * e1, cov=cov + (0.30 * a1_c) ** 2 * tmask)),
            float(stats.multivariate_normal.logpdf(a_hat, mean=-a1_c * e1, cov=cov + (0.30 * a1_c) ** 2 * tmask)),
        )

        def _f_out(la: float) -> float:
            a1 = math.exp(la)
            co = cov + (0.30 * a1) ** 2 * tmask
            lp = float(stats.multivariate_normal.logpdf(a_hat, mean=a1 * e1, cov=co))
            ln = float(stats.multivariate_normal.logpdf(a_hat, mean=-a1 * e1, cov=co))
            return 0.85 * math.exp(lp - c_out) + 0.15 * math.exp(ln - c_out)

        val_out, _ = integrate.quad(_f_out, math.log(a_min), math.log(a_max), points=pts, limit=200)
        log_ev_out = math.log(val_out) + c_out - math.log(span)
        return (log_ev_rad - log_ev_out) / math.log(10.0)

    # Case 1: SNR = 7.8 < 8 (previously triggered lo_loc clamp to log(1e-13))
    a1_case1 = np.array([2.79e-7, 1.441e-8, 1.574e-8])
    cov_case1 = np.array(
        [
            [1.28e-15, 2.0e-16, 1.5e-16],
            [2.0e-16, 1.0e-16, 2.0e-17],
            [1.5e-16, 2.0e-17, 1.2e-16],
        ]
    )
    res1 = model_a_bayesian_srp_vs_outgas(a1_case1, cov_case1)
    assert abs(res1["log10_bf_rad_vs_out"] - _quad_ref(a1_case1, cov_case1)) < 1e-4

    # Case 2: High-SNR strongly correlated covariance where a1_gls shifts far from a1_hat
    a1_case2 = np.array([5.0e-8, 2.5e-8, -1.0e-8])
    s = np.array([1.0e-9, 1.0e-9, 1.0e-9])
    corr = np.array([[1.0, 0.85, -0.4], [0.85, 1.0, -0.3], [-0.4, -0.3, 1.0]])
    cov_case2 = corr * np.outer(s, s)
    res2 = model_a_bayesian_srp_vs_outgas(a1_case2, cov_case2)
    assert abs(res2["log10_bf_rad_vs_out"] - _quad_ref(a1_case2, cov_case2)) < 1e-4
