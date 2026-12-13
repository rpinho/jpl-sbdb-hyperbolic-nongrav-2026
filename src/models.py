"""Three independent physical and statistical models for hyperbolic non-gravitational accelerations.

Model A: Bayesian model comparison (Pure radial SRP vs Tilted Sail vs Volatile Outgassing)
         using fitted (A1, A2, A3) and exact covariance matrix Sigma_A.
Model B: Population-level robust hierarchical regression (Huber-IRLS + REML intrinsic scatter)
         and leave-one-out Mahalanobis outlier ranking.
Model C: Physical area-to-mass (A/m) inversion, equivalent slab thickness, and volatile
         sublimation energy/mass-loss budget bounds (H2O, CO2, CO, N2, H2).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.special import logsumexp

from src.orbit import AU_PER_DAY2_TO_M_PER_S2, DAY_SECONDS, radial_law_preset

# Physical constants
S0_W_M2 = 1361.0
C_M_S = 2.99792458e8
P_RAD_1AU = S0_W_M2 / C_M_S  # 4.539807e-6 N/m^2
K_BOLTZMANN = 1.380649e-23
M_PROTON = 1.67262192369e-27

# Volatile sublimation properties: (molar_mass_amu, T_sub_K_at_1au, L_sub_J_per_kg)
VOLATILE_SPECIES: Dict[str, Tuple[float, float, float]] = {
    "H2O": (18.015, 195.0, 2.83e6),
    "CO2": (44.010, 85.0, 5.90e5),
    "CO": (28.010, 30.0, 2.80e5),
    "N2": (28.013, 25.0, 2.40e5),
    "H2": (2.016, 6.0, 4.50e5),
}


def _regularize_cov(cov: np.ndarray) -> np.ndarray:
    """Symmetrize covariance matrix and ensure strict positive-definiteness."""
    c = 0.5 * (np.asarray(cov, dtype=float) + np.asarray(cov, dtype=float).T)
    eigvals = np.linalg.eigvalsh(c)
    if np.all(eigvals > 0.0):
        return c
    diag_scale = float(np.max(np.abs(np.diag(c)))) if c.size else 1.0
    jitter = max(1e-30, 1e-12 * diag_scale)
    return c + jitter * np.eye(c.shape[0])


def _mvn_logpdf_batch(diffs: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """Vectorized multivariate normal log-PDF for batch diffs (M, k) and covs (M, k, k)."""
    k = diffs.shape[1]
    L = np.linalg.cholesky(covs)
    y = np.linalg.solve(L, diffs[:, :, None])[..., 0]
    log_det = 2.0 * np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), axis=1)
    quad = np.sum(y * y, axis=1)
    return -0.5 * (k * math.log(2.0 * math.pi) + log_det + quad)


def _mvn_logpdf_const_cov(diffs: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Vectorized multivariate normal log-PDF for batch diffs (M, k) and shared cov (k, k)."""
    k = diffs.shape[1]
    L = np.linalg.cholesky(cov)
    y = np.linalg.solve(L, diffs.T)
    log_det = 2.0 * float(np.sum(np.log(np.diag(L))))
    quad = np.sum(y * y, axis=0)
    return -0.5 * (k * math.log(2.0 * math.pi) + log_det + quad)


def model_a_bayesian_srp_vs_outgas(
    a_vec: Sequence[float],
    cov_mat: np.ndarray,
    labels: Sequence[str] = ("A1", "A2", "A3"),
    a1_min: float = 1e-13,
    a1_max: float = 1e-5,
    n_grid: int = 320,
    sigma_sail: float = 0.15,
    sigma_out: float = 0.30,
    p_pos_outgas: float = 0.85,
) -> Dict[str, Any]:
    """Model A: Exact quadrature Bayesian model comparison on fitted (A1, A2, A3) + covariance.

    Hypotheses:
      - M_SRP_rad:  A1 > 0 (log-uniform on [a1_min, a1_max]), A2 = A3 = 0.
      - M_SRP_sail: A1 > 0 (log-uniform), A2, A3 ~ N(0, (sigma_sail * A1)^2).
      - M_outgas:   A1 > 0 (wt p_pos_outgas) or A1 < 0 (wt 1 - p_pos_outgas),
                    A2, A3 ~ N(0, (sigma_out * |A1|)^2).

    Returns log10 Bayes factors, pure-radial chi2 & p-value, and transverse ratio diagnostics.
    """
    a_hat = np.asarray(a_vec, dtype=float)
    cov = _regularize_cov(cov_mat)
    k = len(a_hat)
    if cov.shape != (k, k):
        raise ValueError(f"Covariance shape {cov.shape} does not match a_vec length {k}")
    if "A1" not in labels:
        raise ValueError("Model A requires A1 to be present in labels")

    idx_a1 = list(labels).index("A1")
    trans_mask = np.ones(k, dtype=bool)
    trans_mask[idx_a1] = False
    e1 = np.zeros(k, dtype=float)
    e1[idx_a1] = 1.0

    # Pure-radial GLS fit (computed first so quadrature refines both marginal and conditional peaks)
    inv_cov = np.linalg.inv(cov)
    denom = float(e1 @ inv_cov @ e1)
    a1_gls = float((e1 @ inv_cov @ a_hat) / denom)
    a1_rad_pos = max(0.0, a1_gls)
    sig_cond = math.sqrt(1.0 / max(denom, 1e-36))

    # Log-uniform grid over A1 > 0 with local high-resolution refinement around BOTH
    # marginal |a1_hat| and conditional radial peak |a1_gls| (positive lower floor prevents
    # stretching when SNR < 8, ensuring < 1e-4 dex agreement with scipy.integrate.quad).
    log_a1_grid = np.linspace(math.log(a1_min), math.log(a1_max), n_grid)
    grids = [log_a1_grid]

    a1_est = abs(float(a_hat[idx_a1]))
    sig_a1 = math.sqrt(max(float(cov[idx_a1, idx_a1]), 1e-36))
    for center, sig_loc in ((a1_est, sig_a1), (abs(a1_gls), sig_cond)):
        if a1_min <= center <= a1_max:
            lo_val = max(a1_min, min(center * 0.5, max(center - 6.0 * sig_loc, 0.1 * center)))
            hi_val = min(a1_max, max(center * 1.5, min(center + 6.0 * sig_loc, 10.0 * center)))
            if hi_val > lo_val:
                grids.append(np.linspace(math.log(lo_val), math.log(hi_val), 160))
            # Tight inner core around center +/- 5*sig_loc for sharp high-SNR peaks
            if sig_loc > 0.0:
                lo_core = max(a1_min, center - 5.0 * sig_loc, 0.25 * center)
                hi_core = min(a1_max, center + 5.0 * sig_loc, 4.0 * center)
                if hi_core > lo_core:
                    grids.append(np.linspace(math.log(lo_core), math.log(hi_core), 160))

    log_a1_all = np.unique(np.concatenate(grids))

    # Trapezoidal quadrature weights in log(A1) normalized over [log(a1_min), log(a1_max)]
    span = math.log(a1_max) - math.log(a1_min)
    dlog = np.zeros_like(log_a1_all)
    dlog[0] = 0.5 * (log_a1_all[1] - log_a1_all[0])
    dlog[-1] = 0.5 * (log_a1_all[-1] - log_a1_all[-2])
    dlog[1:-1] = 0.5 * (log_a1_all[2:] - log_a1_all[:-2])
    log_weights = np.log(dlog / span)
    a1_vals = np.exp(log_a1_all)

    trans_diag = np.diag(trans_mask.astype(float))
    diffs_pos = a_hat[None, :] - a1_vals[:, None] * e1[None, :]
    diffs_neg = a_hat[None, :] + a1_vals[:, None] * e1[None, :]

    ll_rad = _mvn_logpdf_const_cov(diffs_pos, cov)
    if np.any(trans_mask):
        cov_sail_batch = cov[None, :, :] + ((sigma_sail * a1_vals)[:, None, None] ** 2) * trans_diag[None, :, :]
        cov_out_batch = cov[None, :, :] + ((sigma_out * a1_vals)[:, None, None] ** 2) * trans_diag[None, :, :]
        ll_sail = _mvn_logpdf_batch(diffs_pos, cov_sail_batch)
        ll_out_pos = _mvn_logpdf_batch(diffs_pos, cov_out_batch)
        ll_out_neg = _mvn_logpdf_batch(diffs_neg, cov_out_batch)
    else:
        ll_sail = ll_rad
        ll_out_pos = ll_rad
        ll_out_neg = _mvn_logpdf_const_cov(diffs_neg, cov)

    log_ev_rad = float(logsumexp(ll_rad + log_weights))
    log_ev_sail = float(logsumexp(ll_sail + log_weights))
    log_ev_out_pos = float(logsumexp(ll_out_pos + log_weights))
    log_ev_out_neg = float(logsumexp(ll_out_neg + log_weights))
    log_ev_out = float(
        logsumexp(
            [
                math.log(p_pos_outgas) + log_ev_out_pos,
                math.log(1.0 - p_pos_outgas) + log_ev_out_neg,
            ]
        )
    )

    ln10 = math.log(10.0)
    log10_bf_rad_vs_out = (log_ev_rad - log_ev_out) / ln10
    log10_bf_sail_vs_out = (log_ev_sail - log_ev_out) / ln10

    resid_rad = a_hat - a1_rad_pos * e1
    chi2_rad = float(resid_rad @ inv_cov @ resid_rad)
    dof = max(0, k - 1)
    if dof > 0:
        p_rad = float(stats.chi2.sf(chi2_rad, df=dof))
    else:
        p_rad = 1.0 if a1_gls >= 0.0 else float(stats.norm.sf(abs(a1_gls) / sig_a1))

    # Transverse fraction diagnostic
    trans_vals = a_hat[trans_mask]
    trans_norm = float(np.linalg.norm(trans_vals)) if trans_vals.size > 0 else 0.0
    trans_ratio = trans_norm / max(abs(float(a_hat[idx_a1])), 1e-30)

    return {
        "k_params": k,
        "has_transverse": bool(np.any(trans_mask)),
        "a1_hat": float(a_hat[idx_a1]),
        "a1_sigma": sig_a1,
        "a1_snr": float(a_hat[idx_a1] / sig_a1),
        "a1_rad_gls": a1_rad_pos,
        "chi2_rad": chi2_rad,
        "dof_rad": dof,
        "p_rad": p_rad,
        "trans_norm": trans_norm,
        "trans_ratio": trans_ratio,
        "log_ev_rad": log_ev_rad,
        "log_ev_sail": log_ev_sail,
        "log_ev_out": log_ev_out,
        "log10_bf_rad_vs_out": log10_bf_rad_vs_out,
        "log10_bf_sail_vs_out": log10_bf_sail_vs_out,
    }


def _huber_irls_reml(
    X: np.ndarray,
    y: np.ndarray,
    meas_var: np.ndarray,
    huber_c: float = 1.345,
    max_iter: int = 40,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Robust Huber-IRLS regression with REML-like intrinsic variance sigma_int^2 estimation."""
    n, p = X.shape
    if n <= p + 1:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        return beta, float(np.std(y - X @ beta)), np.ones(n)

    # Initialize with OLS
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    mad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
    sigma_int = max(mad, 0.05)

    weights = np.ones(n, dtype=float)
    for _ in range(max_iter):
        tot_var = sigma_int ** 2 + meas_var
        tot_sd = np.sqrt(tot_var)
        std_r = np.abs(resid) / tot_sd
        huber_w = np.where(std_r <= huber_c, 1.0, huber_c / np.maximum(std_r, 1e-12))
        weights = huber_w / tot_var

        Xw = X * weights[:, None]
        XtWX = X.T @ Xw + 1e-10 * np.eye(p)
        XtWy = X.T @ (weights * y)
        beta_new = np.linalg.solve(XtWX, XtWy)
        resid = y - X @ beta_new

        # Robust intrinsic variance update (excess variance over measurement variance)
        # Use weighted MAD of residuals standardized by sqrt(tot_var) or Huber-capped squared residuals
        capped_r2 = np.minimum(resid ** 2, (2.5 * tot_sd) ** 2)
        # Degrees-of-freedom adjusted variance estimate
        eff_n = max(float(np.sum(huber_w)) - p, 1.0)
        mean_r2 = float(np.sum(huber_w * capped_r2)) / eff_n
        mean_meas = float(np.sum(huber_w * meas_var)) / max(float(np.sum(huber_w)), 1.0)
        sigma_int_new = math.sqrt(max(mean_r2 - mean_meas, 1e-6))

        if np.max(np.abs(beta_new - beta)) < 1e-7 and abs(sigma_int_new - sigma_int) < 1e-6:
            beta = beta_new
            sigma_int = sigma_int_new
            break
        beta = beta_new
        sigma_int = sigma_int_new

    return beta, sigma_int, weights


def _fit_robust_location_cov(Zm: np.ndarray, trim_frac: float = 0.15, n_iter: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Fit robust location and scatter via iterative Huber/trimmed covariance."""
    mu = np.median(Zm, axis=0)
    mad = np.median(np.abs(Zm - mu), axis=0) * 1.4826
    mad = np.where(mad > 1e-8, mad, np.std(Zm, axis=0) + 1e-6)
    cov = np.diag(mad ** 2)

    for _ in range(n_iter):
        cov_reg = _regularize_cov(cov)
        inv_c = np.linalg.inv(cov_reg)
        diff = Zm - mu
        md2 = np.einsum("ij,jk,ik->i", diff, inv_c, diff)
        cutoff = float(np.quantile(md2, 1.0 - trim_frac))
        w = np.where(md2 <= max(cutoff, 1e-9), 1.0, max(cutoff, 1e-9) / np.maximum(md2, 1e-12))
        w = w / np.sum(w)
        mu = np.sum(Zm * w[:, None], axis=0)
        diff = Zm - mu
        cov = (diff * w[:, None]).T @ diff
        cov = cov / max(1.0 - 0.5 * trim_frac, 0.5)
    return mu, _regularize_cov(cov)


def _robust_mahalanobis_loo(Z: np.ndarray, trim_frac: float = 0.15, n_iter: int = 8) -> np.ndarray:
    """Compute leave-one-out robust Mahalanobis distance D_M using iteratively reweighted covariance."""
    n, d = Z.shape
    if n <= d + 2:
        return np.full(n, np.nan, dtype=float)

    d_loo = np.zeros(n, dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        mu, cov_reg = _fit_robust_location_cov(Z[mask], trim_frac=trim_frac, n_iter=n_iter)
        inv_c = np.linalg.inv(cov_reg)
        di = Z[i] - mu
        d_loo[i] = math.sqrt(max(0.0, float(di @ inv_c @ di)))

    return d_loo


def score_out_of_sample_model_b(
    bg_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    mode: str = "B2",
) -> List[Dict[str, float]]:
    """Score test_records out-of-sample against a Model B fit on bg_records (exact single-object LOO)."""
    res_bg = model_b_population_regression(bg_records, mode=mode)
    bg_z = np.array([abs(r["z_loo"]) for r in res_bg["rows"]], dtype=float)
    bg_maha = np.array([r["d_maha_loo"] for r in res_bg["rows"]], dtype=float)

    # Fit full background regression and robust covariance once
    def _build_xy(recs: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y = np.array([math.log10(abs(r["a1_eff"])) for r in recs], dtype=float)
        mv = np.array(
            [
                min(1.0, (float(r.get("sigma_a1_eff") or 0.0) / (abs(float(r["a1_eff"])) * math.log(10.0))) ** 2)
                for r in recs
            ],
            dtype=float,
        )
        if mode == "B1":
            X = np.column_stack(
                [
                    np.ones(len(recs)),
                    np.log10([float(r["q"]) for r in recs]),
                    np.array([float(r["mag"]) for r in recs], dtype=float),
                    np.array([1.0 if r.get("is_active") else 0.0 for r in recs], dtype=float),
                ]
            )
        else:
            X = np.column_stack(
                [
                    np.ones(len(recs)),
                    np.log10([float(r["q"]) for r in recs]),
                    np.log10([max(float(r["data_arc"]), 1.0) for r in recs]),
                    np.log10([float(r["r_med"]) for r in recs]),
                ]
            )
        trans_log = np.log10(np.array([float(r.get("trans_ratio", 0.0)) for r in recs], dtype=float) + 1e-3)
        Z = np.column_stack([y, np.log10([float(r["q"]) for r in recs]), trans_log])
        return X, y, mv, Z

    X_bg, y_bg, mv_bg, Z_bg = _build_xy(bg_records)
    beta_bg, sig_bg, w_bg = _huber_irls_reml(X_bg, y_bg, mv_bg)
    XtWX = X_bg.T @ (X_bg * w_bg[:, None]) + 1e-10 * np.eye(X_bg.shape[1])
    mu_z, cov_z = _fit_robust_location_cov(Z_bg)
    inv_cov_z = np.linalg.inv(cov_z)

    X_te, y_te, mv_te, Z_te = _build_xy(test_records)
    out = []
    for i in range(len(test_records)):
        pred = float(X_te[i] @ beta_bg)
        lev_var = float(X_te[i] @ np.linalg.solve(XtWX, X_te[i]))
        tot_sd = math.sqrt(max(sig_bg ** 2 + mv_te[i] + lev_var, 1e-8))
        z_val = (float(y_te[i]) - pred) / tot_sd
        dz = Z_te[i] - mu_z
        dm = math.sqrt(max(0.0, float(dz @ inv_cov_z @ dz)))
        pct_z = 100.0 * float(np.mean(np.append(bg_z, abs(z_val)) <= abs(z_val)))
        pct_m = 100.0 * float(np.mean(np.append(bg_maha, dm) <= dm))
        out.append({"z_loo": z_val, "d_maha_loo": dm, "pct_abs_z": pct_z, "pct_maha": pct_m})
    return out


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1, dtype=float)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return out


def model_b_population_regression(
    records: List[Dict[str, Any]],
    mode: str = "B1",
) -> Dict[str, Any]:
    """Model B: Population-level hierarchical regression & LOO Mahalanobis outlier ranking.

    Modes:
      - 'B1': log10|A1_eff| ~ 1 + log10(q) + M_mag + I_active
      - 'B2': log10|A1_eff| ~ 1 + log10(q) + log10(data_arc) + log10(r_med) (magnitude-free)

    Each record must contain: id, a1_eff, sigma_a1_eff, q, r_med, data_arc, trans_ratio,
    and (for B1) mag and is_active.
    """
    valid_idx = []
    for idx, rec in enumerate(records):
        a1 = rec.get("a1_eff")
        q = rec.get("q")
        if a1 is None or q is None or abs(a1) <= 0.0 or q <= 0.0:
            continue
        if mode == "B1" and rec.get("mag") is None:
            continue
        if mode == "B2" and (rec.get("data_arc") is None or rec.get("data_arc") <= 0 or rec.get("r_med") is None or rec.get("r_med") <= 0):
            continue
        valid_idx.append(idx)

    n = len(valid_idx)
    if n < 8:
        raise ValueError(f"Insufficient valid records ({n}) for Model B ({mode})")

    sub = [records[i] for i in valid_idx]
    y = np.array([math.log10(abs(r["a1_eff"])) for r in sub], dtype=float)
    # Propagated measurement variance in log10|A1_eff| (capped at 1.0 dex^2 for near-zero SNR)
    meas_var = np.array(
        [
            min(
                1.0,
                (float(r.get("sigma_a1_eff") or 0.0) / (abs(float(r["a1_eff"])) * math.log(10.0))) ** 2,
            )
            for r in sub
        ],
        dtype=float,
    )

    if mode == "B1":
        X = np.column_stack(
            [
                np.ones(n),
                np.log10([float(r["q"]) for r in sub]),
                np.array([float(r["mag"]) for r in sub], dtype=float),
                np.array([1.0 if r.get("is_active") else 0.0 for r in sub], dtype=float),
            ]
        )
        feat_names = ["intercept", "log10_q", "mag", "is_active"]
    elif mode == "B2":
        X = np.column_stack(
            [
                np.ones(n),
                np.log10([float(r["q"]) for r in sub]),
                np.log10([max(float(r["data_arc"]), 1.0) for r in sub]),
                np.log10([float(r["r_med"]) for r in sub]),
            ]
        )
        feat_names = ["intercept", "log10_q", "log10_arc", "log10_r_med"]
    else:
        raise ValueError(f"Unknown Model B mode: {mode}")

    # Full-sample robust fit
    beta_full, sigma_int_full, _ = _huber_irls_reml(X, y, meas_var)

    # Exact Leave-One-Out (LOO) refitting for every object
    z_loo = np.zeros(n, dtype=float)
    y_pred_loo = np.zeros(n, dtype=float)
    resid_loo = np.zeros(n, dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        Xm = X[mask]
        xi = X[i]
        # Drop any non-intercept column that becomes constant when object i is left out
        # (e.g., singleton inactive object in an otherwise all-active sample) to prevent 1e10 leverage blowup.
        keep_cols = [0] + [c for c in range(1, X.shape[1]) if float(np.std(Xm[:, c])) > 1e-12]
        Xm_use = Xm[:, keep_cols]
        xi_use = xi[keep_cols]

        b_i, s_i, w_i = _huber_irls_reml(Xm_use, y[mask], meas_var[mask])
        pred = float(xi_use @ b_i)
        # Predictive variance includes parameter leverage variance + intrinsic + measurement variance
        XtWX = Xm_use.T @ (Xm_use * w_i[:, None]) + 1e-10 * np.eye(Xm_use.shape[1])
        lev_var = float(xi_use @ np.linalg.solve(XtWX, xi_use))
        tot_sd = math.sqrt(max(s_i ** 2 + meas_var[i] + lev_var, 1e-8))
        y_pred_loo[i] = pred
        resid_loo[i] = float(y[i] - pred)
        z_loo[i] = resid_loo[i] / tot_sd

    # Two-sided Gaussian p-values and BH-FDR on LOO z-scores
    p_loo = 2.0 * stats.norm.sf(np.abs(z_loo))
    q_fdr = bh_fdr(p_loo)

    # Robust multivariate Mahalanobis distance in joint (log10|A1_eff|, log10 q, log10(trans_ratio + 1e-3))
    trans_log = np.log10(np.array([float(r.get("trans_ratio", 0.0)) for r in sub], dtype=float) + 1e-3)
    Z_maha = np.column_stack([y, np.log10([float(r["q"]) for r in sub]), trans_log])
    d_maha = _robust_mahalanobis_loo(Z_maha)
    p_maha = stats.chi2.sf(d_maha ** 2, df=Z_maha.shape[1])
    q_maha_fdr = bh_fdr(p_maha)

    # Empirical percentile ranks (100 = most extreme)
    pct_abs_z = np.array([100.0 * float(np.mean(np.abs(z_loo) <= abs(zv))) for zv in z_loo])
    pct_maha = np.array([100.0 * float(np.mean(d_maha <= dv)) for dv in d_maha])

    rows = []
    for k_i, r in enumerate(sub):
        rows.append(
            {
                "id": r["id"],
                "y_log10_a1_eff": float(y[k_i]),
                "y_pred_loo": float(y_pred_loo[k_i]),
                "resid_loo": float(resid_loo[k_i]),
                "z_loo": float(z_loo[k_i]),
                "p_loo": float(p_loo[k_i]),
                "q_fdr_loo": float(q_fdr[k_i]),
                "pct_abs_z": float(pct_abs_z[k_i]),
                "d_maha_loo": float(d_maha[k_i]),
                "p_maha_loo": float(p_maha[k_i]),
                "q_fdr_maha": float(q_maha_fdr[k_i]),
                "pct_maha": float(pct_maha[k_i]),
            }
        )

    return {
        "mode": mode,
        "n_valid": n,
        "feature_names": feat_names,
        "beta_full": {name: float(val) for name, val in zip(feat_names, beta_full)},
        "sigma_int_full": float(sigma_int_full),
        "rows": rows,
    }


def photometric_radius_m(h_mag: float, albedo_pv: float) -> float:
    """Convert absolute nuclear magnitude H (or M2) and geometric albedo p_V to radius [m].

    Standard Bowell/Pravec relation: D [km] = 1329 / sqrt(p_V) * 10^(-0.2 * H).
    """
    if albedo_pv <= 0.0:
        raise ValueError(f"albedo_pv must be positive, got {albedo_pv}")
    d_km = (1329.0 / math.sqrt(albedo_pv)) * (10.0 ** (-0.2 * h_mag))
    return 0.5 * d_km * 1000.0


def model_c_physical_bounds(
    a1_eff: float,
    sigma_a1_eff: float,
    h_nuc: Optional[float] = None,
    diameter_km: Optional[float] = None,
    r_samples_au: Optional[np.ndarray] = None,
    arc_days: float = 100.0,
    rho_nominal: float = 500.0,
    rho_rock: float = 2000.0,
    albedo_nominal: float = 0.04,
    eta_nominal: float = 0.10,
    eta_sail: float = 0.80,
    zeta_collimation: float = 0.50,
) -> Dict[str, Any]:
    """Model C: Physical SRP area-to-mass ratio, slab thickness, and volatile sublimation bounds."""
    a_m_s2 = abs(float(a1_eff)) * AU_PER_DAY2_TO_M_PER_S2
    sig_a_m_s2 = abs(float(sigma_a1_eff)) * AU_PER_DAY2_TO_M_PER_S2

    am_srp_nom = a_m_s2 / (P_RAD_1AU * (1.0 + eta_nominal))
    am_srp_nom_sig = sig_a_m_s2 / (P_RAD_1AU * (1.0 + eta_nominal))
    am_srp_sail = a_m_s2 / (P_RAD_1AU * (1.0 + eta_sail))

    # Equivalent slab thickness h_eff = 1 / (rho * (A/m))
    h_eff_porous_m = 1.0 / (rho_nominal * am_srp_nom) if am_srp_nom > 0 else float("inf")
    h_eff_rock_m = 1.0 / (rho_rock * am_srp_nom) if am_srp_nom > 0 else float("inf")
    h_eff_sail_m = 1.0 / (rho_rock * am_srp_sail) if am_srp_sail > 0 else float("inf")

    out: Dict[str, Any] = {
        "a1_eff_m_s2": a_m_s2,
        "sigma_a1_eff_m_s2": sig_a_m_s2,
        "am_srp_nominal_m2_kg": am_srp_nom,
        "am_srp_nominal_sigma": am_srp_nom_sig,
        "am_srp_sail_m2_kg": am_srp_sail,
        "h_eff_porous_mm": h_eff_porous_m * 1000.0,
        "h_eff_rock_mm": h_eff_rock_m * 1000.0,
        "h_eff_sail_mm": h_eff_sail_m * 1000.0,
        "is_thin_sail_5mm": bool(h_eff_porous_m * 1000.0 < 5.0),
    }

    # Radius sweep across albedos (or direct diameter if known)
    if diameter_km is not None and diameter_km > 0:
        r_nom = 0.5 * float(diameter_km) * 1000.0
        radius_source = "measured_diameter"
    elif h_nuc is not None:
        r_nom = photometric_radius_m(float(h_nuc), albedo_nominal)
        radius_source = f"photometric_pv_{albedo_nominal}"
    else:
        r_nom = None
        radius_source = "unavailable"

    out["radius_source"] = radius_source
    out["radius_nom_m"] = r_nom

    if r_nom is not None and r_nom > 0:
        am_sphere_nom = 3.0 / (4.0 * rho_nominal * r_nom)
        out["am_sphere_nom_m2_kg"] = am_sphere_nom
        out["srp_density_anomaly_ratio"] = am_srp_nom / am_sphere_nom

        # Albedo sweep [0.02, 0.50] if photometric
        if h_nuc is not None:
            r_min_pv = photometric_radius_m(float(h_nuc), 0.50)
            r_max_pv = photometric_radius_m(float(h_nuc), 0.02)
            out["radius_range_pv_002_050_m"] = [r_min_pv, r_max_pv]
            out["srp_anomaly_range_pv_002_050"] = [
                am_srp_nom / (3.0 / (4.0 * rho_nominal * r_min_pv)),
                am_srp_nom / (3.0 / (4.0 * rho_nominal * r_max_pv)),
            ]

        # Volatile mass-loss budget at 1 au and arc-integrated survival fraction
        mass_nom = (4.0 / 3.0) * math.pi * (r_nom ** 3) * rho_nominal
        a_bond = 0.38 * albedo_nominal  # standard Bowell phase integral q_p ~ 0.38 for low-albedo bodies
        volatiles: Dict[str, Dict[str, float]] = {}

        # Arc-integrated factor: integral of g_species(r(t)) dt over observed arc
        if r_samples_au is not None and len(r_samples_au) > 0:
            r_arr = np.asarray(r_samples_au, dtype=float)
        else:
            r_arr = np.array([1.0], dtype=float)

        for sp, (mu_amu, t_sub, l_sub) in VOLATILE_SPECIES.items():
            v_th = math.sqrt(8.0 * K_BOLTZMANN * t_sub / (math.pi * mu_amu * M_PROTON))
            mdot_req_1au = mass_nom * a_m_s2 / (zeta_collimation * v_th)
            mdot_max_1au = math.pi * (r_nom ** 2) * (1.0 - a_bond) * S0_W_M2 / l_sub
            feas_ratio = mdot_req_1au / mdot_max_1au if mdot_max_1au > 0 else float("inf")

            # Arc-integrated mass loss using r^-2 scaling of required thrust (conservative lower bound)
            mean_inv_r2 = float(np.mean(r_arr ** (-2.0)))
            delta_m = mdot_req_1au * mean_inv_r2 * (arc_days * DAY_SECONDS)
            frac_mass_loss = delta_m / mass_nom if mass_nom > 0 else float("inf")

            volatiles[sp] = {
                "v_th_m_s": v_th,
                "mdot_req_1au_kg_s": mdot_req_1au,
                "mdot_max_1au_kg_s": mdot_max_1au,
                "feasibility_ratio_req_over_max": feas_ratio,
                "arc_frac_mass_loss": frac_mass_loss,
            }
        out["volatiles"] = volatiles

    return out
