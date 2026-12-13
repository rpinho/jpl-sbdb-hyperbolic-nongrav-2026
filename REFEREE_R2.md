# REFEREE_R2.md — Scoped R2 Verification Audit

- **Target Repository:** `rpinho/jpl-sbdb-hyperbolic-nongrav-2026` (lane `alien_hyperbolic_nongrav`)
- **Audited Commit:** `3b19005` (`R1 revision: fix Model A quadrature clamp (MINOR-1) and disclose MINOR-2/3/4 in GRIEF.md`)
- **Audit Date (UTC):** 2026-12-13
- **VERDICT: ACCEPT**

---

## R1 Minor Items Closure Matrix

| R1 Item | Required Action | R2 Independent Verification (Commit `3b19005`) | Status |
|---|---|---|---|
| **MINOR-1** | Fix Model A quadrature clamp (`src/models.py:114-120`), remove unused `log_w`, add `scipy.quad` pytest regression, regenerate `unblinded_audit.json` | `src/models.py` now refines around both `|a1_hat|` and conditional `|a1_gls|` with positive lower floor + tight inner core; unused `log_w` removed. Max `|delta log10_bf|` (`n_grid=320` vs `5000`) across all 90 objects dropped from `1.7626` dex to **`8.07e-5` dex**. Independent `scipy.integrate.quad` agrees to `< 2e-5` dex on all tested objects: `1I` `+1.64148` vs `+1.64149` (`-1.56e-5`), `2I` `-4.81868` (`-5.86e-6`), `3I` `-4.46537` (`+1.75e-6`), `C/2024 E1` `-35.12109` (`-5.04e-6`), `C/2023 A3` `-994.08949` (`+6.45e-7`). Regression test `test_regression_model_a_quadrature_matches_scipy_quad` added; `13/13` bare pytest pass in `1.07s`. `unblinded_audit.json` updated (`1I = +1.641478`) and bit-for-bit reproducible on rerun. | **CLOSED** |
| **MINOR-2** | Disclose `B2_all_comets` `detail=None` / `H2O`-vs-$r^{-2}$ mismatch for `2I` & `3I` in `GRIEF.md` | Explicitly disclosed in `GRIEF.md` §3.1 with exact `z_loo`, `q_fdr`, and `beta_full["log10_r_med"] = -14.076` receipts. | **CLOSED** |
| **MINOR-3** | Disclose pre-registration deviations (`Gate C-Cal` 95% CI fix & Model B control swarm `mode="B2"` only) in `GRIEF.md` | Explicitly disclosed in `GRIEF.md` §3.5. | **CLOSED** |
| **MINOR-4** | Disclose pre-discovery perihelion mass-loss omission (`q=0.256 au`), `DT` omission, `M_PROTON` vs `u`, and gitignored `data/*.json` snapshot caveat | All four items cleanly disclosed in `GRIEF.md` §4. | **CLOSED** |

---

## Final Determination

All four `MINOR` items from `REFEREE_R1.md` are fully resolved and independently verified with exact numerical receipts, `13/13` bare `pytest` passing, `< 2e-5` dex quadrature agreement with `scipy.integrate.quad` across `1I`/`2I`/`3I` and correlated comets (`< 1e-4` dex across all 90 objects), and bit-for-bit reproducibility of `results/unblinded_audit.json`.

**VERDICT: ACCEPT**
