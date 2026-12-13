# REFEREE_R1.md — Independent CLEAN_ROOM Referee Audit

- **Target Repository:** `rpinho/jpl-sbdb-hyperbolic-nongrav-2026` (lane `alien_hyperbolic_nongrav`)
- **Audited Commit:** `8bbd3ed` (`Record fresh-clone bit-for-bit verification in STATUS.md`)
- **Audit Date (UTC):** 2026-12-13
- **VERDICT: MINOR REVISION**

---

## Executive Summary

This is a rigorously executed, properly blinded audit of the public NASA/JPL SBDB $e \ge 0.99$ non-gravitational acceleration catalog (`97` objects; `530` total $e > 1$ objects; `3` interstellar objects with non-gravs: `1I/'Oumuamua`, `2I/Borisov`, `3I/ATLAS`). Pre-unblinding discipline (`93c186b` `FREEZE.md` $\to$ `dac9e7d` code/tests/5,000-trial control swarm $\to$ `f39d6b5` unblinded audit + `GRIEF.md`), bare `pytest` hygiene (`12 passed in 1.00s`), JPL SBDB covariance parsing (`96/97` full SPD covariance matrices with zero sigma mismatches $>2\%$), physical units/energy balance, and bit-for-bit reproducibility of `results/unblinded_audit.json` all **pass** independent verification.

There are **0 FATAL** findings. None of the scientific conclusions change under independent re-derivation. I assign **`MINOR REVISION`** solely for a concrete numerical quadrature bug in `Model A` (`src/models.py:114-120`) that biases the headline `1I/'Oumuamua` Bayes factor by `+0.0358` dex (`+1.6773` vs exact `+1.6415`, and up to `1.76` dex on deeply negative high-SNR comets), plus three minor documentation/control-coverage disclosures itemized below.

---

## Independent Verification Receipts

| Check | Repo Claim | Independent Verification | Status |
|---|---|---|---|
| Blinding git order | `FREEZE.md` (`93c186b`) $\to$ controls (`dac9e7d`) $\to$ unblind (`f39d6b5`) | Verified via `git show --stat`; no `data/` or `unblinded_audit.json` prior to `f39d6b5` | **PASS** |
| Bare `pytest` | `12 passed` | `.venv/bin/pytest -v` $\to$ `12 passed in 1.00s` (`pyproject.toml` sets `pythonpath = ["."]`) | **PASS** |
| Data SHA256 integrity | `data/manifest.json` | All 4 `data/*.json` files match manifest SHA256 hashes identically | **PASS** |
| Bit-for-bit rerun | `diff` exit 0 | Reran `python -m src.audit` to temp dir; `unblinded_audit.json` bit-for-bit identical | **PASS** |
| Control swarm (5,000) | 98.14% SRP TPR (`1214/1237`), 0.92% outgas FPR (`16/1748`), 7.48% B-null FPR, 94.76% C 95% CI | Verified in `results/control_swarm.json` (`all_gates_passed: true`) | **PASS** |
| SBDB covariance parsing | `97` $e \ge 0.99$ non-gravs / `90` Model A evaluated | `96/97` full cov (`0` diag fallback, `1` fixed `A1_sigma=None`, `6` `A1=None`), `86` with transverse, `0` non-sym, `0` non-PD, `0` sigma mismatches $>2\%$ | **PASS** |
| Model A (`1I`, `2I`, `3I`) | `1I` #1/90 `+1.677` (`p=0.172`), `2I` `-4.819` (`p=9.77e-8`), `3I` `-4.465` (`p=1.72e-7`) | Independent `scipy.integrate.quad` on `1I`: `chi2_rad=3.523075`, `p_rad=0.171781` (exact match), **`log10_bf=+1.641494`** (`+0.0358` dex lower than `+1.677321`; Rank #1/90 unchanged) | **MINOR** |
| Model B (`q_fdr`) | `1I/2I/3I` non-outliers in `e>=0.99` (`B1`: `0.870/0.870/0.870`, `B2`: `0.962/0.824/0.922`, raw-`A1` `B2`: `0.865/0.805/0.166`) | Verified in `results/unblinded_audit.json`; however `B2_all_comets` shows `3I` `q_fdr=1.82e-6` (`z=5.53`) and `2I` `q_fdr=0.031` (`z=2.92`) due to `detail=None` `H2O` snowline collapse (see Minor #2) | **MINOR** |
| Model C (`1I` physics) | `A/m=0.9671`, `h_eff=2.068 mm`, `R=80.63 m`, `F_sub`: `H2O=2.353`, `CO2=1.161`, `CO=0.740`, `N2=0.695`, `H2=0.713` | Independently re-derived from raw JPL `q4` + physical constants: `a1_eff=2.409945e-7`, `A/m=0.967108`, `h_mm=2.068022`, `R=80.630 m`, `F_sub(H2O)=2.352767` (exact to 6+ digits) | **PASS** |

---

## FATAL Items

None.

---

## MINOR Items (Actionable Before Final `ACCEPT`)

### MINOR-1: Model A Adaptive Quadrature Clamp Bias (`src/models.py:114-120`)
- **Receipt:** In `model_a_bayesian_srp_vs_outgas` (`src/models.py:115-118`):
  ```python
  lo_loc = max(math.log(a1_min), math.log(max(a1_est - 8.0 * sig_a1, a1_min)))
  hi_loc = min(math.log(a1_max), math.log(min(a1_est + 8.0 * sig_a1, a1_max)))
  ```
  Whenever `a1_snr < 8` (including `1I/'Oumuamua` at `a1_snr = 7.80`), `a1_est - 8*sig_a1 <= 0`, clamping `lo_loc` all the way to `log(1e-13) = -29.93`. The 120-point local grid is stretched across 6.7 orders of magnitude (`dlog ~ 0.13`), under-resolving the conditional likelihood peak of `a1 | (A2=0, A3=0)`. Similarly, for high-SNR correlated comets where `a1_rad_gls` is shifted $>8\sigma_{A_1}$ from `a1_est`, the radial peak misses the local grid.
- **Exact Numerical Impact (`n_grid=320` vs `n_grid=5000` / `scipy.integrate.quad`):**
  - `1I/'Oumuamua`: repo `+1.6773` (`BF = 47.6:1`) vs exact `+1.6415` (`BF = 43.8:1`), error `+0.0358` dex.
  - 5 deeply negative comets exceed `0.05` dex error: `C/2024 E1 (Wierzchos)` (`-36.884` vs `-35.121`, diff `-1.763` dex), `C/2023 A3 (Tsuchinshan-ATLAS)` (`-995.088` vs `-994.089`, diff `-0.999` dex), `C/2021 A1 (Leonard)` (`+0.254` dex), `C/2014 E2 (Jacques)` (`-0.142` dex), `C/2002 T7 (LINEAR)` (`+0.098` dex).
  - Top-6 ranking is unchanged (`1I` remains Rank #1/90 at `+1.642 > +1.5`, `#2` `C/2013 US10` unchanged at `+1.193`).
- **Requested Fix:** Center local refinement around both `a1_est` and `a1_rad_gls` with a positive lower floor (e.g., `max(a1_center - 6*sig_cond, 0.1*a1_center)`), remove the unused `log_w = -math.log(n_grid)` at `src/models.py:108`, add a `pytest` regression test comparing `model_a_bayesian_srp_vs_outgas` against `scipy.integrate.quad` to `< 1e-3` dex, and regenerate `results/unblinded_audit.json`.

### MINOR-2: Undisclosed `B2_all_comets` Artifact for `2I` and `3I` (`src/audit.py:157`, `results/unblinded_audit.json:228-241, 384-397`)
- **Receipt:** In `results/unblinded_audit.json`, `model_b2_all_comets` reports `3I/ATLAS` at `z_loo = +5.53` (`q_fdr_loo = 1.82e-6`) and `2I/Borisov` at `z_loo = +2.92` (`q_fdr_loo = 0.0313`), with `beta_full["log10_r_med"] = -14.076`.
- **Root Cause:** In `src/audit.py:157`, the `q3` non-`e>=0.99` comets are parsed with `detail=None` (forcing Marsden `H2O` defaults whose `g(r_med)` collapses by 10+ dex beyond `2.808 au`), whereas `2I` (`r_med = 3.79 au`) and `3I` (`r_med = 5.93 au`) have `detail != None` and pure $r^{-2}$ (`is_pure_r2 = True`), so their `a1_eff` does not collapse.
- **Requested Fix:** Explicitly disclose this `B2_all_comets` `H2O`-vs-$r^{-2}$ mismatch in `GRIEF.md` §3.1 (alongside the `e >= 0.99` snowline collapse already disclosed).

### MINOR-3: Minor Pre-Registration Deviations in `src/swarm_controls.py` vs `FREEZE.md`
- **Receipt 1 (`FREEZE.md:111` vs `src/swarm_controls.py:177-182, 342`):** `FREEZE.md` specified `Gate C-Cal` as `1sigma` coverage `>= 95%` (mathematically impossible for Gaussian noise where `1sigma` is `68.3%`). The author transparently corrected this pre-unblinding (`dac9e7d`) to `95% CI` (`<= 1.96 sigma`, threshold `>= 0.93`, achieving `94.76%`), though the comment states `"we also track 1-sigma below"` without actually recording 1-sigma coverage.
- **Receipt 2 (`src/swarm_controls.py:227`):** Model B control gates were evaluated only on `mode="B2"`, not `mode="B1"`.
- **Requested Fix:** Document both minor deviations explicitly in `GRIEF.md` (no need to re-run the pre-unblinding swarm).

### MINOR-4: Minor Physical & Reproducibility Caveats (Disclosure Only)
- **Pre-discovery perihelion mass loss (`src/models.py:611-613`):** `arc_frac_mass_loss` (`8.3%–15.2%` for `1I`) integrates only over the observed post-perihelion arc (`[1.09, 2.87]` au), omitting `1I`'s perihelion passage at `q = 0.256` au where hypervolatile ($\mathrm{H_2}/\mathrm{N_2}$) mass loss would be much larger. Worth a 1-sentence disclosure in `GRIEF.md`.
- **Perihelion delay `DT` (`src/orbit.py:227-244`):** `effective_a1_r2` ignores `DT` when present (e.g., `C/2006 S3` `DT = 955 d`; invariant for pure-$r^{-2}$ `2I`/`3I`).
- **`M_PROTON` vs `u` (`src/models.py:27, 605`):** Uses proton mass (`1.67262e-27 kg`) rather than unified atomic mass unit (`1.66054e-27 kg`), a negligible `0.36%` shift in `v_th`.
- **Gitignored `data/*.json` (`.gitignore:5`):** Fresh-clone bit-for-bit reproducibility requires the cached `data/` snapshot verified against `data/manifest.json` SHA256 (live JPL SBDB queries may drift over time as new orbits are published).
