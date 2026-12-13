# Blind Statistical & Physical Audit of Hyperbolic Non-Gravitational Accelerations (NASA/JPL SBDB)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25161082.svg)](https://doi.org/10.5281/zenodo.25161082)

A pre-registered, blinded statistical and physical audit of non-gravitational accelerations $(A_1, A_2, A_3)$ across the entire public NASA/JPL Small-Body Database (SBDB) hyperbolic and near-parabolic catalog ($e \ge 0.99$), cross-checked against all JPL SBDB non-gravitational comets.

## Core Finding

Across **97** $e \ge 0.99$ objects with fitted non-gravitational parameters (out of **530** total $e > 1.0$ objects and **367** all-eccentricity non-grav comets), **none of the three interstellar objects (`1I/'Oumuamua`, `2I/Borisov`, `3I/ATLAS`) is a statistically significant $|A_1|$ population outlier**, and **none requires an artificial solar sail**:

1. **Model A (Full-Covariance Bayesian Radial SRP vs Outgassing):**
   - `1I/'Oumuamua` ranks #1 of 90 evaluated objects (`log10_bf_rad_vs_out = +1.6415`, Bayes factor `43.8:1`, `p_rad = 0.172`, `trans_ratio = 0.0765`), but this is moderate evidence rather than proof of solar radiation pressure (SRP). Five overtly active comets (`C/2013 US10`, `C/2000 WM1`, `C/2017 T2`, `C/2020 F8`, `C/1986 P1`) achieve `log10_bf = +0.99` to `+1.19` with even smaller transverse ratios (`0.0014` to `0.0231`).
   - **Empirical counterexample to "pure $r^{-2}$ fit = SRP":** Only two objects in the entire $e \ge 0.99$ catalog are fit by JPL with a pure $r^{-2}$ law (`NK=0, NM=2, R0=1, ALN=1`): `2I/Borisov` (`C/2019 Q4`) and `3I/ATLAS` (`C/2025 N1`). Both are active comets (`M1 = 13.8` and `11.8`) with large transverse/normal accelerations (`trans_ratio = 0.391` and `0.274`) that Model A rejects as pure radial SRP at `p_rad = 9.77e-8` (`log10_bf = -4.819`) and `p_rad = 1.72e-7` (`log10_bf = -4.465`).
2. **Model B (Leave-One-Out Population Regression & Robust Mahalanobis Distance):**
   - In both pre-registered $e \ge 0.99$ specifications (`B1` with unified magnitude + activity flag; `B2` orbital-dynamic without magnitudes) and the post-unblinding raw-$|A_1|$ diagnostic (`sigma_int = 0.414` dex), none of `1I`, `2I`, or `3I` is an FDR-significant outlier (`q_fdr = 0.865`, `0.805`, `0.166` in raw-$|A_1|$ `B2`; `q_fdr = 0.870` for all three in `B1`).
3. **Model C (Physical $A/m$ & Sublimation Energy Balance):**
   - Interpreting `1I/'Oumuamua`'s radial acceleration as pure SRP yields `(A/m)_SRP = 0.967 m^2/kg` (`h_eff = 2.07 mm` at `500 kg/m^3` or `0.52 mm` at `2000 kg/m^3`), ~`52,000x` larger than a solid `R = 80.6 m` sphere (`p_V = 0.10`).
   - However, pure $\mathrm{H_2O}$ (`F_sub = 2.35`) and $\mathrm{CO_2}$ (`F_sub = 1.16`) exceed the spherical solar energy ceiling, whereas dust-free hypervolatile $\mathrm{N_2}$ (`F_sub = 0.695`), $\mathrm{H_2}$ (`0.713`), and $\mathrm{CO}$ (`0.740`) satisfy solar energy balance with `8.3%-15.2%` mass loss over the observed post-perihelion arc (`[1.09, 2.87]` au), and are nearly collinear with $r^{-2}$ (`R^2(CO, r^-2) = 0.9987`).

## Interstellar Objects Summary

| Object | `e` | `q` (au) | JPL Law | `trans_ratio` | Model A `log10 BF` | Model A `p_rad` | Raw-`A1` `B2` `z_loo` (`q_fdr`) |
|---|---|---|---|---|---|---|---|
| `1I/'Oumuamua` (`A/2017 U1`) | 1.2011 | 0.256 | CO/CO2-like (`R0=5.0`) | 0.0765 | `+1.6415` | `0.172` | `+0.55` (`0.865`) |
| `2I/Borisov` (`C/2019 Q4`) | 3.3565 | 2.007 | Pure $r^{-2}$ | 0.3912 | `-4.8187` | `9.77e-8` | `-0.69` (`0.805`) |
| `3I/ATLAS` (`C/2025 N1`) | 6.1235 | 1.352 | Pure $r^{-2}$ | 0.2741 | `-4.4654` | `1.72e-7` | `-2.44` (`0.166`) |

## Blinding, Control Swarm & Independent Refereeing

- **Pre-registration:** `FREEZE.md` was committed before fetching or scoring any $e \ge 0.99$ data.
- **Pre-unblinding control swarm (`results/control_swarm.json`):** 5,000 synthetic trials (`2,500` SRP/sail injections + `2,500` outgassing/scrambled nulls) passed all 6 mandatory gates:
  - Model A pure-SRP high-SNR recovery: `98.14%` (`1214/1237`); tilted-sail: `97.32%` (`799/821`); outgassing null strong-SRP FPR: `0.92%` (`16/1748`).
  - Model B null LOO FPR at $\alpha = 0.05$: `7.48%` (`187/2500`); high-$A/m$ injection recovery: `98.93%` (`371/375`).
  - Model C 95% CI coverage: `94.76%`; thin-sail (`<5 mm`) recovery: `98.36%` (`1323/1345`); outgassing null thin-sail FPR: `1.12%`.
- **Independent blind `CLEAN_ROOM` refereeing:** Round 1 (`REFEREE_R1.md`) returned `MINOR REVISION` (0 FATAL, 4 MINOR). Round 2 (`REFEREE_R2.md`) independently verified all 4 closures (including `< 2e-5` dex Model A quadrature agreement against `scipy.integrate.quad` across `1I`/`2I`/`3I` and correlated comets) and returned **`VERDICT: ACCEPT`**.
- **Known caveats & bugs fixed:** All modeling artifacts (including the `H2O` snowline collapse in `B2_all_comets`, pre-discovery perihelion mass loss for `1I`, and Model A quadrature fix) are documented in `GRIEF.md` and `ASSUMPTIONS.md`, with permanent regression tests in `tests/`.

## Reproduction

Public NASA/JPL SBDB JSON snapshots (832 KB total) and their SHA256 manifest (`data/manifest.json`) are bundled in `data/` for exact offline bit-for-bit reproduction:

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy pytest
.venv/bin/pytest -v
.venv/bin/python -m src.audit
.venv/bin/python -m src.assumptions_checks
```

Expected output: `13 passed`, and `results/unblinded_audit.json` / `results/assumptions_checks.json` match the committed files bit-for-bit.

## Repository Contents

- `FREEZE.md`: Pre-registration protocol committed prior to unblinding.
- `ASSUMPTIONS.md`: Mathematical proofs and numerical counterexamples for modeling assumptions.
- `GRIEF.md`: Adversarial referee critique, bug fixes, and caveats.
- `REFEREE_R1.md`, `REFEREE_R2.md`: Independent blind `CLEAN_ROOM` referee reports (`R2 VERDICT: ACCEPT`).
- `LAUNCH_FACTS.md`: Compact verified facts sheet.
- `src/`: Orbit/radial-law utilities (`orbit.py`), Models A/B/C (`models.py`), SBDB client (`sbdb.py`), control swarm (`swarm_controls.py`), audit runner (`audit.py`), and assumption checks (`assumptions_checks.py`).
- `tests/`: 13 permanent unit and regression tests.
- `data/`: Public JPL SBDB JSON snapshots and `manifest.json` (SHA256 verified).
- `results/`: `unblinded_audit.json`, `control_swarm.json`, `assumptions_checks.json`.

## Citation

Pinho, R. (2026). *Blind Statistical and Physical Audit of Non-Gravitational Accelerations in Hyperbolic and Near-Parabolic NASA/JPL SBDB Objects (e >= 0.99)* (Version 1.0.0) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.25161082

## AI-Assistance Disclosure & Review Status

Directed by Ricardo Pinho; analysis and independent blind CLEAN_ROOM refereeing performed by AI agents; numbers reproduced bit-for-bit from a fresh clone. Not externally peer-reviewed.

## License

- Code (`src/`, `tests/`): MIT License.
- Documentation, data manifest, and results: CC-BY-4.0 (raw JPL SBDB snapshots originate from NASA/JPL public APIs).
