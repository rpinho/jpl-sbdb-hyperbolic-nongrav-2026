# LAUNCH_FACTS.md — Verified Release Facts

- **Repository:** https://github.com/rpinho/jpl-sbdb-hyperbolic-nongrav-2026
- **Zenodo DOI:** https://doi.org/10.5281/zenodo.25161082 (Concept DOI: `10.5281/zenodo.25161081`, Record: https://zenodo.org/records/25161082)
- **Author:** Ricardo Pinho (ORCID: `0009-0006-2744-2599`)
- **Referee Verdict:** `ACCEPT` (`REFEREE_R2.md`, 2026-12-13; R1 had 0 FATAL, 4 MINOR, all 4 closed and independently verified)
- **Verification:** `13/13` bare `pytest` pass; bit-for-bit `diff` exit 0 on `results/unblinded_audit.json` and `results/assumptions_checks.json` from a fresh clone using SHA256-verified `data/` snapshots.
- **AI-Assistance Disclosure:** Directed by Ricardo Pinho; analysis and independent blind CLEAN_ROOM refereeing performed by AI agents; numbers reproduced bit-for-bit from a fresh clone. Not externally peer-reviewed.

## Exact Verified Numbers (`results/unblinded_audit.json` & `results/control_swarm.json`)

- **JPL SBDB Census:**
  - `530` total hyperbolic (`e > 1.0`) objects in JPL SBDB; `49` (`9.2%`) have fitted non-gravitational parameters.
  - `97` objects with `e >= 0.99` and non-grav parameters (`96/97` with full SPD covariance matrices; `90` evaluated in Model A).
  - `367` all-eccentricity non-grav comets modeled (`1,008` total non-grav catalog entries).
  - `3` interstellar objects with fitted non-gravs: `1I/'Oumuamua` (`e = 1.2011`), `2I/Borisov` (`e = 3.3565`), `3I/ATLAS` (`e = 6.1235`).
- **Pre-Unblinding Control Swarm (5,000 trials, all 6 gates PASS):**
  - Model A: `98.14%` pure-SRP high-SNR recovery (`1214/1237`), `97.32%` tilted-sail recovery (`799/821`), `0.92%` outgassing null strong-SRP FPR (`16/1748`).
  - Model B: `7.48%` null LOO FPR at `alpha = 0.05` (`187/2500`), `7.80%` scrambled null FPR, `98.93%` high-`A/m` recovery (`371/375`).
  - Model C: `94.76%` 95% CI `(A/m)` coverage, `98.36%` thin-sail (`<5 mm`) recovery (`1323/1345`), `1.12%` outgassing null thin-sail FPR.
- **Headline Interstellar Findings:**
  - `1I/'Oumuamua`: Model A Rank #1/90 (`log10_bf_rad_vs_out = +1.6415`, `BF = 43.8:1`, `p_rad = 0.172`, `trans_ratio = 0.0765`, `log10_bf_sail_vs_out = +0.587`), but 5 active comets reach `+0.99` to `+1.19` with smaller transverse ratios (`0.0014` to `0.0231`). Not an `|A1|` outlier (`B1 q_fdr = 0.870`, `B2 q_fdr = 0.962`, raw-`A1` `B2 z_loo = +0.55`, `q_fdr = 0.865`). Model C: `(A/m)_SRP = 0.967 m^2/kg` (`h_eff = 2.07 mm` porous / `0.52 mm` rock), `F_sub(H2O) = 2.35`, `F_sub(CO2) = 1.16`, `F_sub(CO) = 0.740`, `F_sub(N2) = 0.695`, `F_sub(H2) = 0.713` (`8.3%-15.2%` post-perihelion arc mass loss; `R^2(CO, r^-2) = 0.9987`).
  - `2I/Borisov`: JPL pure `r^-2` fit, yet active comet (`M1 = 13.8`, `trans_ratio = 0.3912`), rejected as radial SRP at `p_rad = 9.77e-8` (`log10_bf = -4.8187`). Raw-`A1` `B2 z_loo = -0.69` (`q_fdr = 0.805`).
  - `3I/ATLAS`: JPL pure `r^-2` fit, yet active comet (`M1 = 11.8`, `trans_ratio = 0.2741`), rejected as radial SRP at `p_rad = 1.72e-7` (`log10_bf = -4.4654`). Raw-`A1` `B2 z_loo = -2.44` (`q_fdr = 0.166`).
- **Key Caveats (Disclosed in `GRIEF.md`):**
  - `B2_all_comets` spuriously flags `3I` (`z = +5.53`) and `2I` (`z = +2.92`) solely because non-`e>=0.99` reference comets were parsed with `detail=None` (forcing Marsden `H2O` snowline collapse beyond `2.808 au`).
  - `1I` `arc_frac_mass_loss` (`8.3%-15.2%`) covers only the observed post-perihelion arc `[1.09, 2.87]` au, omitting pre-discovery perihelion at `q = 0.256` au.
