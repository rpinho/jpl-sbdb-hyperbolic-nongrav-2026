# GRIEF.md — Adversarial Referee Critique & Self-Audit

Written as the harshest possible peer referee attacking every claim, method, and number in this audit (updated after CLEAN_ROOM `REFEREE_R1.md` minor revision).

---

## 1. Fatal Objection to Any "SRP Sail" Claim for `1I/'Oumuamua`

**Attack:** Model A ranks `1I/'Oumuamua` #1 out of 90 $e \ge 0.99$ objects (`log10_bf_rad_vs_out = +1.6415`, $\mathrm{BF} = 43.8:1$, `p_rad = 0.172`). Does this prove SRP?

**No — three concrete refutations:**
1. **Active comets mimic radial SRP when thermal lag is small:** In the very same Model A leaderboard, five overtly active outgassing comets (`C/2013 US10`, `C/2000 WM1`, `C/2017 T2`, `C/2020 F8`, `C/1986 P1`) achieve $\log_{10}\mathrm{BF}_{\text{rad/out}} = +0.99$ to $+1.19$ with even smaller transverse ratios (`0.0014` to `0.0231`) than `'Oumuamua` (`0.0765`). A rapidly tumbling body or a pole-on/low-thermal-lag jet naturally suppresses $A_2$ and $A_3$ without invoking SRP.
2. **Moderate Bayes factor, not decisive:** $\log_{10}\mathrm{BF} = +1.6415$ is sensitive to the assumed outgassing prior width ($\sigma_{\text{out}} = 0.30$). Against the tilted-sail/moderate-transverse hypothesis, $\log_{10}\mathrm{BF}_{\text{sail/out}}$ is only `+0.587` (`3.9:1`). Moreover, `'Oumuamua`'s fitted $A_2 = +1.441 \times 10^{-8}$ and $A_3 = +1.574 \times 10^{-8}$ are non-zero ($\chi^2_{\text{rad}} = 3.52$ on 2 dof).
3. **Hypervolatile outgassing is collinear with $r^{-2}$ and energetically feasible:** Over `'Oumuamua`'s observed arc `[1.09, 2.87]` au, $R^2(\mathrm{CO}, r^{-2}) = 0.9987$ and $R^2(\mathrm{CO_2}, r^{-2}) = 0.9977$ (and JPL's own orbit fit uses a CO/CO2-like law `R0 = 5.0, NM = 2.0, NN = 3.0, NK = 2.6`, not pure $r^{-2}$). Model C proves that dust-free $\mathrm{N_2}$, $\mathrm{H_2}$, or $\mathrm{CO}$ sublimation satisfies solar energy balance ($\mathcal{F}_{\text{sub}} = 0.69\text{–}0.74$) with only `8.3%–15.2%` total mass loss across the observed post-perihelion arc (see §4 for the pre-discovery perihelion caveat).

---

## 2. Real-World Counterexample Against "Pure $r^{-2}$ JPL Fit = SRP"

In our census of 97 $e \ge 0.99$ non-grav objects, **only two** objects were fit by JPL with pure $r^{-2}$ (`NK=0, NM=2, R0=1, ALN=1`): **`2I/Borisov`** (`C/2019 Q4`) and **`3I/ATLAS`** (`C/2025 N1`). Yet BOTH are overtly active comets (`M1 = 13.8` and `11.8`) with large transverse/normal accelerations (`trans_ratio = 0.391` and `0.274`) that Model A rejects as pure radial SRP at $p_{\text{rad}} = 9.77 \times 10^{-8}$ (`log10_bf = -4.819`) and $p_{\text{rad}} = 1.72 \times 10^{-7}$ (`log10_bf = -4.465`). This is an airtight empirical refutation of equating a pure-$r^{-2}$ JPL fit with SRP.

---

## 3. Modeling Artifacts, Bugs & Pre-Registration Deviations (Disclosed & Fixed)

1. **Long-arc $\mathrm{H_2O}$ snowline collapse in frozen `A1_eff` (both `e >= 0.99` and `B2_all_comets`):**
   - Our frozen standardization $A_{1,\text{eff}} = A_1 g_{\text{JPL}}(r_{\text{med}}) r_{\text{med}}^2$ evaluated standard Marsden $g_{\mathrm{H_2O}}(r)$ at the uniform-in-time arc median $r_{\text{med}}$. For long-arc comets discovered far beyond $2.808\,\text{au}$ (e.g., `C/2017 K2 (PANSTARRS)`, `C/2009 P1`), $g_{\mathrm{H_2O}}(r_{\text{med}}) \sim 10^{-15}$, collapsing `A1_eff` by 10–15 orders of magnitude and inflating `B1`/`B2` intrinsic scatter $\sigma_{\text{int}}$ to `1.56–2.08` dex.
   - **`B2_all_comets` `detail=None` mismatch (MINOR-2 disclosure):** In `src/audit.py`, the non-`e>=0.99` reference comets from `q3` are parsed with `detail=None`, forcing standard Marsden $\mathrm{H_2O}$ defaults whose `g(r_med)` collapses by 10+ dex beyond `2.808 au` (driving `beta_full["log10_r_med"] = -14.076`), whereas `2I/Borisov` (`r_med = 3.79 au`) and `3I/ATLAS` (`r_med = 5.93 au`) were parsed with full `detail` and pure $r^{-2}$ (`is_pure_r2 = True`) so their `a1_eff` did not collapse. Consequently, `B2_all_comets` spuriously flags `3I/ATLAS` (`z_loo = +5.53, q_fdr = 1.82e-6`) and `2I/Borisov` (`z_loo = +2.92, q_fdr = 0.0313`). This is purely a radial-law standardization mismatch, NOT a physical outlier signal.
   - **Sensitivity Check:** We retain the frozen `A1_eff` results transparently AND report the post-unblinding diagnostic `diagnostic_raw_a1_b2_099` using raw $1\,\text{au}$-normalized JPL `|A1|` (where $\sigma_{\text{int}}$ drops to `0.414` dex). The scientific conclusion is **unchanged**: none of the three interstellar objects (`1I`, `2I`, `3I`) is a statistically significant $|A_1|$ outlier (`z_loo = +0.55, -0.69, -2.44`; `q_fdr = 0.865, 0.805, 0.166`).
2. **Model A adaptive quadrature clamp bug (MINOR-1 fix):**
   - In our initial unblinded run (`f39d6b5`), `lo_loc = max(log(a1_min), log(max(a1_est - 8*sig_a1, a1_min)))` clamped to `log(1e-13)` whenever `a1_snr < 8` (including `1I/'Oumuamua` at `SNR = 7.80`), biasing `1I`'s $\log_{10}\mathrm{BF}$ by `+0.0358` dex (`+1.6773` vs exact `+1.6415`) and causing up to `1.76` dex error on deeply negative high-SNR correlated comets where `a1_rad_gls` shifted far from `a1_est`.
   - **Fix & Permanent Regression Test:** `model_a_bayesian_srp_vs_outgas` now refines around both `|a1_hat|` and conditional radial peak `|a1_gls|` with a positive lower floor (`0.1 * center`) and tight inner core (`±5*sigma`), matching `scipy.integrate.quad` to `< 2e-5` dex across `1I` (`+1.64148` vs `+1.64149`) and all extreme correlated comets (`tests/test_core.py::test_regression_model_a_quadrature_matches_scipy_quad`). Unused `log_w` was also removed.
3. **Singleton `is_active = 0` LOO leverage blowup in `Model B1`:**
   - Because `1I/'Oumuamua` is the *only* inactive (`M1 = None`) object among all 97 $e \ge 0.99$ non-grav objects, leaving it out made the `is_active` column identically `1.0`, causing rank deficiency and a $10^{10}$ leverage variance blowup (`z_loo = -0.0001`).
   - **Fix & Permanent Regression Test:** `model_b_population_regression` drops zero-variance non-intercept columns during LOO refitting (`tests/test_core.py::test_regression_model_b1_singleton_inactive_no_leverage_blowup`), restoring clean `z_loo = -0.633` for `'Oumuamua`.
4. **Missing `A1_sigma` (`None`) on fixed-parameter JPL orbits:**
   - Fixed by defaulting `None` to `0.0` in `src/models.py` with permanent regression test `test_regression_model_b_handles_none_sigma_a1`.
5. **Pre-registration deviations in `src/swarm_controls.py` vs `FREEZE.md` (MINOR-3 disclosure):**
   - `FREEZE.md` originally wrote `Gate C-Cal` as `1sigma` coverage `>= 95%` (mathematically impossible for Gaussian noise where `1sigma` coverage is `68.3%`). This was corrected pre-unblinding (`dac9e7d`) to `95% CI (<= 1.96 sigma)` coverage `>= 93%` (achieving `94.76%`), though the inline code comment mentioned tracking 1-sigma without logging a separate 1-sigma field.
   - Pre-unblinding Model B control gates were evaluated on `mode="B2"` only (not `mode="B1"`), and Huber-IRLS capping yielded slightly anti-conservative empirical null FPR of `7.48%` (`7.80%` on scrambled nulls) at nominal $\alpha = 0.05$ (within the frozen `[2%, 8%]` gate).

---

## 4. Physical & Reproducibility Caveats (MINOR-4 Disclosure)

- **Pre-discovery perihelion mass loss:** `arc_frac_mass_loss` (`8.3%–15.2%` for `1I`) integrates only over the observed post-perihelion arc (`[1.09, 2.87]` au), omitting `1I`'s pre-discovery perihelion passage at `q = 0.256` au where hypervolatile ($\mathrm{H_2}/\mathrm{N_2}$) mass loss would be substantially larger.
- **Perihelion delay `DT`:** `effective_a1_r2` evaluates $g_{\text{JPL}}(r_{\text{med}})$ without shifting by JPL's perihelion delay `DT` when present (e.g., `C/2006 S3` `DT = 955 d`; invariant for pure-$r^{-2}$ `2I`/`3I`).
- **Atomic mass constant:** `src/models.py` uses `M_PROTON = 1.6726219e-27 kg` rather than the unified atomic mass unit `u = 1.6605391e-27 kg`, a negligible `0.36%` shift in thermal speed $v_{\text{th}}$.
- **Selection bias & missing nuclear magnitudes:** Only `49 / 530` (`9.2%`) of JPL $e > 1.0$ objects have fitted non-gravs, and neither `2I/Borisov` nor `3I/ATLAS` has `H`/`M2` in JPL SBDB `phys_par` (only coma `M1`), preventing direct Model C sublimation-budget inversion from SBDB alone. Sunward photocenter coma offsets can also bias active-comet $A_1$.
- **Data snapshot reproducibility:** `data/*.json` is gitignored; fresh-clone bit-for-bit reproducibility requires the cached `data/` snapshot verified against `data/manifest.json` SHA256 (live JPL SBDB queries can drift over time as JPL updates orbit solutions).
