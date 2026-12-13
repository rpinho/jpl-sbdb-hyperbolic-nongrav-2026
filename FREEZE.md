# FREEZE.md — Pre-Registration Protocol (Committed Before Unblinding)

**Lane:** `alien_hyperbolic_nongrav`  
**Date (UTC):** 2026-12-13  
**Blinding Status:** BLIND — No `e >= 0.99` or interstellar (`e > 1`) objects have been fetched, inspected, or scored prior to this freeze commit.

---

## 1. Scientific Hypothesis & Audit Objective

We perform an independent, blind statistical and physical audit of non-gravitational accelerations $(A_1, A_2, A_3)$ across the entire public NASA/JPL Small-Body Database (SBDB) hyperbolic and near-parabolic catalog ($e \ge 0.99$), cross-checked against the full JPL SBDB non-gravitational comet catalog.

**Core Question:** Are interstellar objects (e.g., `1I/'Oumuamua`, `2I/Borisov`, and any other $e > 1$ objects in JPL SBDB) genuine statistical or physical outliers in radial/transverse/normal non-gravitational acceleration relative to volatile outgassing comets and solar radiation pressure (SRP) physical bounds?

---

## 2. Exact Public Data Queries (JPL SBDB API)

All data are fetched strictly from public NASA/JPL SBDB REST endpoints:

1. **Query 1 — All $e \ge 0.99$ objects with any non-gravitational parameter defined:**
   - URL: `https://ssd-api.jpl.nasa.gov/sbdb_query.api`
   - `fields`: `spkid,full_name,pdes,class,e,q,H,M1,M2,K1,K2,diameter,albedo,A1,A2,A3,A1_sigma,A2_sigma,A3_sigma,DT,DT_sigma,data_arc,n_obs_used,rms,condition_code,first_obs,last_obs,tp`
   - `sb-cdata`: `{"and":["e|GE|0.99",{"or":["A1|DF","A2|DF","A3|DF"]}]}`

2. **Query 2 — Complete $e > 1.0$ hyperbolic census (with or without non-gravs):**
   - URL: `https://ssd-api.jpl.nasa.gov/sbdb_query.api`
   - Same `fields`
   - `sb-cdata`: `{"and":["e|GT|1.0"]}`
   - Used solely to establish catalog completeness, selection fraction with measured non-gravs, and identify all strongly hyperbolic ($e > 1.05$) / interstellar-designated objects.

3. **Query 3 — Full JPL SBDB non-grav comet reference population (all eccentricities):**
   - URL: `https://ssd-api.jpl.nasa.gov/sbdb_query.api`
   - Same `fields`
   - `sb-cdata`: `{"or":["A1|DF","A2|DF","A3|DF"]}`
   - Filtered by `class` into cometary classes (`HYP, PAR, COM, JFc, JFC, HTC, ETc, CTc`) vs asteroidal classes for cross-check of population scaling laws.

4. **Query 4 — Per-object covariance matrix, exact non-grav law parameters, and physical parameters:**
   - URL: `https://ssd-api.jpl.nasa.gov/sbdb.api?sstr=<spkid>&cov=mat&phys-par=1`
   - Fetched for **every** object in Query 1 (all $e \ge 0.99$ with defined $A_1$, $A_2$, or $A_3$).
   - Extracts: full covariance matrix `orbit.covariance`, non-grav model parameters (`A1, A2, A3, ALN, NK, NM, NN, R0, DT`), physical parameters (`H, M1, M2, K1, K2, diameter, albedo`), and arc metadata (`first_obs, last_obs, tp`).

---

## 3. Three Independent Physical & Statistical Models

All three models are implemented in `src/models.py` and calibrated/validated on synthetic injections and nulls **before** unblinding.

### Physical Constants & Standardization
- Astronomical Unit: $1\,\text{au} = 1.495978707 \times 10^{11}\,\text{m}$
- Day: $1\,\text{d} = 86400\,\text{s}$
- Acceleration conversion: $1\,\text{au/d}^2 = 20.0400096\,\text{m/s}^2$
- Solar constant at $1\,\text{au}$: $S_0 = 1361.0\,\text{W/m}^2$, $c = 2.99792458 \times 10^8\,\text{m/s}$, $P_{\text{rad}}(1\,\text{au}) = S_0/c = 4.539807 \times 10^{-6}\,\text{N/m}^2$
- Marsden $g(r)$ radial law:
  $$g(r; \alpha, r_0, m, n, k) = \alpha \left(\frac{r}{r_0}\right)^{-m} \left[1 + \left(\frac{r}{r_0}\right)^n\right]^{-k}$$
  - Standard $\mathrm{H_2O}$: $\alpha = 0.1112620426$, $r_0 = 2.808\,\text{au}$, $m = 2.15$, $n = 5.093$, $k = 4.6142$
  - $\mathrm{CO_2}$ proxy: $r_0 = 6.0\,\text{au}$, $m = 2.15$, $n = 5.093$, $k = 4.6142$ (normalized so $g(1\,\text{au})=1$)
  - $\mathrm{CO}$ proxy: $r_0 = 15.0\,\text{au}$, $m = 2.15$, $n = 5.093$, $k = 4.6142$ (normalized so $g(1\,\text{au})=1$)
  - Pure $r^{-2}$ SRP: $\alpha = 1.0$, $r_0 = 1.0\,\text{au}$, $m = 2.0$, $k = 0.0$
- **Effective $1\,\text{au}$ $r^{-2}$-equivalent acceleration:** Because JPL fits different objects with either Marsden $\mathrm{H_2O}$ $g(r)$ or $r^{-2}$ (or custom $r_0$), we standardize every object's radial acceleration at its observation-arc median heliocentric distance $\bar{r}$:
  $$A_{1,\text{eff}} = A_1 \cdot g_{\text{JPL}}(\bar{r}) \cdot \bar{r}^2$$
  where $g_{\text{JPL}}(r)$ uses the exact `(ALN, NK, NM, NN, R0)` parameters reported in `orbit.model_pars` (defaulting to standard Marsden $\mathrm{H_2O}$ when omitted by JPL). We verify $A_{1,\text{eff}} \equiv A_1$ whenever JPL used pure $r^{-2}$.

### Model A: Bayesian Model Comparison — Marsden Outgassing vs Pure $r^{-2}$ SRP (with Full Covariance Matrix)
- Uses the measured vector $\hat{\mathbf{a}} = (\hat{A}_1, \hat{A}_2, \hat{A}_3)^T$ (or $(\hat{A}_1, \hat{A}_2)^T$ when $A_3$ is not estimated) and its exact JPL covariance submatrix $\Sigma_A$.
- Compares three explicit hypotheses via marginal likelihood (exact numerical quadrature over $A_1 > 0$ and analytical Gaussian marginalization over $(A_2, A_3)$):
  1. $M_{\text{SRP,rad}}$: Pure radial SRP ($A_1 > 0$ log-uniform on $[10^{-13}, 10^{-5}]\,\text{au/d}^2$, $A_2 = 0$, $A_3 = 0$).
  2. $M_{\text{SRP,sail}}$: Tilted/anisotropic sail ($A_1 > 0$, $(A_2, A_3) \sim \mathcal{N}(\mathbf{0}, (\sigma_{\text{sail}} A_1)^2 I)$ with $\sigma_{\text{sail}} = 0.15$, truncated/consistent with $|A_{2,3}| \le 0.5 A_1$).
  3. $M_{\text{outgas}}$: Rotating volatile outgassing comet ($A_1 \in [-10^{-5}, 10^{-5}]$ allowing negative $A_1$ with 85% weight on $A_1 > 0$ and 15% on $A_1 < 0$, and transverse/normal scatter $(A_2, A_3) \sim \mathcal{N}(\mathbf{0}, (\sigma_{\text{out}} |A_1|)^2 I)$ with $\sigma_{\text{out}} = 0.30$).
- Outputs:
  - $\log_{10}\mathrm{BF}_{\text{SRP,rad / outgas}}$, $\log_{10}\mathrm{BF}_{\text{SRP,sail / outgas}}$,
  - Pure-radial goodness-of-fit $\chi^2_{\text{rad}} = \min_{A_1 > 0} (\hat{\mathbf{a}} - A_1 \mathbf{e}_1)^T \Sigma_A^{-1} (\hat{\mathbf{a}} - A_1 \mathbf{e}_1)$ and $p_{\text{rad}}$,
  - **Arc radial-law distinguishability:** Along the Keplerian/hyperbolic trajectory $r(t)$ over `[first_obs, last_obs]`, computes the weighted cosine-similarity collinearity $R^2(g_{\mathrm{H_2O}}, r^{-2})$, $R^2(g_{\mathrm{CO_2}}, r^{-2})$, $R^2(g_{\mathrm{CO}}, r^{-2})$ and the ratio of $A_1$ bias if fit with the wrong law.

### Model B: Population-Level Hierarchical Regression & Robust Mahalanobis Outlier Rank
- Models $\log_{10} |A_{1,\text{eff}}|$ across the $e \ge 0.99$ non-grav population (and separately across all non-grav comets) as a function of perihelion $\log_{10} q$, brightness proxy $M_{\text{mag}}$, and activity flag $I_{\text{active}}$ (coma `M1` present vs nucleus-only `H`/`M2`):
  $$\log_{10} |A_{1,\text{eff},i}| = \beta_0 + \beta_q \log_{10} q_i + \beta_M M_{\text{mag},i} + \beta_{\text{act}} I_{\text{active},i} + \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, \sigma_{\text{int}}^2 + \sigma_{\log A_1, i}^2)$$
- Because inactive bodies have `H` while active comets have `M1` (total) and occasionally `M2` (nuclear), we run **two pre-registered magnitude specifications**:
  - **B1 (Primary, unified brightness):** $M_{\text{mag}} = H$ if available else $M_2$ if available else $M_1$, with explicit activity indicator $I_{\text{active}}$ and interaction sensitivity check.
  - **B2 (Pure orbital-dynamic, magnitude-free):** Regression on $(\log_{10} q, \log_{10} \text{arc}, \log_{10}(r_{\text{med}}))$ without magnitudes to eliminate $H$ vs $M_1$ heterogeneity.
- Outlier statistics computed **leave-one-out (LOO)** using robust Huber-IRLS + REML intrinsic scatter $\sigma_{\text{int}}$:
  - LOO standardized residual $z_{\text{LOO}}$,
  - Robust Mahalanobis distance $D_M$ in joint feature space $(\log_{10}|A_{1,\text{eff}}|, \log_{10} q, \log_{10}(\sqrt{A_2^2 + A_3^2}/|A_1| + 10^{-3}))$ using Iterative Reweighted MCD / Huber covariance,
  - Empirical percentile rank and Benjamini-Hochberg FDR-adjusted $q$-value across the $e \ge 0.99$ sample.

### Model C: Physical Area-to-Mass ($A/m$) & Volatile Mass-Loss-Budget Feasibility Bound
- Independent purely physical inversion (no population fitting):
  1. **SRP Area-to-Mass Ratio:**
     $$\left(\frac{A}{m}\right)_{\text{SRP}} = \frac{|A_{1,\text{eff}}| \cdot 20.0400096}{P_{\text{rad}}(1\,\text{au}) \cdot (1 + \eta)}$$
     evaluated at nominal $(1+\eta) = 1.1$ (low-albedo body) and sail bound $(1+\eta) = 1.8$.
  2. **Implied Equivalent Slab Thickness:** $h_{\text{eff}} = \frac{1}{\rho (A/m)_{\text{SRP}}}$ for $\rho = 500\,\text{kg/m}^3$ (porous comet) and $\rho = 2000\,\text{kg/m}^3$ (silicate rock).
  3. **Photometric Radius & Density Anomaly Ratio:** From nuclear magnitude ($H$ or $M_2$), $R(p_V) = \frac{664.5\,\text{km}}{\sqrt{p_V}} 10^{-0.2 H}$ swept over $p_V \in [0.02, 0.50]$ (nominal $p_V = 0.04$ for comets, $0.10$ for inactive bodies). Computes $\mathcal{R}_{\text{SRP}} = (A/m)_{\text{SRP}} / (3 / (4\rho R))$.
  4. **Volatile Sublimation Mass-Loss Feasibility:** For $\mathrm{H_2O}$, $\mathrm{CO_2}$, $\mathrm{CO}$, $\mathrm{N_2}$, and $\mathrm{H_2}$:
     - Required mass-loss rate at $1\,\text{au}$: $\dot{M}_{\text{req}} = m |a(1\,\text{au})| / (\zeta v_{\text{th}})$ with $\zeta = 0.5$ and species thermal speed $v_{\text{th}} = \sqrt{8 k_B T_{\text{sub}} / (\pi \mu m_p)}$.
     - Energy-limited ceiling: $\dot{M}_{\max} = \pi R^2 (1 - A_B) S_0 / L_s$.
     - Feasibility ratio $\mathcal{F}_{\text{sub}} = \dot{M}_{\text{req}} / \dot{M}_{\max}$ ($\mathcal{F}_{\text{sub}} > 1$ violates solar energy balance for a spherical body of radius $R$ and density $\rho$) and arc-integrated fractional mass loss $\Delta M / M$.

---

## 4. Pre-Unblinding Control Swarm & Pass Gates

Executed on a 4-worker local compute node BEFORE touching or scoring real $e \ge 0.99$ objects:
- **2,500 Synthetic SRP-Sail / Anomalous-Thrust Injections** (pure radial SRP + tilted sail, $A/m \in [0.05, 5.0]\,\text{m}^2/\text{kg}$, realistic hyperbolic orbits and JPL covariance structures).
- **2,500 Outgassing-Comet & Covariance-Scrambled Null Controls** (Marsden $\mathrm{H_2O}$/$\mathrm{CO_2}$ outgassing comets with realistic $A_2/A_1, A_3/A_1$ scatter + covariance-scrambled nulls).

**Mandatory Pass Gates (must ALL pass before unblinding):**
1. **Gate A-Inj:** Model A assigns $\log_{10}\mathrm{BF}_{\text{SRP,rad/outgas}} > 0$ (or $p_{\text{rad}} > 0.05$) to $\ge 85\%$ of high-SNR ($A_1/\sigma_{A_1} \ge 5$) pure-radial SRP injections.
2. **Gate A-Null:** Model A false-positive rate for strong SRP preference ($\log_{10}\mathrm{BF}_{\text{SRP,rad/outgas}} > 1.5$ and $A_1/\sigma_{A_1} \ge 5$) on outgassing comet nulls is $\le 5\%$.
3. **Gate B-Inj:** Model B flags $\ge 90\%$ of high-$A/m$ ($A/m \ge 0.5\,\text{m}^2/\text{kg}$, $H \ge 20$) anomalous-thrust injections above the 95th percentile of the LOO residual / Mahalanobis distribution.
4. **Gate B-Null:** Model B empirical FPR at nominal $\alpha = 0.05$ on outgassing nulls lies within $[0.02, 0.08]$ (no severe anti-conservative inflation).
5. **Gate C-Cal:** Model C recovers true injected $(A/m)_{\text{SRP}}$ within $1\sigma$ in $\ge 95\%$ of injections and flags $\ge 95\%$ of thin-sail ($h_{\text{eff}} < 5\,\text{mm}$) injections.
6. **Gate C-Null:** Model C explicitly quantifies the small-comet outgassing false-positive rate when outgassing is naively interpreted as SRP (documented as a known physical degeneracy, not hidden).

---

## 5. Blinding & Reproducibility Rules

- `FREEZE.md` is committed to git before any `e >= 0.99` query is executed.
- Every bug discovered during implementation or testing becomes a permanent `pytest` regression test in `tests/`.
- `ASSUMPTIONS.md` proves or counterexamples every key implicit assumption (Marsden $g(r)$ vs $r^{-2}$ collinearity over short arcs, nucleus-albedo $H$-to-radius uncertainty, hidden $\mathrm{CO}/\mathrm{H_2}$ outgassing without optical coma).
- `GRIEF.md` attacks the final result as the harshest referee.
- A clean fresh-clone rerun verifies bit-for-bit / numerical reproducibility.
