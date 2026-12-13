# ASSUMPTIONS.md — Explicit Audit of Implicit Assumptions (Proofs & Counterexamples)

Every implicit physical and statistical assumption in this audit is listed below, together with either a mathematical/numerical proof or a concrete numerical counterexample (reproducible via `PYTHONPATH=. .venv/bin/python -m src.assumptions_checks`).

---

## Assumption 1: "A pure $r^{-2}$ radial fit distinguishes Solar Radiation Pressure (SRP) from volatile outgassing."

**Verdict: FALSE (DISPROVEN BY COUNTEREXAMPLE for short arcs and hypervolatiles; TRUE ONLY for $\mathrm{H_2O}$ over arcs spanning $r > 2.8\,\text{au}$).**

### Mathematical Proof & Numerical Counterexample
Let $g_a(r)$ and $g_b(r)$ be two radial laws evaluated along an observed heliocentric trajectory $r_1, \dots, r_N$. Under least-squares projection, the uncentered collinearity is:
$$R^2(g_a, g_b) = \frac{\langle g_a, g_b \rangle^2}{\langle g_a, g_a \rangle \langle g_b, g_b \rangle}, \qquad \text{RMS}_{\text{rel}} = \sqrt{1 - R^2}$$
Distinguishing $g_a$ from $g_b$ at $3\sigma$ requires an acceleration detection SNR of at least $\text{SNR}_{3\sigma} \approx 3 / \sqrt{1 - R^2}$.

From `src/assumptions_checks.py`:

| Observed Arc $[r_{\min}, r_{\max}]$ | $R^2(\mathrm{H_2O}, r^{-2})$ | $\text{SNR}_{3\sigma}(\mathrm{H_2O})$ | $R^2(\mathrm{CO_2}, r^{-2})$ | $\text{SNR}_{3\sigma}(\mathrm{CO_2})$ | $R^2(\mathrm{CO}, r^{-2})$ | $\text{SNR}_{3\sigma}(\mathrm{CO})$ |
|---|---:|---:|---:|---:|---:|---:|
| `[1.1, 1.6]` au (short inner) | `0.995248` | `43.5` | `0.999710` | `176.3` | `0.999748` | `188.9` |
| `[1.1, 2.2]` au (medium inner) | `0.961872` | `15.4` | `0.998997` | `94.7` | `0.999262` | `110.4` |
| `[1.0, 3.0]` au (snowline) | `0.928423` | `11.2` | `0.997650` | `61.9` | `0.998613` | `80.5` |
| `[0.8, 4.5]` au (wide) | `0.948241` | `13.2` | `0.995582` | `45.1` | `0.997998` | `67.0` |
| `[2.0, 5.0]` au (outer) | `0.558575` | `4.5` | `0.964819` | `16.0` | `0.998764` | `85.3` |

**Consequence:**
1. Over a short inner-system arc (`1.1–1.6 au`), even $\mathrm{H_2O}$ outgassing is $99.52\%$ collinear with $r^{-2}$ ($\text{SNR} \ge 43.5$ needed).
2. Hypervolatiles ($\mathrm{CO_2}, \mathrm{CO}, \mathrm{N_2}, \mathrm{H_2}$) remain $99.6\%\text{–}99.97\%$ collinear with $r^{-2}$ even across wide arcs (`0.8–4.5 au`), requiring $\text{SNR} \ge 45\text{–}189$. Therefore, **an $r^{-2}$ radial profile alone is NEVER sufficient proof of SRP**.

---

## Assumption 2: "Absolute magnitude $H$ tightly constrains object radius, mass, and spherical $(A/m)$."

**Verdict: FALSE (Uncertain by $5\times$ in radius, $125\times$ in mass, and up to $\sim 100\times$ in $(A/m)_{\text{sphere}}$ when albedo and density are unknown).**

### Mathematical Proof
From $D = \frac{1329\,\text{km}}{\sqrt{p_V}} 10^{-0.2 H}$:
$$R \propto p_V^{-1/2}, \qquad M = \frac{4}{3}\pi \rho R^3 \propto \rho \, p_V^{-3/2}, \qquad \left(\frac{A}{m}\right)_{\text{sphere}} = \frac{3}{4\rho R} \propto \rho^{-1} p_V^{1/2}$$
For a benchmark $H = 22.4$ body (`src/assumptions_checks.py`):
- $p_V = 0.02 \implies R = 155.59\,\text{m}$, $M(\rho=500) = 7.89 \times 10^9\,\text{kg}$, $(A/m)_{\text{sphere}} = 1.0 \times 10^{-5}\,\text{m}^2/\text{kg}$.
- $p_V = 0.10 \implies R = 69.58\,\text{m}$, $M(\rho=500) = 7.06 \times 10^8\,\text{kg}$, $(A/m)_{\text{sphere}} = 2.2 \times 10^{-5}\,\text{m}^2/\text{kg}$.
- $p_V = 0.50 \implies R = 31.12\,\text{m}$, $M(\rho=500) = 6.31 \times 10^7\,\text{kg}$, $(A/m)_{\text{sphere}} = 4.8 \times 10^{-5}\,\text{m}^2/\text{kg}$.

Sweeping $p_V \in [0.02, 0.50]$ changes radius by exactly $5.0\times$ and mass by exactly $125.0\times$. Combined with bulk density $\rho \in [200, 3000]\,\text{kg/m}^3$ ($15\times$), $(A/m)_{\text{sphere}}$ spans a factor of $75\times$.
**However:** For an object requiring $(A/m)_{\text{SRP}} \sim 1.0\,\text{m}^2/\text{kg}$, the SRP density anomaly ratio is still $2.08 \times 10^4$ even at $p_V = 0.50$ ($\rho = 500\,\text{kg/m}^3$), which cannot be explained by albedo uncertainty alone without ultra-low bulk density ($\rho \lesssim 0.02\,\text{kg/m}^3$, fractal aggregate) or millimeter-thin sheet geometry.

---

## Assumption 3: "Absence of an optical dust coma rules out volatile outgassing."

**Verdict: FALSE (Concrete Counterexample via dust-free hypervolatile $\mathrm{CO}, \mathrm{N_2}, \mathrm{H_2}$ sublimation).**

### Numerical Counterexample
For a benchmark $H = 22.4$ body with $A_{1,\text{eff}} = 2.5 \times 10^{-7}\,\text{au/d}^2$ ($5.01 \times 10^{-6}\,\text{m/s}^2$ at $1\,\text{au}$) over an 80-day arc from $1.1$ to $2.5\,\text{au}$ ($\rho = 500\,\text{kg/m}^3$, $\zeta = 0.5$):

| Species | $L_s$ [J/kg] | $v_{\text{th}}$ [m/s] | $\mathcal{F}_{\text{sub}} = \dot{M}_{\text{req}}/\dot{M}_{\max}$ ($p_V=0.10$) | $\mathcal{F}_{\text{sub}}$ ($p_V=0.50$) | Arc $\Delta M / M$ |
|---|---:|---:|---:|---:|---:|
| $\mathrm{H_2O}$ | $2.83 \times 10^6$ | `477.0` | `2.11` (exceeds solar budget) | `1.12` (marginal/exceeds) | `5.3%` |
| $\mathrm{CO_2}$ | $5.90 \times 10^5$ | `201.5` | `1.04` (marginal) | `0.55` (feasible) | `12.6%` |
| $\mathrm{CO}$ | $2.80 \times 10^5$ | `150.0` | `0.66` (feasible) | `0.35` (feasible) | `16.9%` |
| $\mathrm{N_2}$ | $2.40 \times 10^5$ | `137.0` | `0.62` (feasible) | `0.33` (feasible) | `18.5%` |
| $\mathrm{H_2}$ | $4.50 \times 10^5$ | `250.1` | `0.64` (feasible) | `0.34` (feasible) | `10.1%` |

**Consequence:** While $\mathrm{H_2O}$ struggles against the solar energy budget for a dark $R \sim 70\,\text{m}$ sphere (unless elongated/porous), pure dust-free sublimation of $\mathrm{CO}$, $\mathrm{N_2}$, or $\mathrm{H_2}$ (or $\mathrm{CO_2}$ at higher albedo) is energetically feasible ($\mathcal{F}_{\text{sub}} \approx 0.33\text{–}0.66$), loses only $10\%\text{–}19\%$ of total mass over the arc, produces an $r^{-2}$-like radial profile, and emits no optical dust coma if depleted in micron-sized refractory grains (though $\mathrm{CO}$/$\mathrm{CO_2}$ can be constrained independently by infrared space telescopes such as Spitzer, whereas $\mathrm{N_2}$ and $\mathrm{H_2}$ have no dipole IR transitions).

---

## Assumption 4: "JPL SBDB covariance matrices capture all systematic astrometric and modeling uncertainties."

**Verdict: FALSE (Underestimates systematic error when non-grav parameters are fixed vs free, or when center-of-light / center-of-mass coma offsets exist).**

- Active comets suffer photocenter bias (the center of light is shifted sunward relative to the nucleus center of mass), which can mimic radial $A_1 > 0$ even without true net thrust.
- When JPL fixes $A_2 = 0$ or $A_3 = 0$ (e.g., 1-parameter `A1`-only fit), `Model A` has `dof = 0` and **cannot** test transverse/normal suppression — our code explicitly flags `has_transverse = False` and excludes 1D fits from the strong-SRP Bayes factor leaderboard.

---

## Assumption 5: "Cometary total magnitude `M1` and nuclear magnitude `H` / `M2` are directly comparable in population regression."

**Verdict: FALSE (Coma brightening makes `M1` typically $4\text{–}10$ mag brighter than `M2`/`H`).**

- **Mitigation enforced in code:** `Model B` runs BOTH `B1` (with explicit `is_active` indicator separating `M1`-active comets from `H`-only inactive bodies) AND `B2` (completely magnitude-free, using only orbital/arc variables $\log_{10} q, \log_{10}\text{arc}, \log_{10} r_{\text{med}}$). Any outlier claim must be checked for consistency across both `B1` and `B2`.
