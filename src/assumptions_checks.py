"""Numerical proofs and counterexamples for ASSUMPTIONS.md (pure physics, no real target data)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np

from src.models import model_c_physical_bounds, photometric_radius_m
from src.orbit import profile_collinearity


def run_assumptions_checks() -> Dict[str, Any]:
    """Compute exact numerical proofs/counterexamples for the core physical assumptions."""
    # 1. Marsden g(r) vs r^-2 collinearity across heliocentric arcs
    arcs = [
        ("short_inner_1.1_1.6au", np.linspace(1.1, 1.6, 80)),
        ("medium_inner_1.1_2.2au", np.linspace(1.1, 2.2, 80)),
        ("snowline_1.0_3.0au", np.linspace(1.0, 3.0, 80)),
        ("wide_0.8_4.5au", np.linspace(0.8, 4.5, 100)),
        ("outer_2.0_5.0au", np.linspace(2.0, 5.0, 100)),
    ]
    collinearity_table = {}
    for name, r_grid in arcs:
        entry = {}
        for law in ["H2O", "CO2", "CO"]:
            c = profile_collinearity(r_grid, law, "SRP")
            snr_3sig = 3.0 / c["frac_resid_rms"] if c["frac_resid_rms"] > 1e-12 else float("inf")
            entry[f"{law}_vs_SRP"] = {
                "r2": round(c["r2"], 6),
                "frac_resid_rms": round(c["frac_resid_rms"], 6),
                "min_snr_for_3sigma_separation": round(snr_3sig, 1) if math.isfinite(snr_3sig) else None,
                "amp_ratio": round(c["amp_ratio"], 4),
            }
        collinearity_table[name] = entry

    # 2. Albedo H-to-radius & density sensitivity for H = 22.4
    h_ref = 22.4
    albedos = [0.02, 0.04, 0.10, 0.20, 0.50]
    albedo_sweep = {}
    for pv in albedos:
        r_m = photometric_radius_m(h_ref, pv)
        albedo_sweep[f"pv_{pv}"] = {
            "radius_m": round(r_m, 2),
            "mass_rho500_kg": round((4.0 / 3.0) * math.pi * (r_m ** 3) * 500.0, 1),
            "am_sphere_rho500_m2_kg": round(3.0 / (4.0 * 500.0 * r_m), 6),
        }
    r_ratio = photometric_radius_m(h_ref, 0.02) / photometric_radius_m(h_ref, 0.50)
    mass_ratio = r_ratio ** 3

    # 3. Hidden dust-free volatile outgassing feasibility for a benchmark small body
    # Benchmark: H = 22.4, A1 = 2.5e-7 au/d^2 (~5e-6 m/s^2 at 1 au), arc = 80 days over [1.1, 2.5] au
    r_arc = np.linspace(1.1, 2.5, 51)
    bench_low_albedo = model_c_physical_bounds(
        a1_eff=2.5e-7,
        sigma_a1_eff=1.0e-8,
        h_nuc=22.4,
        r_samples_au=r_arc,
        arc_days=80.0,
        rho_nominal=500.0,
        albedo_nominal=0.10,
    )
    bench_high_albedo = model_c_physical_bounds(
        a1_eff=2.5e-7,
        sigma_a1_eff=1.0e-8,
        h_nuc=22.4,
        r_samples_au=r_arc,
        arc_days=80.0,
        rho_nominal=500.0,
        albedo_nominal=0.50,
    )

    return {
        "collinearity_table": collinearity_table,
        "albedo_uncertainty": {
            "h_ref": h_ref,
            "pv_002_to_050_radius_factor": round(r_ratio, 4),
            "pv_002_to_050_mass_factor": round(mass_ratio, 4),
            "sweep": albedo_sweep,
        },
        "hidden_volatile_benchmark": {
            "pv_010": bench_low_albedo,
            "pv_050": bench_high_albedo,
        },
    }


if __name__ == "__main__":
    res = run_assumptions_checks()
    Path("results").mkdir(exist_ok=True)
    Path("results/assumptions_checks.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
