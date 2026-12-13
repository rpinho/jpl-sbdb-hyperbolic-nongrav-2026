"""Unblinded JPL SBDB hyperbolic & near-parabolic non-gravitational acceleration audit.

Enforces pre-unblinding gate check (results/control_swarm.json must have all_gates_passed == True)
before fetching and scoring real e >= 0.99 and interstellar objects.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.models import (
    model_a_bayesian_srp_vs_outgas,
    model_b_population_regression,
    model_c_physical_bounds,
)
from src.orbit import profile_collinearity
from src.sbdb import (
    COMET_CLASSES,
    fetch_all_public_catalogs,
    parse_object_record,
    query_rows_to_dicts,
)


def _is_interstellar_candidate(rec: Dict[str, Any]) -> bool:
    """Identify strongly hyperbolic (e >= 1.05) or I-designated interstellar objects."""
    e = rec.get("e") or 0.0
    pdes = (rec.get("pdes") or "").strip().upper()
    name = (rec.get("full_name") or "").strip().upper()
    if e >= 1.05:
        return True
    if pdes.endswith("I") and pdes[:-1].isdigit():
        return True
    if any(tok in name for tok in ("1I/", "2I/", "3I/", "OUMUAMUA", "BORISOV")):
        return True
    return False


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats for strict JSON serialization."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def run_unblinded_audit(
    data_dir: Path,
    results_dir: Path,
    control_path: Path,
    force_fetch: bool = False,
) -> Dict[str, Any]:
    """Execute the frozen unblinded audit across Models A, B1, B2, and C."""
    if not control_path.exists():
        raise RuntimeError(f"Pre-unblinding control swarm output missing: {control_path}")
    ctrl = json.loads(control_path.read_text())
    if not ctrl.get("all_gates_passed"):
        raise RuntimeError(f"Refusing to unblind: control swarm gates failed: {ctrl.get('gates')}")

    fetched = fetch_all_public_catalogs(data_dir=data_dir, max_workers=4, force=force_fetch)
    q1_rows = query_rows_to_dicts(fetched["q1"])
    q2_rows = query_rows_to_dicts(fetched["q2"])
    q3_rows = query_rows_to_dicts(fetched["q3"])
    q4_details = fetched["q4"]

    # Parse all e >= 0.99 objects with defined non-gravs
    records_099: List[Dict[str, Any]] = []
    for row in q1_rows:
        spk = str(row["spkid"])
        rec = parse_object_record(row, detail=q4_details.get(spk))
        records_099.append(rec)

    # Census of all e > 1.0 objects (with or without non-gravs)
    q2_e_gt_1_count = len(q2_rows)
    q2_strongly_hyp = [
        {
            "spkid": str(r["spkid"]),
            "full_name": str(r.get("full_name", "")).strip(),
            "pdes": str(r.get("pdes", "")).strip(),
            "class": str(r.get("class", "")).strip(),
            "e": float(r["e"]),
            "q": float(r["q"]) if r.get("q") is not None else None,
            "has_nongrav": any(r.get(k) is not None for k in ("A1", "A2", "A3")),
        }
        for r in q2_rows
        if r.get("e") is not None and float(r["e"]) >= 1.05
    ]

    # Model A + Arc Collinearity + Model C per object in e >= 0.99
    model_a_by_id: Dict[str, Dict[str, Any]] = {}
    collin_by_id: Dict[str, Dict[str, Any]] = {}
    model_c_by_id: Dict[str, Dict[str, Any]] = {}

    for rec in records_099:
        sid = rec["id"]
        # Model A
        if rec["cov_mat"] is not None and "A1" in rec["cov_labels"]:
            a_vec = [rec[lbl] for lbl in rec["cov_labels"]]
            model_a_by_id[sid] = model_a_bayesian_srp_vs_outgas(
                a_vec=a_vec,
                cov_mat=rec["cov_mat"],
                labels=rec["cov_labels"],
            )
        # Arc radial-law collinearity
        if rec["r_samples"] is not None and len(rec["r_samples"]) >= 5:
            collin_by_id[sid] = {
                "H2O_vs_SRP": profile_collinearity(rec["r_samples"], "H2O", "SRP"),
                "CO2_vs_SRP": profile_collinearity(rec["r_samples"], "CO2", "SRP"),
                "CO_vs_SRP": profile_collinearity(rec["r_samples"], "CO", "SRP"),
            }
        # Model C
        if rec["a1_eff"] is not None:
            model_c_by_id[sid] = model_c_physical_bounds(
                a1_eff=rec["a1_eff"],
                sigma_a1_eff=rec["sigma_a1_eff"] if rec["sigma_a1_eff"] is not None else 0.0,
                h_nuc=rec["h_nuc"],
                diameter_km=rec["diameter_km"],
                r_samples_au=rec["r_samples"],
                arc_days=rec["data_arc"] if rec["data_arc"] is not None else 100.0,
                albedo_nominal=rec["albedo"] if rec["albedo"] is not None else (0.10 if not rec["is_active"] else 0.04),
            )

    # Model B1 (unified magnitude + activity) and B2 (magnitude-free) on e >= 0.99 sample
    model_b1_099 = model_b_population_regression(records_099, mode="B1")
    model_b2_099 = model_b_population_regression(records_099, mode="B2")
    b1_099_map = {r["id"]: r for r in model_b1_099["rows"]}
    b2_099_map = {r["id"]: r for r in model_b2_099["rows"]}

    # Cross-check Model B1 & B2 on ALL JPL non-grav comets (all eccentricities)
    records_all_comets: List[Dict[str, Any]] = []
    seen_ids = set()
    for rec in records_099:
        records_all_comets.append(rec)
        seen_ids.add(rec["id"])
    for row in q3_rows:
        spk = str(row["spkid"])
        if spk in seen_ids:
            continue
        cls = str(row.get("class", "")).strip()
        if cls in COMET_CLASSES:
            records_all_comets.append(parse_object_record(row, detail=None))
            seen_ids.add(spk)

    model_b1_all = model_b_population_regression(records_all_comets, mode="B1")
    model_b2_all = model_b_population_regression(records_all_comets, mode="B2")
    b1_all_map = {r["id"]: r for r in model_b1_all["rows"]}
    b2_all_map = {r["id"]: r for r in model_b2_all["rows"]}

    # Post-unblinding diagnostic sensitivity check: raw 1 au JPL |A1| (eliminating g_H2O(r_med) snowline collapse)
    records_raw_a1_099 = []
    for rec in records_099:
        if rec["A1"] is None:
            continue
        r_copy = dict(rec)
        r_copy["a1_eff"] = abs(rec["A1"])
        r_copy["sigma_a1_eff"] = abs(rec["A1_sigma"]) if rec["A1_sigma"] is not None else 0.0
        records_raw_a1_099.append(r_copy)
    diag_raw_b2_099 = model_b_population_regression(records_raw_a1_099, mode="B2")
    diag_raw_b2_map = {r["id"]: r for r in diag_raw_b2_099["rows"]}
    raw_a1_vals = np.array([r["a1_eff"] for r in records_raw_a1_099], dtype=float)

    # Assemble per-object combined summaries for e >= 0.99
    combined_099 = []
    for rec in records_099:
        sid = rec["id"]
        entry = {
            "spkid": sid,
            "full_name": rec["full_name"],
            "pdes": rec["pdes"],
            "class": rec["class"],
            "is_interstellar_candidate": _is_interstellar_candidate(rec),
            "e": rec["e"],
            "q": rec["q"],
            "r_min": rec["r_min"],
            "r_med": rec["r_med"],
            "r_max": rec["r_max"],
            "data_arc": rec["data_arc"],
            "n_obs_used": rec["n_obs_used"],
            "orbit_id": rec["orbit_id"],
            "soln_date": rec["soln_date"],
            "H": rec["H"],
            "M1": rec["M1"],
            "M2": rec["M2"],
            "is_active": rec["is_active"],
            "is_pure_r2_jpl": rec["is_pure_r2"],
            "law_params": rec["law_params"],
            "A1": rec["A1"],
            "A2": rec["A2"],
            "A3": rec["A3"],
            "A1_sigma": rec["A1_sigma"],
            "A2_sigma": rec["A2_sigma"],
            "A3_sigma": rec["A3_sigma"],
            "a1_eff": rec["a1_eff"],
            "sigma_a1_eff": rec["sigma_a1_eff"],
            "trans_ratio": rec["trans_ratio"],
            "model_a": model_a_by_id.get(sid),
            "collinearity": collin_by_id.get(sid),
            "model_b1_099": b1_099_map.get(sid),
            "model_b2_099": b2_099_map.get(sid),
            "model_b1_all_comets": b1_all_map.get(sid),
            "model_b2_all_comets": b2_all_map.get(sid),
            "diagnostic_raw_a1_b2_099": diag_raw_b2_map.get(sid),
            "raw_a1_pct_099": (
                100.0 * float(np.mean(raw_a1_vals <= abs(rec["A1"])))
                if rec["A1"] is not None
                else None
            ),
            "model_c": model_c_by_id.get(sid),
        }
        combined_099.append(entry)

    # Extract interstellar candidates and top-15 outliers by B2 LOO |z| and Mahalanobis
    interstellar_profiles = [x for x in combined_099 if x["is_interstellar_candidate"]]
    interstellar_profiles.sort(key=lambda x: -(x["e"] or 0.0))

    top_b2_z = sorted(
        [x for x in combined_099 if x["model_b2_099"] is not None],
        key=lambda x: -abs(x["model_b2_099"]["z_loo"]),
    )[:15]
    top_maha = sorted(
        [x for x in combined_099 if x["model_b2_099"] is not None],
        key=lambda x: -x["model_b2_099"]["d_maha_loo"],
    )[:15]
    top_bf_srp = sorted(
        [
            x
            for x in combined_099
            if x["model_a"] is not None and x["model_a"]["has_transverse"] and x["model_a"]["a1_snr"] >= 3.0
        ],
        key=lambda x: -x["model_a"]["log10_bf_rad_vs_out"],
    )[:15]

    # Population summary statistics
    a_vals = [x["model_a"] for x in combined_099 if x["model_a"] is not None]
    n_pure_r2 = sum(1 for x in combined_099 if x["is_pure_r2_jpl"])
    n_srp_pref = sum(
        1
        for m in a_vals
        if m["has_transverse"] and m["a1_snr"] >= 5.0 and m["log10_bf_rad_vs_out"] > 1.5
    )

    summary = {
        "manifest": fetched["manifest"],
        "census": {
            "n_e_ge_099_nongrav": len(records_099),
            "n_e_gt_1_all": q2_e_gt_1_count,
            "n_e_gt_1_nongrav": sum(1 for r in records_099 if (r["e"] or 0.0) > 1.0),
            "n_e_ge_105_all": len(q2_strongly_hyp),
            "strongly_hyperbolic_all": q2_strongly_hyp,
            "n_all_nongrav_catalog": len(q3_rows),
            "n_all_nongrav_comets_modeled": len(records_all_comets),
            "n_e_ge_099_jpl_pure_r2": n_pure_r2,
            "n_e_ge_099_model_a_evaluated": len(a_vals),
            "n_e_ge_099_strong_srp_bf_gt_1_5_snr5": n_srp_pref,
        },
        "model_b_fits": {
            "B1_e_ge_099": {
                "n_valid": model_b1_099["n_valid"],
                "beta_full": model_b1_099["beta_full"],
                "sigma_int_full": model_b1_099["sigma_int_full"],
            },
            "B2_e_ge_099": {
                "n_valid": model_b2_099["n_valid"],
                "beta_full": model_b2_099["beta_full"],
                "sigma_int_full": model_b2_099["sigma_int_full"],
            },
            "B1_all_comets": {
                "n_valid": model_b1_all["n_valid"],
                "beta_full": model_b1_all["beta_full"],
                "sigma_int_full": model_b1_all["sigma_int_full"],
            },
            "B2_all_comets": {
                "n_valid": model_b2_all["n_valid"],
                "beta_full": model_b2_all["beta_full"],
                "sigma_int_full": model_b2_all["sigma_int_full"],
            },
        },
        "interstellar_profiles": interstellar_profiles,
        "top_15_b2_loo_z": [
            {
                "full_name": x["full_name"],
                "e": x["e"],
                "q": x["q"],
                "is_active": x["is_active"],
                "a1_eff": x["a1_eff"],
                "z_loo_b2": x["model_b2_099"]["z_loo"],
                "q_fdr_b2": x["model_b2_099"]["q_fdr_loo"],
                "pct_abs_z_b2": x["model_b2_099"]["pct_abs_z"],
                "d_maha_b2": x["model_b2_099"]["d_maha_loo"],
                "am_srp_nom": x["model_c"]["am_srp_nominal_m2_kg"] if x["model_c"] else None,
            }
            for x in top_b2_z
        ],
        "top_15_mahalanobis": [
            {
                "full_name": x["full_name"],
                "e": x["e"],
                "q": x["q"],
                "is_active": x["is_active"],
                "a1_eff": x["a1_eff"],
                "trans_ratio": x["trans_ratio"],
                "d_maha_b2": x["model_b2_099"]["d_maha_loo"],
                "q_fdr_maha": x["model_b2_099"]["q_fdr_maha"],
                "pct_maha": x["model_b2_099"]["pct_maha"],
            }
            for x in top_maha
        ],
        "top_15_model_a_srp_bf": [
            {
                "full_name": x["full_name"],
                "e": x["e"],
                "q": x["q"],
                "is_active": x["is_active"],
                "a1_snr": x["model_a"]["a1_snr"],
                "trans_ratio": x["model_a"]["trans_ratio"],
                "log10_bf_rad_vs_out": x["model_a"]["log10_bf_rad_vs_out"],
                "p_rad": x["model_a"]["p_rad"],
                "am_srp_nom": x["model_c"]["am_srp_nominal_m2_kg"] if x["model_c"] else None,
            }
            for x in top_bf_srp
        ],
        "all_e_ge_099": combined_099,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "unblinded_audit.json"
    out_path.write_text(json.dumps(_sanitize_for_json(summary), indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unblinded JPL SBDB hyperbolic non-grav audit.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--control-path", type=Path, default=Path("results/control_swarm.json"))
    parser.add_argument("--force-fetch", action="store_true")
    args = parser.parse_args()

    res = run_unblinded_audit(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        control_path=args.control_path,
        force_fetch=args.force_fetch,
    )
    print(json.dumps(_sanitize_for_json({k: v for k, v in res.items() if k != "all_e_ge_099"}), indent=2))


if __name__ == "__main__":
    main()
