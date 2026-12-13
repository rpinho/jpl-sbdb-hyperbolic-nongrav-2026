"""Additional unit tests for SBDB parsing, pre-unblinding gate enforcement, and assumptions checks."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.assumptions_checks import run_assumptions_checks
from src.audit import run_unblinded_audit
from src.sbdb import extract_nongrav_cov_submatrix, parse_object_record


def test_parse_object_record_with_covariance_and_srp_law():
    """Verify JPL sbdb.api covariance submatrix extraction and pure r^-2 standardization."""
    row = {
        "spkid": "9999999",
        "full_name": "Synthetic Test Object",
        "pdes": "TEST1",
        "class": "HYP",
        "e": "1.2",
        "q": "0.5",
        "tp": "2458000.5",
        "first_obs": "2017-10-01",
        "last_obs": "2017-12-01",
        "data_arc": "61",
        "H": "22.0",
        "M1": None,
        "M2": None,
        "A1": "2.5e-7",
        "A2": "1.0e-9",
        "A3": "-5.0e-10",
        "A1_sigma": "1.0e-8",
        "A2_sigma": "2.0e-9",
        "A3_sigma": "2.0e-9",
    }
    detail = {
        "orbit": {
            "orbit_id": "JPL 1",
            "soln_date": "2020-01-01",
            "model_pars": [
                {"name": "A1", "value": "2.5e-7", "sigma": "1.0e-8"},
                {"name": "A2", "value": "1.0e-9", "sigma": "2.0e-9"},
                {"name": "A3", "value": "-5.0e-10", "sigma": "2.0e-9"},
                {"name": "ALN", "value": "1."},
                {"name": "NK", "value": "0."},
                {"name": "NM", "value": "2."},
                {"name": "R0", "value": "1."},
            ],
            "covariance": {
                "labels": ["e", "q", "A1", "A2", "A3"],
                "data": [
                    [1e-6, 0, 0, 0, 0],
                    [0, 1e-6, 0, 0, 0],
                    [0, 0, 1e-16, 1e-17, 0],
                    [0, 0, 1e-17, 4e-18, 0],
                    [0, 0, 0, 0, 4e-18],
                ],
            },
        },
        "phys_par": [],
    }
    labels, cov, vals, sigs = extract_nongrav_cov_submatrix(detail)
    assert labels == ["A1", "A2", "A3"]
    assert cov.shape == (3, 3)
    assert math.isclose(cov[0, 1], 1e-17, rel_tol=1e-12)

    rec = parse_object_record(row, detail)
    assert rec["is_pure_r2"] is True
    assert rec["is_active"] is False
    assert math.isclose(rec["a1_eff"], 2.5e-7, rel_tol=1e-12)
    assert rec["r_med"] > 0.5


def test_audit_refuses_to_unblind_without_passing_control_gates(tmp_path: Path):
    """Hard gate regression test: audit.py must refuse to unblind if control swarm failed."""
    bad_ctrl = tmp_path / "control_swarm.json"
    bad_ctrl.write_text(json.dumps({"all_gates_passed": False, "gates": {"Gate_A_Inj_pass": False}}))
    with pytest.raises(RuntimeError, match="Refusing to unblind"):
        run_unblinded_audit(
            data_dir=tmp_path / "data",
            results_dir=tmp_path / "results",
            control_path=bad_ctrl,
        )


def test_assumptions_checks_numeric_invariants():
    """Verify exact numerical proofs in ASSUMPTIONS.md."""
    res = run_assumptions_checks()
    assert res["albedo_uncertainty"]["pv_002_to_050_radius_factor"] == 5.0
    assert res["albedo_uncertainty"]["pv_002_to_050_mass_factor"] == 125.0
    assert res["collinearity_table"]["short_inner_1.1_1.6au"]["CO_vs_SRP"]["r2"] > 0.999
    assert res["collinearity_table"]["outer_2.0_5.0au"]["H2O_vs_SRP"]["r2"] < 0.65
