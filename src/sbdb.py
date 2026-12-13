"""Public NASA/JPL Small-Body Database (SBDB) API fetcher and parser."""

from __future__ import annotations

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import numpy as np
import requests

from src.orbit import (
    date_str_to_jd,
    effective_a1_r2,
    extract_jpl_law_params,
    is_pure_r_minus_2,
    sample_arc_distances,
)

SBDB_QUERY_URL = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
SBDB_OBJECT_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"

QUERY_FIELDS = (
    "spkid,full_name,pdes,class,e,q,H,M1,M2,K1,K2,diameter,albedo,"
    "A1,A2,A3,A1_sigma,A2_sigma,A3_sigma,DT,DT_sigma,"
    "data_arc,n_obs_used,rms,condition_code,first_obs,last_obs,tp"
)

COMET_CLASSES = {"HYP", "PAR", "COM", "JFc", "JFC", "HTC", "ETc", "CTc"}


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def _get_json_with_retry(url: str, params: Dict[str, Any], max_retries: int = 4, timeout: float = 30.0) -> Dict[str, Any]:
    """HTTP GET with exponential backoff for transient JPL SBDB API errors."""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (2 ** attempt))
                continue
            resp.raise_for_status()
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError(f"Failed to fetch {url} with params={params}: {last_err}")


def fetch_sbdb_query(sb_cdata: Dict[str, Any], fields: str = QUERY_FIELDS) -> Dict[str, Any]:
    """Execute a JPL sbdb_query.api query and return raw JSON."""
    params = {
        "fields": fields,
        "sb-cdata": json.dumps(sb_cdata, separators=(",", ":")),
    }
    return _get_json_with_retry(SBDB_QUERY_URL, params=params, timeout=60.0)


def fetch_sbdb_object_detail(spkid: str) -> Dict[str, Any]:
    """Fetch full per-object detail (covariance matrix, model_pars, phys_par) from sbdb.api."""
    params = {"sstr": str(spkid), "cov": "mat", "phys-par": "1"}
    return _get_json_with_retry(SBDB_OBJECT_URL, params=params, timeout=30.0)


def query_rows_to_dicts(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert sbdb_query.api {fields, data} payload into a list of dicts."""
    fields = payload.get("fields", [])
    rows = payload.get("data", [])
    return [dict(zip(fields, row)) for row in rows]


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_all_public_catalogs(data_dir: Path, max_workers: int = 4, force: bool = False) -> Dict[str, Any]:
    """Fetch Queries 1-4 from public JPL SBDB and cache in data_dir with SHA256 manifest."""
    data_dir.mkdir(parents=True, exist_ok=True)
    q1_path = data_dir / "q1_e_ge_099_nongrav.json"
    q2_path = data_dir / "q2_e_gt_1_all.json"
    q3_path = data_dir / "q3_all_nongrav.json"
    q4_path = data_dir / "q4_e_ge_099_details.json"

    if force or not q1_path.exists():
        q1 = fetch_sbdb_query({"and": ["e|GE|0.99", {"or": ["A1|DF", "A2|DF", "A3|DF"]}]})
        q1_path.write_text(json.dumps(q1))
    else:
        q1 = json.loads(q1_path.read_text())

    if force or not q2_path.exists():
        q2 = fetch_sbdb_query({"and": ["e|GT|1.0"]})
        q2_path.write_text(json.dumps(q2))
    else:
        q2 = json.loads(q2_path.read_text())

    if force or not q3_path.exists():
        q3 = fetch_sbdb_query({"or": ["A1|DF", "A2|DF", "A3|DF"]})
        q3_path.write_text(json.dumps(q3))
    else:
        q3 = json.loads(q3_path.read_text())

    q1_rows = query_rows_to_dicts(q1)
    spkids = [str(r["spkid"]) for r in q1_rows]

    if force or not q4_path.exists():
        details: Dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for spk, payload in zip(spkids, ex.map(fetch_sbdb_object_detail, spkids)):
                details[spk] = payload
        q4_path.write_text(json.dumps(details))
    else:
        details = json.loads(q4_path.read_text())

    manifest = {
        "q1_count": len(q1_rows),
        "q2_count": len(q2.get("data", [])),
        "q3_count": len(q3.get("data", [])),
        "q4_count": len(details),
        "sha256": {
            p.name: _sha256_bytes(p.read_bytes())
            for p in [q1_path, q2_path, q3_path, q4_path]
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"q1": q1, "q2": q2, "q3": q3, "q4": details, "manifest": manifest}


def extract_nongrav_cov_submatrix(
    detail: Dict[str, Any],
) -> Tuple[List[str], Optional[np.ndarray], Dict[str, float], Dict[str, float]]:
    """Extract (labels, cov_submatrix, values_dict, sigmas_dict) for A1/A2/A3 from sbdb.api detail."""
    orbit = detail.get("orbit", {})
    model_pars = orbit.get("model_pars", []) or []
    vals: Dict[str, float] = {}
    sigs: Dict[str, float] = {}
    for mp in model_pars:
        name = mp.get("name")
        if name in ("A1", "A2", "A3"):
            v = _to_float(mp.get("value"))
            s = _to_float(mp.get("sigma"))
            if v is not None:
                vals[name] = v
            if s is not None:
                sigs[name] = s

    cov_block = orbit.get("covariance") or {}
    cov_labels = cov_block.get("labels") or []
    cov_data = cov_block.get("data") or []

    present = [lbl for lbl in ("A1", "A2", "A3") if lbl in cov_labels and lbl in vals]
    if present and cov_data:
        idx = [cov_labels.index(lbl) for lbl in present]
        mat = np.array([[float(cov_data[i][j]) for j in idx] for i in idx], dtype=float)
        return present, mat, vals, sigs

    # Fallback: diagonal covariance from sigmas if full matrix is missing
    present_diag = [lbl for lbl in ("A1", "A2", "A3") if lbl in vals and lbl in sigs and sigs[lbl] > 0]
    if present_diag:
        mat = np.diag([sigs[lbl] ** 2 for lbl in present_diag])
        return present_diag, mat, vals, sigs

    return [], None, vals, sigs


def parse_object_record(row: Dict[str, Any], detail: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Normalize a JPL SBDB row (+ optional per-object detail) into an analysis-ready record."""
    spkid = str(row["spkid"])
    e = _to_float(row.get("e"))
    q = _to_float(row.get("q"))
    tp = _to_float(row.get("tp"))
    data_arc = _to_float(row.get("data_arc"))
    h_mag = _to_float(row.get("H"))
    m1 = _to_float(row.get("M1"))
    m2 = _to_float(row.get("M2"))
    diameter = _to_float(row.get("diameter"))
    albedo = _to_float(row.get("albedo"))

    a1 = _to_float(row.get("A1"))
    a2 = _to_float(row.get("A2"))
    a3 = _to_float(row.get("A3"))
    a1_sig = _to_float(row.get("A1_sigma"))
    a2_sig = _to_float(row.get("A2_sigma"))
    a3_sig = _to_float(row.get("A3_sigma"))

    law_params = extract_jpl_law_params(None)
    cov_labels: List[str] = []
    cov_mat: Optional[np.ndarray] = None
    orbit_id = None
    soln_date = None

    if detail is not None:
        orbit = detail.get("orbit", {})
        orbit_id = orbit.get("orbit_id")
        soln_date = orbit.get("soln_date")
        law_params = extract_jpl_law_params(orbit.get("model_pars"))
        cov_labels, cov_mat, vals_d, sigs_d = extract_nongrav_cov_submatrix(detail)
        if "A1" in vals_d:
            a1 = vals_d["A1"]
        if "A2" in vals_d:
            a2 = vals_d["A2"]
        if "A3" in vals_d:
            a3 = vals_d["A3"]
        if "A1" in sigs_d:
            a1_sig = sigs_d["A1"]
        if "A2" in sigs_d:
            a2_sig = sigs_d["A2"]
        if "A3" in sigs_d:
            a3_sig = sigs_d["A3"]

        # Pull H / M1 / M2 / diameter / albedo from phys_par if missing in summary row
        for pp in detail.get("phys_par", []) or []:
            pname = pp.get("name")
            pval = _to_float(pp.get("value"))
            if pval is None:
                continue
            if pname == "H" and h_mag is None:
                h_mag = pval
            elif pname == "M1" and m1 is None:
                m1 = pval
            elif pname == "M2" and m2 is None:
                m2 = pval
            elif pname == "diameter" and diameter is None:
                diameter = pval
            elif pname == "albedo" and albedo is None:
                albedo = pval

    # Heliocentric arc sampling
    first_obs = row.get("first_obs")
    last_obs = row.get("last_obs")
    r_samples = None
    r_min = r_med = r_max = None
    if e is not None and q is not None and tp is not None and first_obs and last_obs:
        try:
            t1 = date_str_to_jd(str(first_obs))
            t2 = date_str_to_jd(str(last_obs))
            r_samples = sample_arc_distances(q, e, tp, t1, t2, n_points=51)
            r_min = float(np.min(r_samples))
            r_med = float(np.median(r_samples))
            r_max = float(np.max(r_samples))
        except Exception:
            r_samples = None
    if r_med is None and q is not None:
        r_med = float(q)
        r_min = float(q)
        r_max = float(q)

    # Effective 1 au r^-2-equivalent acceleration A1_eff
    a1_eff = None
    sigma_a1_eff = None
    if a1 is not None and r_med is not None:
        a1_eff = effective_a1_r2(a1, r_med, law_params)
        if a1_sig is not None:
            sigma_a1_eff = abs(effective_a1_r2(a1_sig, r_med, law_params))

    is_active = m1 is not None
    h_nuc = h_mag if h_mag is not None else m2
    mag_unified = h_mag if h_mag is not None else (m2 if m2 is not None else m1)

    trans_norm = math.sqrt((a2 or 0.0) ** 2 + (a3 or 0.0) ** 2)
    trans_ratio = trans_norm / abs(a1) if (a1 is not None and abs(a1) > 0) else 0.0

    return {
        "id": spkid,
        "spkid": spkid,
        "full_name": str(row.get("full_name", "")).strip(),
        "pdes": str(row.get("pdes", "")).strip(),
        "class": str(row.get("class", "")).strip(),
        "e": e,
        "q": q,
        "tp": tp,
        "first_obs": first_obs,
        "last_obs": last_obs,
        "data_arc": data_arc,
        "n_obs_used": _to_float(row.get("n_obs_used")),
        "rms": _to_float(row.get("rms")),
        "condition_code": row.get("condition_code"),
        "orbit_id": orbit_id,
        "soln_date": soln_date,
        "A1": a1,
        "A2": a2,
        "A3": a3,
        "A1_sigma": a1_sig,
        "A2_sigma": a2_sig,
        "A3_sigma": a3_sig,
        "DT": _to_float(row.get("DT")),
        "law_params": law_params,
        "is_pure_r2": is_pure_r_minus_2(law_params),
        "cov_labels": cov_labels,
        "cov_mat": cov_mat,
        "H": h_mag,
        "M1": m1,
        "M2": m2,
        "h_nuc": h_nuc,
        "mag": mag_unified,
        "is_active": is_active,
        "diameter_km": diameter,
        "albedo": albedo,
        "r_min": r_min,
        "r_med": r_med,
        "r_max": r_max,
        "r_samples": r_samples,
        "a1_eff": a1_eff,
        "sigma_a1_eff": sigma_a1_eff,
        "trans_ratio": trans_ratio,
    }
