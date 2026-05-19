#!/usr/bin/env python3
"""
Filtering pipeline for extracted ODE equation JSON files.

Input:  folder with many *.json model files (extractor outputs)
Output: one combined JSON file with one result entry per model

Usage:
    uv sync
    uv run filter_pipeline.py --input_folder ./models --output_file ./filtered_results.json

Optional flags:
    --u0       Comma-separated initial condition, e.g. '0.5,0.2'
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sympy as sp
from scipy.integrate import solve_ivp


# ── JSON helpers ──────────────────────────────────────────────────────────────
def json_safe(obj: Any):
    if isinstance(obj, (np.bool_,)):        return bool(obj)
    if isinstance(obj, (np.integer,)):      return int(obj)
    if isinstance(obj, (np.floating,)):     return float(obj)
    if isinstance(obj, (np.ndarray,)):      return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def load_model_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Variable name normalisation ───────────────────────────────────────────────
def normalise_variables(model: Dict[str, Any]) -> Dict[str, Any]:
    """
    Equations always use x1, x2, ... internally.
    If model["variables"] is ["x", "y"] or similar, remap to ["x1", "x2"].
    Does not mutate the original dict.
    """
    n = len(model.get("variables", []))
    model = dict(model)
    model["variables"] = [f"x{i}" for i in range(1, n + 1)]
    return model


# ── Filter 1: Strong interaction ──────────────────────────────────────────────
def strong_interaction_filter(
    equations_dict: Dict[str, str],
    variables_list: List[str],
) -> Dict[str, Any]:
    """Every equation must contain all x1..xN."""
    n = len(variables_list)
    state_names = [f"x{i}" for i in range(1, n + 1)]
    syms = sp.symbols(" ".join(state_names))
    locals_map = {name: sym for name, sym in zip(state_names, syms)}
    required = set(state_names)

    per_eq, all_pass = {}, True
    for key, expr_str in equations_dict.items():
        expr = sp.sympify(expr_str, locals=locals_map)
        present = {nm for nm, sym in locals_map.items() if sym in expr.free_symbols}
        passed = present == required
        per_eq[key] = {"pass": bool(passed), "vars_present": sorted(list(present))}
        all_pass = all_pass and passed

    return {
        "pass": bool(all_pass),
        "status": "OK" if all_pass else "MISSING_VARS",
        "details": {"required_vars": sorted(list(required)), "per_equation": per_eq},
    }


# ── RHS builder ───────────────────────────────────────────────────────────────
def build_rhs_from_model_strings(
    model: Dict[str, Any],
) -> Tuple[Any, List[str], List[str]]:
    n = len(model["variables"])
    state_names = [f"x{i}" for i in range(1, n + 1)]
    syms = sp.symbols(" ".join(state_names))
    locals_map = {name: sym for name, sym in zip(state_names, syms)}

    eqs: Dict[str, str] = model["equations"]
    preferred = ["dx_dt", "dy_dt", "dz_dt", "dw_dt", "dv_dt", "du_dt"]
    keys = [k for k in preferred if k in eqs]
    if len(keys) != n:
        keys = sorted(list(eqs.keys()))
        if len(keys) != n:
            raise ValueError(f"Expected {n} equations, found: {list(eqs.keys())}")

    exprs = [sp.sympify(eqs[k], locals=locals_map) for k in keys]
    funcs = [sp.lambdify(syms, e, modules="numpy") for e in exprs]

    def rhs(t: float, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return np.array([fi(*u) for fi in funcs], dtype=float)

    return rhs, keys, state_names


# ── Safe simulation ───────────────────────────────────────────────────────────
def simulate_model_safe(
    rhs,
    u0: List[float],
    t_span=(0.0, 40.0),
    n_points=800,
    method="RK45",
    rtol=1e-8,
    atol=1e-10,
    max_abs=1e6,
    max_step=0.1,
):
    t0, t1 = t_span
    t_eval = np.linspace(t0, t1, n_points)

    def event_stop(t, u):
        if np.any(~np.isfinite(u)):   return 0.0
        if np.max(np.abs(u)) > max_abs: return 0.0
        return 1.0
    event_stop.terminal = True
    event_stop.direction = -1

    sol = solve_ivp(
        fun=lambda t, u: rhs(t, u),
        t_span=(t0, t1), y0=u0, t_eval=t_eval,
        method=method, rtol=rtol, atol=atol,
        max_step=max_step, events=[event_stop],
    )

    if sol.status == 1:
        return None, None, None, {"ok": False, "status": "SIM_STOPPED_BLOWUP_OR_INVALID"}
    if not sol.success:
        return None, None, None, {"ok": False, "status": "SIM_SOLVER_FAILED", "message": sol.message}

    t, U = sol.t, sol.y.T
    if np.any(~np.isfinite(U)):
        return None, None, None, {"ok": False, "status": "SIM_INVALID_VALUES"}

    dU = np.vstack([rhs(t[i], U[i]) for i in range(len(t))])
    if np.any(~np.isfinite(dU)):
        return None, None, None, {"ok": False, "status": "DERIV_INVALID_VALUES"}

    return t, U, dU, {"ok": True, "status": "OK"}


# ── Filter 2: Carrying capacity ───────────────────────────────────────────────
def carrying_capacity_filter_binned(
    U: np.ndarray,
    dU: np.ndarray,
    n_bins: int = 10,
    frac_good_threshold: float = 0.6,
) -> Dict[str, Any]:
    N, dNdt = U.sum(axis=1), dU.sum(axis=1)
    df = pd.DataFrame({"N": N, "dNdt": dNdt}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < max(50, n_bins * 5):
        return {"pass": False, "status": "TOO_FEW_POINTS"}

    nb = min(n_bins, max(3, len(df) // 30))
    df["bin"] = pd.qcut(df["N"], q=nb, duplicates="drop")
    grouped = (
        df.groupby("bin", observed=True)
        .agg(N_median=("N", "median"), dNdt_median=("dNdt", "median"))
        .sort_values("N_median")
    )
    dvals = grouped["dNdt_median"].to_numpy()
    if len(dvals) < 2:
        return {"pass": False, "status": "TOO_FEW_BINS"}

    diffs = np.diff(dvals)
    good, total = int(np.sum(diffs < 0)), int(len(diffs))
    frac_good = good / max(total, 1)
    passed = frac_good >= frac_good_threshold
    return {
        "pass": bool(passed),
        "status": "OK" if passed else "NO_CAPACITY_TREND",
        "trend_checks": {"good_steps": good, "total_steps": total},
    }


# ── Filter 3: Nonnegativity ───────────────────────────────────────────────────
def nonnegativity_filter(U: Optional[np.ndarray]) -> Dict[str, Any]:
    if U is None:
        return {"pass": False, "status": "NO_SIM_DATA"}
    if np.any(~np.isfinite(U)):
        return {"pass": False, "status": "INVALID_VALUES"}
    passed = bool(np.all(U >= 0.0))
    return {"pass": passed, "status": "OK" if passed else "NEGATIVE_STATE"}


# ── Filter 4a: Drug presence v1 (trajectory window heuristic) ─────────────────
def drug_presence_filter_window(
    U: Optional[np.ndarray],
    window_frac: float = 0.4,
    sensitive_idx: int = 0,
    resistant_idx: int = 1,
    resistant_tol: float = 1e-9,
    s_down_frac: float = 0.7,
) -> Dict[str, Any]:
    if U is None or len(U) < 5:
        return {"pass": False, "status": "NO_SIM_DATA"}
    if U.shape[1] < 2:
        return {"pass": False, "status": "NEEDS_2_PLUS_POPULATIONS"}

    T = U.shape[0]
    start = int((1.0 - window_frac) * T)
    if start >= T - 2:
        start = max(0, T - 5)

    S, R = U[start:, sensitive_idx], U[start:, resistant_idx]
    dS, dR = np.diff(S), np.diff(R)
    frac_S_down = float(np.mean(dS < 0))
    R_never_declines = bool(np.all(dR >= -resistant_tol))
    passed = (frac_S_down >= s_down_frac) and R_never_declines

    return {
        "pass": bool(passed),
        "status": "OK" if passed else "NO_DRUG_PATTERN",
        "trend_checks": {
            "frac_sensitive_steps_down": frac_S_down,
            "resistant_never_declines": R_never_declines,
            "window_start_index": int(start),
            "window_points": int(len(S)),
        },
    }


# ── Filter 4b: Drug killing factor v2 (vector field, IC-independent) ──────────
def drug_killing_factor_filter(
    rhs,
    n_vars: int,
    sensitive_idx: int = 0,
    x1_range: Tuple[float, float] = (0.01, 1.0),
    n_samples: int = 50,
    detected_frac_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Evaluates dx1/dt at (x1, 0, ..., 0) across a range of x1 values.
    If dx1/dt < 0 for >= detected_frac_threshold of samples, a killing
    factor is considered detected independent of competition.

    pass is set to None — interpretation depends on experimental drug context
    and is resolved in the dashboard.
    """
    x1_vals = np.linspace(x1_range[0], x1_range[1], n_samples)
    dx1_vals = []

    for x1 in x1_vals:
        u = np.zeros(n_vars)
        u[sensitive_idx] = x1
        try:
            deriv = rhs(0.0, u)
            dx1_vals.append(float(deriv[sensitive_idx]))
        except Exception:
            dx1_vals.append(np.nan)

    dx1_arr = np.array(dx1_vals)
    valid = dx1_arr[np.isfinite(dx1_arr)]

    if len(valid) == 0:
        return {
            "pass": None,
            "killing_factor_detected": False,
            "status": "EVAL_FAILED",
        }

    frac_negative = float(np.mean(valid < 0))
    detected = frac_negative >= detected_frac_threshold

    return {
        "pass": None,
        "killing_factor_detected": bool(detected),
        "status": "OK",
        "details": {
            "frac_negative": frac_negative,
            "n_samples": int(len(valid)),
            "x1_range": list(x1_range),
        },
    }


def count_passed_filters(filter_results: Dict[str, Any]) -> int:
    # pass=None (killing factor v2) does not count toward total
    return int(sum(1 for v in filter_results.values() if v.get("pass") is True))


# ── Run one model ─────────────────────────────────────────────────────────────
def run_filters_on_model(
    model: Dict[str, Any],
    sim_u0: Optional[List[float]],
    sim_cfg: Dict[str, Any],
    cap_cfg: Dict[str, Any],
    drug_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    model = normalise_variables(model)
    interaction = strong_interaction_filter(model["equations"], model["variables"])

    try:
        rhs, _, _ = build_rhs_from_model_strings(model)
    except Exception:
        failed = {"pass": False, "status": "RHS_BUILD_FAILED"}
        out = {
            "system_id": model.get("system_id", "unknown_system"),
            "timestamp": model.get("timestamp", "unknown_time"),
            "equations": model.get("equations", {}),
            "ground_truth": model.get("ground_truth", {}),
            "filter_results": {
                "interaction": interaction,
                "carrying_capacity": failed,
                "nonnegativity": failed,
                "drug_presence_v1": failed,
                "drug_killing_factor_v2": {"pass": None, "killing_factor_detected": False, "status": "RHS_BUILD_FAILED"},
            },
        }
        out["filters_passed"] = count_passed_filters(out["filter_results"])
        out["filters_total"] = len(out["filter_results"])
        return out

    n = len(model["variables"])
    u0 = sim_u0 if sim_u0 is not None else [0.5] + [0.2] * (n - 1)

    _, U, dU, sim_info = simulate_model_safe(rhs, u0=u0, **sim_cfg)

    if not sim_info["ok"]:
        s = sim_info["status"]
        cap    = {"pass": False, "status": s}
        nonneg = {"pass": False, "status": s}
        drug_v1 = {"pass": False, "status": s}
    else:
        cap     = carrying_capacity_filter_binned(U, dU, **cap_cfg)
        nonneg  = nonnegativity_filter(U)
        drug_v1 = drug_presence_filter_window(U, **drug_cfg)

    drug_v2 = drug_killing_factor_filter(rhs, n_vars=n)

    out = {
        "system_id": model.get("system_id", "unknown_system"),
        "timestamp": model.get("timestamp", "unknown_time"),
        "equations": model.get("equations", {}),
        "ground_truth": model.get("ground_truth", {}),
        "filter_results": {
            "interaction": interaction,
            "carrying_capacity": cap,
            "nonnegativity": nonneg,
            "drug_presence_v1": drug_v1,
            "drug_killing_factor_v2": drug_v2,
        },
    }
    out["filters_passed"] = count_passed_filters(out["filter_results"])
    out["filters_total"] = len(out["filter_results"])
    return out


# ── Main ──────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
INPUT_FOLDER = os.path.join(BASE_DIR, "demo_equations")
OUTPUT_FILE  = os.path.join(BASE_DIR, "filter_results_all.json")


def main():
    sim_u0 = None  # default [0.5, 0.2] applied per-model in run_filters_on_model

    sim_cfg  = dict(t_span=(0.0, 40.0), n_points=800, method="RK45", rtol=1e-8, atol=1e-10, max_abs=1e6, max_step=0.1)
    cap_cfg  = dict(n_bins=10, frac_good_threshold=0.6)
    drug_cfg = dict(window_frac=0.4, sensitive_idx=0, resistant_idx=1, resistant_tol=1e-9, s_down_frac=0.7)

    paths   = sorted(glob.glob(os.path.join(INPUT_FOLDER, "*.json")))
    results = []

    for p in paths:
        try:
            model = load_model_json(p)
            res   = run_filters_on_model(model, sim_u0=sim_u0, sim_cfg=sim_cfg, cap_cfg=cap_cfg, drug_cfg=drug_cfg)
            res["source_file"] = os.path.basename(p)
        except Exception as e:
            res = {
                "source_file": os.path.basename(p),
                "system_id": "unknown_system",
                "timestamp": "unknown_time",
                "equations": {},
                "ground_truth": {},
                "filter_results": {},
                "filters_passed": 0,
                "filters_total": 0,
                "status": f"FAILED_TO_PROCESS_FILE: {e}",
            }
        results.append(res)

    output_all = {
        "run_meta": {
            "input_folder": INPUT_FOLDER,
            "n_models": len(results),
            "filters_total": 5,
        },
        "results": results,
    }

    os.makedirs(os.path.dirname(OUTPUT_FILE) or ".", exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output_all, f, indent=2, default=json_safe)

    print(f"Saved: {OUTPUT_FILE} (n_models={len(results)})")


if __name__ == "__main__":
    main()