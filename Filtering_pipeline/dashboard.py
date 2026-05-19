import json
import math
import os
import subprocess
import sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from scipy.integrate import solve_ivp
import streamlit as st

st.set_page_config(page_title="Equation Filter Dashboard", layout="wide")
st.title("Equation Filter Dashboard")

DASHBOARD_DIR   = os.path.dirname(os.path.abspath(__file__))
PIPELINE_SCRIPT = os.path.join(DASHBOARD_DIR, "filtering_pipeline.py")
OUTPUT_FILE     = os.path.join(DASHBOARD_DIR, "filter_results_all.json")

# ── Filter tooltips ───────────────────────────────────────────────────────────
FILTER_TOOLTIPS = {
    "interaction":
        "Every equation must reference all N state variables. "
        "Ensures no population evolves independently of the others.",
    "carrying_capacity":
        "Total population growth rate (dN/dt) must decrease as total population increases. "
        "Checks for density-dependent regulation.",
    "nonnegativity":
        "All populations must remain >= 0 throughout the simulation. "
        "Basic biological plausibility check.",
    "drug_presence_v1":
        "(v1 — trajectory heuristic) Simulates the ODE forward and inspects the final 40% of "
        "the trajectory. Passes if sensitive cells are mostly declining and resistant cells are "
        "not declining in that window.",
    "drug_killing_factor_v2":
        "(v2 — vector field) Evaluates sensitive cell growth rate with resistant cells set to "
        "zero across a range of population values. Detects whether a killing effect is encoded "
        "in the ODE independently of competition. Pass/fail depends on whether drug was present "
        "in the experiment — set the toggle in the model explorer.",
}

# ── Session state ─────────────────────────────────────────────────────────────
for key, val in [
    ("results", None),
    ("run_log", ""),
    ("run_error", ""),
    ("sim_model_id", None),
    ("show_sim", False),
]:
    if key not in st.session_state:
        st.session_state[key] = val

# ── Pipeline runner ───────────────────────────────────────────────────────────
def run_pipeline():
    st.session_state.run_log   = ""
    st.session_state.run_error = ""
    st.session_state.results   = None
    try:
        proc = subprocess.run(
            [sys.executable, PIPELINE_SCRIPT],
            capture_output=True, text=True,
            cwd=DASHBOARD_DIR,
        )
        st.session_state.run_log = proc.stdout.strip()
        if proc.returncode != 0:
            st.session_state.run_error = proc.stderr.strip()
            return
    except Exception as e:
        st.session_state.run_error = str(e)
        return

    try:
        with open(OUTPUT_FILE, "r") as f:
            out = json.load(f)
        st.session_state.results = out["results"]
    except Exception as e:
        st.session_state.run_error = f"Pipeline ran but could not load output: {e}"

# ── Run button ────────────────────────────────────────────────────────────────
st.button("▶ Run filter pipeline", on_click=run_pipeline, type="primary")

if st.session_state.run_log:
    st.success(st.session_state.run_log)
if st.session_state.run_error:
    st.error(st.session_state.run_error)

# ── Placeholder before first run ─────────────────────────────────────────────
if st.session_state.results is None:
    st.divider()
    st.info("No results loaded yet. Press **▶ Run filter pipeline** to process equations from `./demo_equations/`.")
    placeholder_df = pd.DataFrame({
        "#": [1, 2, 3],
        "system_id": ["—", "—", "—"],
        "filters_passed": ["—", "—", "—"],
        "filters_total": ["—", "—", "—"],
    })
    st.subheader("All models")
    st.dataframe(placeholder_df, use_container_width=True, height=160, hide_index=True)
    st.subheader("Explore one model")
    st.selectbox("Select model", ["— no results yet —"], disabled=True)
    st.stop()

# ── Results loaded ────────────────────────────────────────────────────────────
results = st.session_state.results

filter_names = sorted({
    k for r in results
    for k in (r.get("filter_results") or {}).keys()
})

def resolve_v2_pass(obj: dict, drug_present: bool) -> bool:
    detected = bool(obj.get("killing_factor_detected", False))
    return detected if drug_present else True

rows = []
for i, r in enumerate(results):
    fr = r.get("filter_results") or {}
    row = {
        "#":              i + 1,
        "system_id":      r.get("system_id", ""),
        "source_file":    r.get("source_file", ""),
        "timestamp":      r.get("timestamp", ""),
        "filters_passed": r.get("filters_passed", 0),
        "filters_total":  r.get("filters_total", len(fr)),
    }
    for fn in filter_names:
        obj = fr.get(fn) or {}
        row[f"{fn}_pass"]   = bool(obj.get("pass", False))
        row[f"{fn}_status"] = obj.get("status", obj.get("code", ""))
    rows.append(row)

df = pd.DataFrame(rows)

# ── KPIs ──────────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total models", len(df))
c2.metric("Avg filters passed", round(df["filters_passed"].mean(), 2) if len(df) else 0)

chart_filter_names = [fn for fn in filter_names if fn != "drug_killing_factor_v2"]
pass_rates = {fn: float(df[f"{fn}_pass"].mean()) for fn in chart_filter_names} if len(df) else {}
if pass_rates:
    best  = max(pass_rates, key=pass_rates.get)
    worst = min(pass_rates, key=pass_rates.get)
    c3.metric("Best pass rate",  f"{pass_rates[best]*100:.0f}%",  best)
    c4.metric("Worst pass rate", f"{pass_rates[worst]*100:.0f}%", worst)

st.divider()

# ── Overview charts ───────────────────────────────────────────────────────────
left, right = st.columns([1.2, 1])

with left:
    st.subheader("How many filters each model passed")
    counts = df["filters_passed"].value_counts().sort_index().reset_index()
    counts.columns = ["filters_passed", "count"]
    fig1 = px.bar(counts, x="filters_passed", y="count")
    fig1.update_xaxes(dtick=1)
    st.plotly_chart(fig1, use_container_width=True)

with right:
    st.subheader("Pass rate per filter (v1 filters only)")
    pr_df = pd.DataFrame({
        "filter":    list(pass_rates.keys()),
        "pass_rate": list(pass_rates.values()),
    })
    fig2 = px.bar(pr_df, x="filter", y="pass_rate", range_y=[0, 1])
    fig2.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ── Full table ────────────────────────────────────────────────────────────────
st.subheader("All models")
st.dataframe(df, use_container_width=True, height=280, hide_index=True)

# ── Model explorer ────────────────────────────────────────────────────────────
st.subheader("Explore one model")

labels = [f"{i+1} — {r.get('system_id', '')}" for i, r in enumerate(results)]
selected_label = st.selectbox("Select model", labels, index=0)
selected_pos   = labels.index(selected_label)

raw = results[selected_pos]
fr  = raw.get("filter_results") or {}

# Reset simulation when model changes
current_id = raw.get("system_id", "")
if st.session_state.sim_model_id != current_id:
    st.session_state.sim_model_id = current_id
    st.session_state.show_sim     = False

drug_present = st.toggle(
    "Drug was present in experiment",
    value=False,
    help="If on, drug_killing_factor_v2 passes only if a killing factor is detected. "
         "If off, absence of killing factor is correct and v2 passes.",
)

# ── Per-filter metrics ────────────────────────────────────────────────────────
st.markdown("**Filter results**")
fcols = st.columns(len(filter_names))
for col, fn in zip(fcols, filter_names):
    obj = fr.get(fn) or {}
    if fn == "drug_killing_factor_v2":
        passed   = resolve_v2_pass(obj, drug_present)
        detected = bool(obj.get("killing_factor_detected", False))
        status   = f"{'Detected' if detected else 'Not detected'} | {'Pass' if passed else 'Fail'}"
    else:
        passed = bool(obj.get("pass", False))
        status = obj.get("status", obj.get("code", "N/A"))
    label   = "✅ Pass" if passed else "❌ Fail"
    tooltip = FILTER_TOOLTIPS.get(fn, "")
    col.metric(label=fn, value=label, help=f"{tooltip}\n\nStatus: {status}")

with st.expander("Show equations"):
    st.json(raw.get("equations", {}), expanded=True)

with st.expander("Show raw model output"):
    st.json(raw, expanded=False)

# ── Simulation ────────────────────────────────────────────────────────────────
st.markdown("**Simulation**")
if st.button("▶ Run simulation"):
    st.session_state.show_sim = True

if not st.session_state.show_sim:
    st.info("Press **▶ Run simulation** to simulate this model against ground truth.")
else:
    eq        = raw.get("equations", {})
    gt        = raw.get("ground_truth", {})
    dx_str    = eq.get("dx_dt", "")
    dy_str    = eq.get("dy_dt", "")
    dx_gt_str = gt.get("dx_dt", "")
    dy_gt_str = gt.get("dy_dt", "")

    if not dx_str or not dy_str:
        st.error("Equation strings missing from model JSON.")
    elif not dx_gt_str or not dy_gt_str:
        st.warning("No ground truth equations found in this model entry.")
    else:
        _safe_ns = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}

        def make_ode(dx_s, dy_s):
            def ode(t, z):
                x1, x2 = z
                ns = {**_safe_ns, "x1": x1, "x2": x2}
                try:
                    return [
                        float(eval(dx_s, {"__builtins__": {}}, ns)),  # noqa: S307
                        float(eval(dy_s, {"__builtins__": {}}, ns)),
                    ]
                except Exception:
                    return [0.0, 0.0]
            return ode

        y0     = [0.5, 0.2]
        t_span = (0, 40)
        t_eval = np.linspace(0, 40, 800)

        with st.spinner("Simulating..."):
            sol_gt = solve_ivp(
                make_ode(dx_gt_str, dy_gt_str), t_span, y0,
                t_eval=t_eval, method="RK45", rtol=1e-8, atol=1e-10,
            )
            sol_ex = solve_ivp(
                make_ode(dx_str, dy_str), t_span, y0,
                t_eval=t_eval, method="RK45", rtol=1e-8, atol=1e-10,
            )

        COLORS = {"x1": "royalblue", "x2": "firebrick"}

        fig_traj = go.Figure()
        if sol_gt.success:
            fig_traj.add_trace(go.Scatter(x=sol_gt.t, y=sol_gt.y[0], name="GT — x1 (sensitive)", line=dict(color=COLORS["x1"], width=2.5)))
            fig_traj.add_trace(go.Scatter(x=sol_gt.t, y=sol_gt.y[1], name="GT — x2 (resistant)", line=dict(color=COLORS["x2"], width=2.5)))
        else:
            st.warning("Ground truth ODE solver failed.")

        if sol_ex.success:
            fig_traj.add_trace(go.Scatter(x=sol_ex.t, y=sol_ex.y[0], name="Extracted — x1", line=dict(color=COLORS["x1"], width=2.5, dash="dash")))
            fig_traj.add_trace(go.Scatter(x=sol_ex.t, y=sol_ex.y[1], name="Extracted — x2", line=dict(color=COLORS["x2"], width=2.5, dash="dash")))
        else:
            st.warning(f"Extracted ODE solver failed: {sol_ex.message}")

        fig_traj.update_layout(
            title="Ground Truth (solid) vs Extracted (dashed)",
            xaxis_title="Time", yaxis_title="Population", height=420,
        )
        st.plotly_chart(fig_traj, use_container_width=True)

        if sol_gt.success and sol_ex.success:
            err_x1 = np.abs(sol_gt.y[0] - sol_ex.y[0])
            err_x2 = np.abs(sol_gt.y[1] - sol_ex.y[1])

            fig_err = go.Figure()
            fig_err.add_trace(go.Scatter(x=t_eval, y=err_x1, name="|error| x1 (sensitive)", line=dict(color=COLORS["x1"], width=2)))
            fig_err.add_trace(go.Scatter(x=t_eval, y=err_x2, name="|error| x2 (resistant)", line=dict(color=COLORS["x2"], width=2)))
            fig_err.update_layout(
                title="Point-to-point absolute error over time",
                xaxis_title="Time",
                yaxis_title="|Extracted - Ground Truth|",
                height=320,
            )
            st.plotly_chart(fig_err, use_container_width=True)

            rmse_x1 = float(np.sqrt(np.mean(err_x1**2)))
            rmse_x2 = float(np.sqrt(np.mean(err_x2**2)))
            m1, m2  = st.columns(2)
            m1.metric("RMSE — x1 (sensitive)", f"{rmse_x1:.5f}")
            m2.metric("RMSE — x2 (resistant)", f"{rmse_x2:.5f}")