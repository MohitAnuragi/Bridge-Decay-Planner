import os
import sys
import copy
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bridgedecay.config import load_config, n_states
from bridgedecay.model import MarkovDeterioration
from bridgedecay.interventions import repair_matrix
from bridgedecay.optimize import (
    build_plan_tables,
    cost_matrix,
    year_weights,
    solve,
    evaluate,
    check_budget,
)
from bridgedecay.baseline import worst_first
from bridgedecay.run import initial_state

st.set_page_config(
    page_title="BridgeDecay — Concrete Infrastructure Planner",
    page_icon="🌉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Warm Basalt Concrete + Structural Amber-Gold + Emerald Theme & Motion CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@keyframes fadeSlideUp {
    0% { opacity: 0; transform: translateY(16px); }
    100% { opacity: 1; transform: translateY(0); }
}
@keyframes pulseAmber {
    0%, 100% { transform: scale(1); opacity: 1; box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.75); }
    50% { transform: scale(1.22); opacity: 0.88; box-shadow: 0 0 0 8px rgba(245, 158, 11, 0); }
}
@keyframes shimmerDeck {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}
@keyframes ratingBarFlow {
    0%, 100% { filter: brightness(1); }
    50% { filter: brightness(1.18); }
}
.stApp {
    background: radial-gradient(circle at 12% 8%, rgba(245, 158, 11, 0.08), transparent 38%),
                radial-gradient(circle at 88% 15%, rgba(16, 185, 129, 0.06), transparent 36%),
                #0f0e0d;
}
.block-container {
    padding-top: 1.35rem;
    padding-bottom: 2.5rem;
}
.hero-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, rgba(28, 25, 23, 0.97) 0%, rgba(24, 21, 18, 0.94) 55%, rgba(41, 29, 14, 0.88) 100%);
    border: 1px solid rgba(245, 158, 11, 0.28);
    border-radius: 18px;
    padding: 1.35rem 1.75rem 1.2rem 1.75rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 18px 46px rgba(0, 0, 0, 0.55);
    animation: fadeSlideUp 0.55s ease-out both;
}
.hero-shimmer {
    position: absolute;
    top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, transparent, #10b981, #f59e0b, #ef4444, transparent);
    background-size: 200% 100%;
    animation: shimmerDeck 4.2s linear infinite;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(245, 158, 11, 0.13);
    border: 1px solid rgba(245, 158, 11, 0.42);
    color: #fcd34d;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.55rem;
}
.pulse-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #fbbf24;
    animation: pulseAmber 2s infinite;
}
.hero-title {
    font-size: 1.85rem;
    font-weight: 780;
    letter-spacing: -0.02em;
    color: #faf7f2;
    margin: 0;
}
.hero-sub {
    color: #a8a29e;
    font-size: 0.94rem;
    margin-top: 0.3rem;
}
.nbi-spectrum {
    display: flex;
    gap: 4px;
    margin-top: 0.75rem;
    max-width: 390px;
    animation: ratingBarFlow 3.8s ease-in-out infinite;
}
.nbi-chip {
    flex: 1;
    text-align: center;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 3px 0;
    border-radius: 5px;
    color: #0f0e0d;
}
.kpi-card {
    background: linear-gradient(160deg, rgba(28, 25, 23, 0.94), rgba(20, 18, 16, 0.86));
    border: 1px solid rgba(214, 198, 178, 0.15);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    transition: transform 0.24s ease, border-color 0.24s ease, box-shadow 0.24s ease;
    animation: fadeSlideUp 0.65s ease-out both;
}
.kpi-card:hover {
    transform: translateY(-4px);
    border-color: rgba(245, 158, 11, 0.55);
    box-shadow: 0 12px 30px rgba(245, 158, 11, 0.12);
}
.kpi-label {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #a8a29e;
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-size: clamp(1.35rem, 1.8vw, 1.72rem);
    font-weight: 780;
    color: #faf7f2;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
    white-space: nowrap;
}
.kpi-delta-good {
    display: inline-block;
    margin-top: 0.4rem;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: rgba(16, 185, 129, 0.16);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.35);
}
.kpi-delta-warn {
    display: inline-block;
    margin-top: 0.4rem;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: rgba(245, 158, 11, 0.16);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.35);
}
.design-card {
    background: rgba(28, 25, 23, 0.9);
    border: 1px solid rgba(214, 198, 178, 0.15);
    border-left: 3px solid #f59e0b;
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.72rem;
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}
.design-card:hover {
    transform: translateX(4px);
    border-color: rgba(245, 158, 11, 0.55);
    box-shadow: 0 6px 20px rgba(245, 158, 11, 0.08);
}
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(28, 25, 23, 0.85);
    padding: 6px;
    border-radius: 12px;
    border: 1px solid rgba(214, 198, 178, 0.16);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 600;
    color: #d6d3d1;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, rgba(245, 158, 11, 0.25), rgba(16, 185, 129, 0.18)) !important;
    border: 1px solid rgba(245, 158, 11, 0.48) !important;
    color: #fef3c7 !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _html(block: str):
    """Strip leading whitespace so CommonMark never parses indented HTML as code."""
    cleaned = "\n".join(line.lstrip() for line in block.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


HERO_SVG = """<svg viewBox="0 0 560 108" width="100%" height="104" xmlns="http://www.w3.org/2000/svg">
<defs>
<linearGradient id="girderGrad" x1="0%" y1="0%" x2="100%" y2="0%">
<stop offset="0%" stop-color="#10b981" stop-opacity="0.4"/>
<stop offset="50%" stop-color="#f59e0b" stop-opacity="0.95"/>
<stop offset="100%" stop-color="#ef4444" stop-opacity="0.5"/>
</linearGradient>
<linearGradient id="concretePier" x1="0%" y1="0%" x2="0%" y2="100%">
<stop offset="0%" stop-color="#57534e"/>
<stop offset="100%" stop-color="#292524"/>
</linearGradient>
<filter id="warmGlow">
<feGaussianBlur stdDeviation="2.5" result="coloredBlur"/>
<feMerge><feMergeNode in="coloredBlur"/><feMergeNode in="SourceGraphic"/></feMerge>
</filter>
</defs>
<!-- Subtle civil drafting grid -->
<g stroke="#44403c" stroke-opacity="0.22" stroke-width="0.7">
<line x1="0" y1="24" x2="560" y2="24"/><line x1="0" y1="48" x2="560" y2="48"/><line x1="0" y1="72" x2="560" y2="72"/>
<line x1="90" y1="8" x2="90" y2="100"/><line x1="280" y1="8" x2="280" y2="100"/><line x1="470" y1="8" x2="470" y2="100"/>
</g>
<!-- Precast concrete box girder deck -->
<rect x="14" y="62" width="532" height="8" rx="3" fill="#292524" stroke="#78716c" stroke-width="1.2"/>
<line x1="16" y1="66" x2="544" y2="66" stroke="url(#girderGrad)" stroke-width="2.2" stroke-dasharray="10 6">
<animate attributeName="stroke-dashoffset" from="0" to="-64" dur="3.0s" repeatCount="indefinite"/>
</line>
<!-- Concrete hammerhead piers -->
<polygon points="84,70 104,70 100,98 88,98" fill="url(#concretePier)" stroke="#a8a29e" stroke-opacity="0.35"/>
<polygon points="270,70 290,70 286,98 274,98" fill="url(#concretePier)" stroke="#a8a29e" stroke-opacity="0.35"/>
<polygon points="456,70 476,70 472,98 460,98" fill="url(#concretePier)" stroke="#a8a29e" stroke-opacity="0.35"/>
<!-- Twin structural arches / cable stays -->
<path d="M 94 62 Q 187 12 280 62" fill="none" stroke="url(#girderGrad)" stroke-width="2.6" filter="url(#warmGlow)"/>
<path d="M 280 62 Q 373 12 466 62" fill="none" stroke="url(#girderGrad)" stroke-width="2.6" filter="url(#warmGlow)"/>
<!-- Vertical suspender rods -->
<g stroke="#d6d3d1" stroke-opacity="0.35" stroke-width="1.1">
<line x1="132" y1="42" x2="132" y2="62"/><line x1="162" y1="31" x2="162" y2="62"/>
<line x1="192" y1="29" x2="192" y2="62"/><line x1="222" y1="34" x2="222" y2="62"/>
<line x1="318" y1="42" x2="318" y2="62"/><line x1="348" y1="31" x2="348" y2="62"/>
<line x1="378" y1="29" x2="378" y2="62"/><line x1="408" y1="34" x2="408" y2="62"/>
</g>
<!-- Pulsing bearing inspection sensors -->
<circle cx="94" cy="66" r="3.5" fill="#10b981"><animate attributeName="r" values="3;5.2;3" dur="2.2s" repeatCount="indefinite"/></circle>
<circle cx="280" cy="66" r="3.5" fill="#f59e0b"><animate attributeName="r" values="3;5.2;3" dur="2.2s" begin="0.7s" repeatCount="indefinite"/></circle>
<circle cx="466" cy="66" r="3.5" fill="#10b981"><animate attributeName="r" values="3;5.2;3" dur="2.2s" begin="1.4s" repeatCount="indefinite"/></circle>
<!-- Moving ADT traffic / strain telemetry pulses -->
<circle r="4.2" fill="#fbbf24" filter="url(#warmGlow)">
<animateMotion dur="3.4s" repeatCount="indefinite" path="M 18 66 L 542 66"/>
</circle>
<circle r="3.2" fill="#34d399" filter="url(#warmGlow)">
<animateMotion dur="4.6s" begin="1.2s" repeatCount="indefinite" path="M 94 62 Q 187 12 280 62"/>
</circle>
<circle r="3.2" fill="#fb923c" filter="url(#warmGlow)">
<animateMotion dur="4.6s" begin="2.5s" repeatCount="indefinite" path="M 280 62 Q 373 12 466 62"/>
</circle>
</svg>"""


# ---------------------------------------------------------------------------
# Cached Data & Engine Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_assets():
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    panel = pd.read_parquet(os.path.join(ROOT, cfg["data"]["processed_dir"], "panel.parquet"))
    tr = pd.read_parquet(os.path.join(ROOT, cfg["data"]["processed_dir"], "transitions.parquet"))
    m = MarkovDeterioration.load(os.path.join(ROOT, cfg["data"]["processed_dir"], "model.pkl"))
    S = n_states(cfg)
    snap, dist0, last_year = initial_state(panel, S)

    meta_path = os.path.join(ROOT, cfg["data"]["processed_dir"], "bridge_meta_2022.parquet")
    if os.path.exists(meta_path):
        meta = pd.read_parquet(meta_path)
    else:
        raw_csv = os.path.join(ROOT, cfg["data"]["raw_dir"], "BridgesExport_AllYear.csv")
        if os.path.exists(raw_csv):
            cols = [
                "Year",
                "8 - Structure Number",
                "3 - County Name",
                "43B - Main Span Design",
                "16 - Latitude (decimal)",
                "17 - Longitude (decimal)",
            ]
            df = pd.read_csv(raw_csv, usecols=cols, dtype=str)
            df = df[df["Year"] == str(last_year)].copy()
            df["bid"] = df["8 - Structure Number"].str.strip()
            df["lat"] = pd.to_numeric(df["16 - Latitude (decimal)"], errors="coerce")
            df["lon"] = pd.to_numeric(df["17 - Longitude (decimal)"], errors="coerce")
            df["county"] = df["3 - County Name"].str.strip()
            df["design"] = df["43B - Main Span Design"].str.strip()
            meta = df[["bid", "county", "design", "lat", "lon"]].drop_duplicates("bid")
            meta.to_parquet(meta_path, index=False)
        else:
            meta = pd.DataFrame(
                {
                    "bid": snap["bid"],
                    "county": "Unknown",
                    "design": "Prestressed Concrete",
                    "lat": np.nan,
                    "lon": np.nan,
                }
            )

    val_path = os.path.join(ROOT, cfg["data"]["out_dir"], "validation", "validation_metrics.csv")
    val_df = pd.read_csv(val_path) if os.path.exists(val_path) else pd.DataFrame()

    sens_path = os.path.join(ROOT, cfg["data"]["out_dir"], "plan", "sensitivity.csv")
    sens_df = pd.read_csv(sens_path) if os.path.exists(sens_path) else pd.DataFrame()

    return cfg, tr, m, snap, dist0, last_year, meta, val_df, sens_df


def _custom_repair_matrix(tr, S, jump_mode):
    if jump_mode == "Auto (data-driven)":
        return repair_matrix(tr, S, default_jump=2)
    j = int(jump_mode)
    R = np.zeros((S, S))
    for s in range(S):
        R[s, max(s - j, 0)] = 1.0
    return R


def _fleet_rating_evolution(model, dist0, age0, lt, chosen, plans, R, T):
    """Compute exact expected rating shares (T+1, S) for Do-Nothing and Optimised."""
    _, S = dist0.shape
    e0 = np.zeros(S)
    e0[0] = 1.0

    act_kind = np.array([plans[p][0] for p in chosen])
    act_yr = np.array([plans[p][1] for p in chosen])

    d_dn, a_dn = dist0.copy(), age0.copy()
    d_opt, a_opt = dist0.copy(), age0.copy()

    dn_hist = [d_dn.sum(0)]
    opt_hist = [d_opt.sum(0)]

    for y in range(1, T + 1):
        rep_mask = (act_kind == "repair") & (act_yr == y)
        new_mask = (act_kind == "replace") & (act_yr == y)
        if rep_mask.any():
            d_opt[rep_mask] = d_opt[rep_mask] @ R
        if new_mask.any():
            d_opt[new_mask] = e0
            a_opt[new_mask] = 0.0

        P_dn = model.step_matrices(a_dn, lt)
        d_dn = np.einsum("bs,bst->bt", d_dn, P_dn)
        a_dn = a_dn + 1.0

        P_opt = model.step_matrices(a_opt, lt)
        d_opt = np.einsum("bs,bst->bt", d_opt, P_opt)
        a_opt = a_opt + 1.0

        dn_hist.append(d_dn.sum(0))
        opt_hist.append(d_opt.sum(0))

    return np.array(dn_hist), np.array(opt_hist)


@st.cache_data(show_spinner=False)
def run_solver(budget, c_rep, c_new, mode, weights, jump_mode):
    cfg, tr, m, snap, dist0, _, _, _, _ = load_assets()
    scfg = copy.deepcopy(cfg)
    scfg["costs"].update(
        annual_budget=float(budget),
        repair_per_m2=float(c_rep),
        replace_per_m2=float(c_new),
        budget_mode=mode,
    )
    scfg["plan"].update(year_weights=weights)

    S = n_states(scfg)
    poor_idx = 9 - scfg["model"]["poor_threshold"]
    T = scfg["plan"]["horizon"]
    age0 = snap.age.values.astype(float)
    lt = m.lt(snap.adt.values)
    area = snap.area.values.astype(float)

    R = _custom_repair_matrix(tr, S, jump_mode)
    plans, Ppoor = build_plan_tables(m, dist0, age0, lt, scfg, R, poor_idx)
    cost = cost_matrix(plans, area, c_rep, c_new)
    obj = Ppoor @ year_weights(scfg)

    chosen, res = solve(obj, cost, plans, budget, T, mode, time_limit=60, gap=1e-3)
    plan_poor, plan_spend = evaluate(chosen, Ppoor, cost, plans)
    check_budget(plan_spend, budget, mode)

    dn_poor = Ppoor[:, 0, :].sum(0)
    wf_spend, wf_poor = worst_first(m, dist0, age0, lt, area, scfg, R, poor_idx)
    dn_dist, opt_dist = _fleet_rating_evolution(m, dist0, age0, lt, chosen, plans, R, T)

    return dict(
        chosen=chosen,
        plans=plans,
        cost=cost,
        plan_poor=plan_poor,
        plan_spend=plan_spend,
        wf_poor=wf_poor,
        wf_spend=wf_spend,
        dn_poor=dn_poor,
        dn_dist=dn_dist,
        opt_dist=opt_dist,
        status=str(res.message),
    )


# ---------------------------------------------------------------------------
# Load Assets & Sidebar Controls
# ---------------------------------------------------------------------------
cfg, tr, model, snap, dist0, last_year, meta, val_df, sens_df = load_assets()
T = cfg["plan"]["horizon"]
S = n_states(cfg)

with st.sidebar:
    st.markdown("### ⚙️ Controls")

    budget_m = st.slider(
        "Annual Budget ($M)",
        min_value=1.0,
        max_value=15.0,
        value=float(cfg["costs"]["annual_budget"]) / 1e6,
        step=0.5,
        format="$%.1fM",
    )
    budget = budget_m * 1e6

    c_rep = st.slider(
        "Repair ($/m²)",
        min_value=150,
        max_value=1000,
        value=int(cfg["costs"]["repair_per_m2"]),
        step=25,
    )
    c_new = st.slider(
        "Replace ($/m²)",
        min_value=600,
        max_value=3000,
        value=int(cfg["costs"]["replace_per_m2"]),
        step=50,
    )

    st.divider()
    mode = st.radio(
        "Budget Mode",
        ["annual", "cumulative"],
        index=0 if cfg["costs"]["budget_mode"] == "annual" else 1,
    )
    weights = st.radio(
        "Horizon Weights",
        ["last_only", "uniform_small"],
        index=0 if cfg["plan"]["year_weights"] == "last_only" else 1,
    )
    jump_mode = st.selectbox(
        "Repair Jump",
        ["Auto (data-driven)", "1", "2", "3"],
        index=0,
    )

    st.button("⚡ Optimize", type="primary", width="stretch")

with st.spinner("Optimizing..."):
    plan_res = run_solver(budget, c_rep, c_new, mode, weights, jump_mode)

chosen = plan_res["chosen"]
plans = plan_res["plans"]
cost = plan_res["cost"]
plan_poor = plan_res["plan_poor"]
plan_spend = plan_res["plan_spend"]
wf_poor = plan_res["wf_poor"]
wf_spend = plan_res["wf_spend"]
dn_poor = plan_res["dn_poor"]
dn_dist = plan_res["dn_dist"]
opt_dist = plan_res["opt_dist"]

years_cal = np.arange(last_year + 1, last_year + T + 1)
n_treated = int((chosen != 0).sum())
n_repairs = int(sum(1 for p in chosen if plans[p][0] == "repair"))
n_replaces = int(sum(1 for p in chosen if plans[p][0] == "replace"))
total_budget_10y = budget * T
util_pct = (plan_spend.sum() / total_budget_10y) * 100.0
saved_vs_dn = dn_poor[-1] - plan_poor[-1]
saved_vs_wf = wf_poor[-1] - plan_poor[-1]

# ---------------------------------------------------------------------------
# Hero Header with Animated Concrete Bridge Girder & NBI Condition Spectrum
# ---------------------------------------------------------------------------
_html(
    f"""
    <div class="hero-card">
      <div class="hero-shimmer"></div>
      <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:18px;">
        <div style="flex:1.45; min-width:290px;">
          <div class="status-pill"><span class="pulse-dot"></span> MILP Optimal · {len(snap):,} Bridges</div>
          <h1 class="hero-title">Bridge Repair Planner</h1>
          <div class="nbi-spectrum" title="NBI Condition Scale (9 → ≤3)">
            <div class="nbi-chip" style="background:#10b981;">9</div>
            <div class="nbi-chip" style="background:#34d399;">8</div>
            <div class="nbi-chip" style="background:#a3e635;">7</div>
            <div class="nbi-chip" style="background:#facc15;">6</div>
            <div class="nbi-chip" style="background:#f59e0b;">5</div>
            <div class="nbi-chip" style="background:#fb923c;">4</div>
            <div class="nbi-chip" style="background:#ef4444; color:#faf7f2;">≤3</div>
          </div>
        </div>
        <div style="flex:1.05; min-width:270px;">
          {HERO_SVG}
        </div>
      </div>
    </div>
    """
)

# ---------------------------------------------------------------------------
# KPI Cards Row
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
with k1:
    _html(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Yr-10 Poor (MILP)</div>
          <div class="kpi-value">{plan_poor[-1]:.2f}</div>
          <span class="kpi-delta-good">▼ {saved_vs_dn:.1f} vs None</span>
        </div>
        """
    )
with k2:
    delta_cls = "kpi-delta-good" if saved_vs_wf >= 0 else "kpi-delta-warn"
    sign = "▼" if saved_vs_wf >= 0 else "▲"
    _html(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Yr-10 Poor (Worst-First)</div>
          <div class="kpi-value">{wf_poor[-1]:.2f}</div>
          <span class="{delta_cls}">{sign} {abs(saved_vs_wf):.2f} saved</span>
        </div>
        """
    )
with k3:
    _html(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">10-Yr Spend</div>
          <div class="kpi-value">${plan_spend.sum()/1e6:.2f}M</div>
          <span class="kpi-delta-good">{util_pct:.1f}% budget</span>
        </div>
        """
    )
with k4:
    _html(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Scheduled</div>
          <div class="kpi-value">{n_treated:,}</div>
          <span class="kpi-delta-warn">{n_repairs:,} rep · {n_replaces:,} new</span>
        </div>
        """
    )

st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)

# Shared warm chart surfaces
CARD_BG = "rgba(28, 25, 23, 0.72)"
PLOT_BG = "rgba(15, 14, 13, 0.78)"
GRID_COLOR = "rgba(214, 198, 178, 0.11)"

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 Plan & Motion",
        "🗺️ Georgia Map",
        "📉 Model & Backtest",
        "🧪 Sensitivity & T5",
    ]
)

# ===========================================================================
# TAB 1: Animated Trajectory, Spend, Condition Shift & Action Table
# ===========================================================================
with tab1:
    c_left, c_right = st.columns([1.22, 1.0])

    # 1A. Animated Poor-Bridge Trajectory (Play/Pause across Years 1..10)
    with c_left:
        frames_traj = []
        for idx in range(1, T + 1):
            x_sub = years_cal[:idx]
            frames_traj.append(
                go.Frame(
                    name=str(years_cal[idx - 1]),
                    data=[
                        go.Scatter(x=x_sub, y=dn_poor[:idx]),
                        go.Scatter(x=x_sub, y=wf_poor[:idx]),
                        go.Scatter(x=x_sub, y=plan_poor[:idx]),
                    ],
                )
            )

        fig_traj = go.Figure(
            data=[
                go.Scatter(
                    x=years_cal,
                    y=dn_poor,
                    mode="lines+markers",
                    name="Do Nothing",
                    line=dict(color="#ef4444", width=3, dash="dot"),
                    marker=dict(size=8, color="#ef4444"),
                ),
                go.Scatter(
                    x=years_cal,
                    y=wf_poor,
                    mode="lines+markers",
                    name="Fix Worst First",
                    line=dict(color="#fb923c", width=3),
                    marker=dict(size=8, symbol="square", color="#fb923c"),
                ),
                go.Scatter(
                    x=years_cal,
                    y=plan_poor,
                    mode="lines+markers",
                    name="MILP Optimised",
                    line=dict(color="#10b981", width=4),
                    marker=dict(size=10, symbol="diamond", color="#fbbf24", line=dict(width=1.5, color="#fef3c7")),
                    fill="tozeroy",
                    fillcolor="rgba(16, 185, 129, 0.11)",
                ),
            ],
            frames=frames_traj,
        )
        fig_traj.update_layout(
            title=dict(text="Poor Bridges (2023–2032)", y=0.96, x=0.02),
            template="plotly_dark",
            paper_bgcolor=CARD_BG,
            plot_bgcolor=PLOT_BG,
            xaxis=dict(title="", range=[years_cal[0] - 0.3, years_cal[-1] + 0.3], dtick=1, gridcolor=GRID_COLOR),
            yaxis=dict(title="Poor (≤ 4)", range=[0, max(dn_poor) * 1.24], gridcolor=GRID_COLOR),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=0.98,
                xanchor="left",
                x=0.02,
                bgcolor="rgba(15, 14, 13, 0.78)",
                bordercolor="rgba(245, 158, 11, 0.25)",
                borderwidth=1,
            ),
            height=450,
            margin=dict(l=45, r=20, t=55, b=90),
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    showactive=False,
                    bgcolor="#292524",
                    bordercolor="#f59e0b",
                    font=dict(color="#fef3c7", size=12),
                    x=0.0,
                    y=-0.22,
                    buttons=[
                        dict(
                            label="▶ Play",
                            method="animate",
                            args=[None, {"frame": {"duration": 420, "redraw": False}, "fromcurrent": True, "transition": {"duration": 300, "easing": "cubic-in-out"}}],
                        ),
                        dict(
                            label="⏸",
                            method="animate",
                            args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                        ),
                    ],
                )
            ],
            sliders=[
                dict(
                    active=T - 1,
                    y=-0.19,
                    len=0.78,
                    x=0.20,
                    bgcolor="#292524",
                    bordercolor="#57534e",
                    tickcolor="#a8a29e",
                    currentvalue={"prefix": "Year: ", "font": {"size": 12, "color": "#fcd34d"}},
                    steps=[
                        dict(
                            method="animate",
                            args=[[str(yr)], {"mode": "immediate", "frame": {"duration": 350, "redraw": False}}],
                            label=str(yr),
                        )
                        for yr in years_cal
                    ],
                )
            ],
        )
        st.plotly_chart(fig_traj, width="stretch")

    # 1B. Animated Rating Distribution Pyramid (Ratings 9 -> <=3)
    with c_right:
        rating_labels = [f"Rating {9 - s}" if s < S - 1 else "Rating ≤3 (Floor)" for s in range(S)]
        frames_dist = []
        for y_idx in range(T + 1):
            yr_lbl = f"{last_year}" if y_idx == 0 else f"{last_year + y_idx}"
            frames_dist.append(
                go.Frame(
                    name=yr_lbl,
                    data=[
                        go.Bar(x=rating_labels, y=dn_dist[y_idx], name="Do Nothing"),
                        go.Bar(x=rating_labels, y=opt_dist[y_idx], name="MILP Optimised"),
                    ],
                )
            )

        fig_dist = go.Figure(
            data=[
                go.Bar(x=rating_labels, y=dn_dist[-1], name="Do Nothing (Yr 10)", marker_color="rgba(239, 68, 68, 0.78)"),
                go.Bar(x=rating_labels, y=opt_dist[-1], name="MILP Optimised (Yr 10)", marker_color="rgba(245, 158, 11, 0.90)"),
            ],
            frames=frames_dist,
        )
        fig_dist.update_layout(
            title=dict(text="Fleet Ratings (Yr 0 → Yr 10)", y=0.96, x=0.02),
            barmode="group",
            template="plotly_dark",
            paper_bgcolor=CARD_BG,
            plot_bgcolor=PLOT_BG,
            xaxis=dict(title=""),
            yaxis=dict(title="Bridges", range=[0, max(dn_dist.max(), opt_dist.max()) * 1.15], gridcolor=GRID_COLOR),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
            height=450,
            margin=dict(l=45, r=20, t=80, b=90),
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    showactive=False,
                    bgcolor="#292524",
                    bordercolor="#f59e0b",
                    font=dict(color="#fef3c7", size=12),
                    x=0.0,
                    y=-0.22,
                    buttons=[
                        dict(
                            label="▶ Play",
                            method="animate",
                            args=[None, {"frame": {"duration": 450, "redraw": True}, "fromcurrent": True, "transition": {"duration": 350}}],
                        ),
                        dict(
                            label="⏸",
                            method="animate",
                            args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                        ),
                    ],
                )
            ],
            sliders=[
                dict(
                    active=T,
                    y=-0.19,
                    len=0.78,
                    x=0.20,
                    bgcolor="#292524",
                    bordercolor="#57534e",
                    tickcolor="#a8a29e",
                    currentvalue={"prefix": "Year: ", "font": {"size": 12, "color": "#fcd34d"}},
                    steps=[
                        dict(
                            method="animate",
                            args=[[str(last_year + i)], {"mode": "immediate", "frame": {"duration": 350, "redraw": True}}],
                            label=str(last_year + i),
                        )
                        for i in range(T + 1)
                    ],
                )
            ],
        )
        st.plotly_chart(fig_dist, width="stretch")

    # 1C. Yearly Spend vs Budget Bar Chart
    fig_spend = go.Figure()
    fig_spend.add_trace(
        go.Bar(
            x=years_cal,
            y=plan_spend / 1e6,
            name="MILP Optimised Spend ($M)",
            marker_color="#10b981",
            text=[f"${v/1e6:.2f}M" for v in plan_spend],
            textposition="outside",
        )
    )
    fig_spend.add_trace(
        go.Bar(
            x=years_cal,
            y=wf_spend / 1e6,
            name="Worst-First Spend ($M)",
            marker_color="rgba(251, 146, 60, 0.78)",
        )
    )
    fig_spend.add_hline(
        y=budget / 1e6,
        line_dash="dash",
        line_color="#fbbf24",
        annotation_text=f"Cap ${budget/1e6:.1f}M",
        annotation_position="top left",
        annotation_yshift=18,
    )
    fig_spend.update_layout(
        title=dict(text="Annual Spend ($M)", y=0.95, x=0.01),
        barmode="group",
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor=PLOT_BG,
        xaxis=dict(title="", dtick=1),
        yaxis=dict(title="$M", range=[0, max(budget, plan_spend.max(), wf_spend.max()) / 1e6 * 1.32], gridcolor=GRID_COLOR),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=350,
        margin=dict(l=45, r=20, t=75, b=40),
    )
    st.plotly_chart(fig_spend, width="stretch")

    # 1D. Filterable Action Schedule Table + CSV Export
    st.markdown("#### Interventions")
    act_rows = []
    for b in range(len(snap)):
        p = int(chosen[b])
        act_kind, act_yr = plans[p]
        if act_kind != "none":
            act_rows.append(
                dict(
                    bid=snap.bid.iloc[b],
                    action=act_kind,
                    plan_year=int(last_year + act_yr),
                    cost_usd=round(float(cost[b, p]), 2),
                    deck_area_m2=round(float(snap.area.iloc[b]), 1),
                    current_rating=int(snap.r.iloc[b]),
                    age_2022=int(snap.age.iloc[b]),
                    adt=int(snap.adt.iloc[b]),
                )
            )
    acts_df = pd.DataFrame(act_rows).merge(meta[["bid", "county", "design"]], on="bid", how="left")
    if len(acts_df):
        fc1, fc2, fc3 = st.columns([1, 1, 1.4])
        sel_act = fc1.multiselect("Action", ["repair", "replace"], default=["repair", "replace"])
        sel_yrs = fc2.multiselect("Year", sorted(acts_df["plan_year"].unique()), default=sorted(acts_df["plan_year"].unique()))
        search_bid = fc3.text_input("Search", placeholder="Bridge ID or county...")

        filt = acts_df[acts_df["action"].isin(sel_act) & acts_df["plan_year"].isin(sel_yrs)]
        if search_bid.strip():
            q = search_bid.strip().lower()
            filt = filt[
                filt["bid"].str.lower().str.contains(q, na=False)
                | filt["county"].fillna("").str.lower().str.contains(q, na=False)
            ]

        st.dataframe(
            filt.sort_values(["plan_year", "cost_usd"], ascending=[True, False]),
            width="stretch",
            hide_index=True,
            height=300,
        )
        st.download_button(
            "⬇️ Export CSV",
            filt.to_csv(index=False).encode("utf-8"),
            file_name="bridgedecay_plan_actions.csv",
            mime="text/csv",
        )
    else:
        st.info("No interventions under current budget.")


# ===========================================================================
# TAB 2: Animated Georgia Spatial Map
# ===========================================================================
with tab2:
    fleet_map = snap[["bid", "r", "age", "adt", "area"]].copy()
    fleet_map["action"] = [plans[int(p)][0] for p in chosen]
    fleet_map["plan_year"] = [int(last_year + plans[int(p)][1]) if plans[int(p)][1] > 0 else 0 for p in chosen]
    fleet_map["cost_usd"] = [float(cost[b, int(chosen[b])]) for b in range(len(snap))]
    fleet_map = fleet_map.merge(meta, on="bid", how="left").dropna(subset=["lat", "lon"])

    m_col1, m_col2 = st.columns([1.6, 1.0])
    with m_col1:
        treated = fleet_map[fleet_map["action"] != "none"].copy()
        if len(treated):
            treated["year_str"] = treated["plan_year"].astype(str)
            treated["marker_size"] = np.clip(np.sqrt(treated["area"]) * 0.45, 7, 22)
            treated = treated.sort_values("plan_year")

            fig_map = px.scatter_map(
                treated,
                lat="lat",
                lon="lon",
                color="action",
                size="marker_size",
                animation_frame="year_str",
                hover_name="bid",
                hover_data={
                    "county": True,
                    "design": True,
                    "r": True,
                    "age": True,
                    "cost_usd": ":,.0f",
                    "marker_size": False,
                    "lat": False,
                    "lon": False,
                },
                color_discrete_map={"repair": "#10b981", "replace": "#f59e0b"},
                zoom=5.7,
                center={"lat": 32.75, "lon": -83.45},
                map_style="carto-darkmatter",
                title="Animated Year-by-Year Intervention Rollout Across Georgia (Press ▶ Play)",
                height=520,
            )
            fig_map.update_layout(
                title=dict(text="Rollout by Year", y=0.97, x=0.01),
                paper_bgcolor=CARD_BG,
                margin=dict(l=10, r=10, t=50, b=10),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=0.97,
                    xanchor="left",
                    x=0.02,
                    bgcolor="rgba(15, 14, 13, 0.82)",
                    bordercolor="rgba(245, 158, 11, 0.3)",
                    borderwidth=1,
                ),
            )
            if fig_map.layout.updatemenus:
                fig_map.layout.updatemenus[0].update(
                    bgcolor="#292524", bordercolor="#f59e0b", font=dict(color="#fef3c7")
                )
            if fig_map.layout.sliders:
                fig_map.layout.sliders[0].update(
                    bgcolor="#292524", bordercolor="#57534e", font=dict(color="#fcd34d")
                )
            st.plotly_chart(fig_map, width="stretch")
        else:
            st.info("Increase budget to view scheduled bridge interventions on the map.")

    with m_col2:
        if len(treated):
            cty = (
                treated.groupby(["county", "action"])["cost_usd"]
                .sum()
                .reset_index()
            )
            top_counties = (
                cty.groupby("county")["cost_usd"].sum().nlargest(15).index
            )
            cty = cty[cty["county"].isin(top_counties)]
            fig_cty = px.bar(
                cty,
                y="county",
                x=cty["cost_usd"] / 1e6,
                color="action",
                orientation="h",
                color_discrete_map={"repair": "#10b981", "replace": "#f59e0b"},
                title="Top 15 Counties ($M)",
                labels={"x": "Total Allocation ($M)", "county": ""},
                template="plotly_dark",
                height=520,
            )
            fig_cty.update_layout(
                title=dict(text="Top 15 Counties ($M)", y=0.97, x=0.02),
                paper_bgcolor=CARD_BG,
                plot_bgcolor=PLOT_BG,
                yaxis=dict(categoryorder="total ascending"),
                margin=dict(l=10, r=15, t=48, b=72),
                legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_cty, width="stretch")


# ===========================================================================
# TAB 3: Deterioration Model & 2013-2022 Validation Backtest
# ===========================================================================
with tab3:
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        ages = np.linspace(0, 80, 81)
        med_adt = float(tr["adt"].median())
        lt_med = model.lt(np.full_like(ages, med_adt))
        P_age = model.step_matrices(ages, lt_med)

        fig_q = go.Figure()
        # Structural health spectrum (emerald -> lime -> gold -> amber -> copper -> crimson)
        palette = ["#10b981", "#84cc16", "#eab308", "#f59e0b", "#fb923c", "#ef4444"]
        for s in range(model.S - 1):
            fig_q.add_trace(
                go.Scatter(
                    x=ages,
                    y=P_age[:, s, s + 1] * 100.0,
                    mode="lines",
                    name=f"Rating {model.top - s} → {model.top - s - 1}",
                    line=dict(width=3, color=palette[s % len(palette)]),
                )
            )
        fig_q.update_layout(
            title=dict(text=f"Drop Rate vs Age (ADT {med_adt:,.0f})", y=0.96, x=0.01),
            template="plotly_dark",
            paper_bgcolor=CARD_BG,
            plot_bgcolor=PLOT_BG,
            xaxis=dict(title="Age (yr)", gridcolor=GRID_COLOR),
            yaxis=dict(title="Drop %/yr", gridcolor=GRID_COLOR),
            height=440,
            margin=dict(l=45, r=20, t=55, b=50),
        )
        st.plotly_chart(fig_q, width="stretch")

        my_df = pd.DataFrame(
            [
                {"Rating Transition": f"{r} → {r - 1}", "Mean Years at Age 40": round(yrs, 1)}
                for r, yrs in model.mean_years(age=40).items()
            ]
        )
        st.dataframe(my_df, width="stretch", hide_index=True)

    with d_col2:
        if len(val_df):
            fig_val = go.Figure()
            fig_val.add_trace(
                go.Scatter(
                    x=val_df["year"],
                    y=val_df["actual_poor_pct"],
                    mode="lines+markers",
                    name="Actual Poor %",
                    line=dict(color="#faf7f2", width=3.5),
                    marker=dict(size=8),
                )
            )
            fig_val.add_trace(
                go.Scatter(
                    x=val_df["year"],
                    y=val_df["B_maintenance_poor_pct"],
                    mode="lines+markers",
                    name="Model + Maintenance",
                    line=dict(color="#f59e0b", width=3, dash="dash"),
                )
            )
            fig_val.add_trace(
                go.Scatter(
                    x=val_df["year"],
                    y=val_df["A_donothing_poor_pct"],
                    mode="lines+markers",
                    name="Model Do-Nothing",
                    line=dict(color="#ef4444", width=2.5, dash="dot"),
                )
            )
            fig_val.add_trace(
                go.Scatter(
                    x=val_df["year"],
                    y=val_df["C_sqrt_poor_pct"],
                    mode="lines",
                    name="Sqrt-Matrix Baseline",
                    line=dict(color="#10b981", width=2, dash="dashdot"),
                )
            )
            fig_val.update_layout(
                title=dict(text="Backtest (2013–2022)", y=0.96, x=0.01),
                template="plotly_dark",
                paper_bgcolor=CARD_BG,
                plot_bgcolor=PLOT_BG,
                xaxis=dict(title="", dtick=1, gridcolor=GRID_COLOR),
                yaxis=dict(title="Poor %", gridcolor=GRID_COLOR),
                legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
                height=440,
                margin=dict(l=45, r=20, t=55, b=85),
            )
            st.plotly_chart(fig_val, width="stretch")

            st.dataframe(
                val_df[["year", "n_bridges", "actual_poor_pct", "B_maintenance_poor_pct", "MAE_pp_B", "MAE_pp_persistence"]].round(2),
                width="stretch",
                hide_index=True,
                height=240,
            )


# ===========================================================================
# TAB 4: Sensitivity & Task 5 (Indian State Design)
# ===========================================================================
with tab4:
    s_col1, s_col2 = st.columns([1.15, 1.0])
    with s_col1:
        if len(sens_df):
            melted = sens_df.melt(
                id_vars=["setting"],
                value_vars=["poor_y10_do_nothing", "poor_y10_worst_first", "poor_y10_optimised"],
                var_name="Strategy",
                value_name="Poor Bridges (Yr 10)",
            )
            melted["Strategy"] = melted["Strategy"].map(
                {
                    "poor_y10_do_nothing": "Do Nothing",
                    "poor_y10_worst_first": "Worst First",
                    "poor_y10_optimised": "MILP Optimised",
                }
            )
            fig_sens = px.bar(
                melted,
                x="setting",
                y="Poor Bridges (Yr 10)",
                color="Strategy",
                barmode="group",
                color_discrete_map={"Do Nothing": "#ef4444", "Worst First": "#fb923c", "MILP Optimised": "#10b981"},
                title="Sensitivity Sweep: Budget, Repair Jump & Horizon Weights",
                template="plotly_dark",
                height=450,
            )
            fig_sens.update_layout(
                title=dict(text="Sensitivity (Yr-10 Poor)", y=0.97, x=0.01),
                paper_bgcolor=CARD_BG,
                plot_bgcolor=PLOT_BG,
                xaxis=dict(title="", tickangle=-25),
                legend=dict(title="", orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
                margin=dict(l=45, r=20, t=88, b=80),
            )
            st.plotly_chart(fig_sens, width="stretch")
            st.dataframe(sens_df, width="stretch", hide_index=True)

    with s_col2:
        st.markdown("#### 🇮🇳 India Rollout (3,000 Bridges)")
        steps_t5 = [
            ("1. Georgia Prior", "Scale logits for monsoon, chloride, and axle load."),
            ("2. Partial Pooling", "Group by material × age × climate zone."),
            ("3. Risk Triage", "Inspect highest P(poor) × consequence first."),
            ("4. Standard Rubric", "IRC/IBMS 0–9 scale + date stamps + photos."),
            ("5. Irregular Gaps", "Exact P(a)…P(a+k−1) multi-step likelihood."),
            ("6. Phased MILP", "Safety triage Round 1 → MILP Round 2+."),
        ]
        for title, desc in steps_t5:
            _html(
                f"""
                <div class="design-card">
                  <div style="font-weight:700; color:#fcd34d; font-size:0.92rem;">{title}</div>
                  <div style="color:#d6d3d1; font-size:0.84rem; margin-top:3px;">{desc}</div>
                </div>
                """
            )
