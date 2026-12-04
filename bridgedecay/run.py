import argparse
import copy
import json
import os
import numpy as np
import pandas as pd
from .config import load_config, n_states
from . import ingest, clean, validate, plots
from .model import MarkovDeterioration
from .interventions import repair_matrix
from .optimize import build_plan_tables, cost_matrix, year_weights, solve, evaluate, check_budget
from .baseline import do_nothing, worst_first


def P(cfg, name):
    return os.path.join(cfg["data"]["processed_dir"], name)


def step_ingest(cfg):
    ingest.load_raw(cfg).to_parquet(P(cfg, "raw_all.parquet"))


def step_clean(cfg):
    raw = pd.read_parquet(P(cfg, "raw_all.parquet"))
    panel, obs, funnel = clean.build_panel(raw, cfg)
    tr = clean.build_transitions(obs)
    panel.to_parquet(P(cfg, "panel.parquet"))
    tr.to_parquet(P(cfg, "transitions.parquet"))
    report = clean.cleaning_report(funnel, tr)
    with open(P(cfg, "cleaning_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(report["funnel"], report["transition_types"])


def step_fit(cfg):
    tr = pd.read_parquet(P(cfg, "transitions.parquet"))
    m = MarkovDeterioration(n_states(cfg), cfg["model"]["max_gap_years"]).fit(tr)
    m.save(P(cfg, "model.pkl"))
    print("converged:", m.converged, "obs:", m.nobs, "excluded impossible:", m.n_impossible)
    print("theta:", np.round(m.theta, 3))
    print(
        "mean years per rating (typical bridge, age 40):",
        {k: round(v, 1) for k, v in m.mean_years().items()},
    )
    out = os.path.join(cfg["data"]["out_dir"], "model")
    os.makedirs(out, exist_ok=True)
    adt_vals = tr["adt"].dropna()
    if len(adt_vals):
        q = {
            "p10": float(adt_vals.quantile(0.10)),
            "median": float(adt_vals.quantile(0.50)),
            "p90": float(adt_vals.quantile(0.90)),
        }
        plots.drop_probabilities(m, q, os.path.join(out, "drop_probabilities.png"))


def step_validate(cfg):
    panel = pd.read_parquet(P(cfg, "panel.parquet"))
    tr = pd.read_parquet(P(cfg, "transitions.parquet"))
    out = os.path.join(cfg["data"]["out_dir"], "validation")
    os.makedirs(out, exist_ok=True)
    validate.run_validation(panel, tr, cfg, out)


def initial_state(panel, S):
    last = panel.year.max()
    snap = panel[panel.year == last].drop_duplicates("bid").reset_index(drop=True)
    dist0 = np.zeros((len(snap), S))
    dist0[np.arange(len(snap)), np.clip(9 - snap.r.values, 0, S - 1)] = 1.0
    return snap, dist0, int(last)


def step_plan(cfg):
    panel = pd.read_parquet(P(cfg, "panel.parquet"))
    tr = pd.read_parquet(P(cfg, "transitions.parquet"))
    m = MarkovDeterioration.load(P(cfg, "model.pkl"))
    S = n_states(cfg)
    poor_idx = 9 - cfg["model"]["poor_threshold"]
    T = cfg["plan"]["horizon"]
    snap, dist0, last = initial_state(panel, S)
    age0 = snap.age.values.astype(float)
    lt = m.lt(snap.adt.values)
    area = snap.area.values.astype(float)
    R = repair_matrix(tr, S, cfg["plan"]["default_repair_jump"])
    c = cfg["costs"]

    plans, Ppoor = build_plan_tables(m, dist0, age0, lt, cfg, R, poor_idx)
    cost = cost_matrix(plans, area, c["repair_per_m2"], c["replace_per_m2"])
    obj = Ppoor @ year_weights(cfg)
    chosen, res = solve(
        obj,
        cost,
        plans,
        c["annual_budget"],
        T,
        c["budget_mode"],
        cfg["plan"]["solver_time_limit_s"],
        cfg["plan"]["mip_gap"],
    )
    plan_poor, plan_spend = evaluate(chosen, Ppoor, cost, plans)
    check_budget(plan_spend, c["annual_budget"], c["budget_mode"])
    dn = do_nothing(Ppoor)
    wf_spend, wf_poor = worst_first(m, dist0, age0, lt, area, cfg, R, poor_idx)

    out = os.path.join(cfg["data"]["out_dir"], "plan")
    os.makedirs(out, exist_ok=True)
    acts = [
        dict(
            bid=snap.bid.iloc[b],
            action=plans[p][0],
            year=last + plans[p][1],
            cost=float(cost[b, p]),
            deck_area_m2=float(area[b]),
            current_rating=int(snap.r.iloc[b]),
        )
        for b, p in enumerate(chosen)
        if p != 0
    ]
    pd.DataFrame(acts).to_csv(f"{out}/plan_actions.csv", index=False)
    pd.DataFrame(
        dict(
            year=last + np.arange(1, T + 1),
            plan_cost=plan_spend,
            worst_first_cost=wf_spend,
            plan_poor=plan_poor,
            worst_first_poor=wf_poor,
            do_nothing_poor=dn,
        )
    ).to_csv(f"{out}/yearly_summary.csv", index=False)
    summary = dict(
        n_bridges=int(len(snap)),
        poor_year10_do_nothing=float(dn[-1]),
        poor_year10_worst_first=float(wf_poor[-1]),
        poor_year10_optimised=float(plan_poor[-1]),
        total_cost_plan=float(plan_spend.sum()),
        total_cost_worst_first=float(wf_spend.sum()),
        solver_status=str(res.message),
    )
    with open(f"{out}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(summary)
    plots.poor_curves(dn, wf_poor, plan_poor, f"{out}/poor_curves.png")
    plots.spend_bars(plan_spend, wf_spend, c["annual_budget"], f"{out}/yearly_spend.png")
    np.savez(
        f"{out}/plan_inputs.npz",
        Ppoor=Ppoor,
        area=area,
        dist0=dist0,
        age0=age0,
        lt=lt,
        R=R,
        plan_year=np.array([t for _, t in plans]),
        plan_kind=np.array([a for a, _ in plans]),
    )


def step_sensitivity(cfg):
    """Run sensitivity analysis across budgets, repair jumps, and year weights."""
    panel = pd.read_parquet(P(cfg, "panel.parquet"))
    tr = pd.read_parquet(P(cfg, "transitions.parquet"))
    m = MarkovDeterioration.load(P(cfg, "model.pkl"))
    S = n_states(cfg)
    poor_idx = 9 - cfg["model"]["poor_threshold"]
    T = cfg["plan"]["horizon"]
    snap, dist0, _ = initial_state(panel, S)
    age0 = snap.age.values.astype(float)
    lt = m.lt(snap.adt.values)
    area = snap.area.values.astype(float)
    base_budget = cfg["costs"]["annual_budget"]

    rows = []

    def _eval(label, scfg, R_mat, Ppoor_mat):
        c = scfg["costs"]
        cost = cost_matrix(plans, area, c["repair_per_m2"], c["replace_per_m2"])
        obj = Ppoor_mat @ year_weights(scfg)
        chosen, _ = solve(
            obj,
            cost,
            plans,
            c["annual_budget"],
            T,
            c["budget_mode"],
            scfg["plan"]["solver_time_limit_s"],
            scfg["plan"]["mip_gap"],
        )
        plan_poor, plan_spend = evaluate(chosen, Ppoor_mat, cost, plans)
        check_budget(plan_spend, c["annual_budget"], c["budget_mode"])
        dn = do_nothing(Ppoor_mat)
        wf_spend, wf_poor = worst_first(m, dist0, age0, lt, area, scfg, R_mat, poor_idx)
        rows.append(
            dict(
                setting=label,
                annual_budget=c["annual_budget"],
                repair_jump=scfg["plan"]["default_repair_jump"],
                year_weights=scfg["plan"]["year_weights"],
                poor_y10_do_nothing=round(float(dn[-1]), 2),
                poor_y10_worst_first=round(float(wf_poor[-1]), 2),
                poor_y10_optimised=round(float(plan_poor[-1]), 2),
                total_cost_plan=round(float(plan_spend.sum()), 2),
                total_cost_wf=round(float(wf_spend.sum()), 2),
            )
        )

    # Baseline repair matrix
    R_base = repair_matrix(tr, S, cfg["plan"]["default_repair_jump"])
    plans, Ppoor_base = build_plan_tables(m, dist0, age0, lt, cfg, R_base, poor_idx)

    for mult in (0.5, 1.0, 2.0):
        scfg = copy.deepcopy(cfg)
        scfg["costs"]["annual_budget"] = base_budget * mult
        _eval(f"budget_x{mult:g}", scfg, R_base, Ppoor_base)

    for jump in (1, 2, 3):
        scfg = copy.deepcopy(cfg)
        scfg["plan"]["default_repair_jump"] = jump
        # Force uniform jump for sensitivity comparison
        R_j = np.zeros((S, S))
        for s in range(S):
            R_j[s, max(s - jump, 0)] = 1.0
        _, Ppoor_j = build_plan_tables(m, dist0, age0, lt, scfg, R_j, poor_idx)
        _eval(f"repair_jump_{jump}", scfg, R_j, Ppoor_j)

    scfg = copy.deepcopy(cfg)
    scfg["plan"]["year_weights"] = "uniform_small"
    _eval("year_weights_uniform_small", scfg, R_base, Ppoor_base)

    out = os.path.join(cfg["data"]["out_dir"], "plan")
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/sensitivity.csv", index=False)
    print(df.to_string(index=False))


STEPS = dict(
    ingest=step_ingest,
    clean=step_clean,
    fit=step_fit,
    validate=step_validate,
    plan=step_plan,
)
ALL_STEPS = dict(**STEPS, sensitivity=step_sensitivity)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=list(ALL_STEPS) + ["all"])
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    np.random.seed(cfg["seed"])
    os.makedirs(cfg["data"]["processed_dir"], exist_ok=True)
    to_run = list(STEPS) if a.step == "all" else [a.step]
    for name in to_run:
        print(f"\n=== {name} ===")
        ALL_STEPS[name](cfg)
