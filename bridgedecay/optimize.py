import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from .interventions import simulate_plan


def plan_list(T):
    return [("none", 0)] + [(a, t) for a in ("repair", "replace") for t in range(1, T + 1)]


def build_plan_tables(model, dist0, age0, lt, cfg, R, poor_idx):
    T = cfg["plan"]["horizon"]
    plans = plan_list(T)
    Ppoor = np.zeros((len(dist0), len(plans), T))
    for p, (a, t) in enumerate(plans):
        Ppoor[:, p, :] = simulate_plan(model, dist0, age0, lt, a, t, T, R, poor_idx)
    return plans, Ppoor


def cost_matrix(plans, area, c_rep, c_new):
    unit = np.array([0.0 if a == "none" else (c_rep if a == "repair" else c_new) for a, _ in plans])
    return area[:, None] * unit[None, :]


def year_weights(cfg):
    T = cfg["plan"]["horizon"]
    w = np.zeros(T)
    if cfg["plan"]["year_weights"] != "last_only":
        w[:] = 0.05
    w[-1] = 1.0
    return w


def solve(obj, cost, plans, budget, T, mode="annual", time_limit=300, gap=1e-3, scale=1e3):
    """Multiple-choice knapsack as MILP. obj, cost: (B, P). Plan 0 must be 'none'."""
    B, P = obj.shape
    yr = np.array([t for _, t in plans])
    keep = obj < obj[:, [0]] - 1e-9  # prune plans that do not beat 'none'
    keep[:, 0] = True
    b_idx, p_idx = np.nonzero(keep)
    nv = len(b_idx)
    c = obj[b_idx, p_idx]
    cs = cost[b_idx, p_idx] / scale
    y = yr[p_idx]

    A1 = sp.csr_matrix((np.ones(nv), (b_idx, np.arange(nv))), shape=(B, nv))
    rows, cols, vals = [], [], []
    for tau in range(1, T + 1):
        sel = np.nonzero((y >= 1) & ((y == tau) if mode == "annual" else (y <= tau)))[0]
        rows.append(np.full(len(sel), tau - 1, dtype=int))
        cols.append(sel)
        vals.append(cs[sel])
    A2 = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(T, nv),
    )
    ub = np.array([budget / scale * (1 if mode == "annual" else tau) for tau in range(1, T + 1)])

    res = milp(
        c,
        constraints=[LinearConstraint(A1, 1, 1), LinearConstraint(A2, -np.inf, ub)],
        integrality=np.ones(nv),
        bounds=Bounds(0, 1),
        options={"time_limit": time_limit, "mip_rel_gap": gap},
    )
    if res.x is None:
        raise RuntimeError(res.message)
    chosen = np.zeros(B, int)
    on = res.x > 0.5
    chosen[b_idx[on]] = p_idx[on]
    return chosen, res


def evaluate(chosen, Ppoor, cost, plans):
    B, _, T = Ppoor.shape
    ar = np.arange(B)
    poor_curve = Ppoor[ar, chosen, :].sum(0)
    yr = np.array([t for _, t in plans])[chosen]
    spend = np.bincount(yr, weights=cost[ar, chosen], minlength=T + 1)[1:]
    return poor_curve, spend


def check_budget(spend, budget, mode):
    T = len(spend)
    if mode == "annual":
        assert (spend <= budget + 1e-6).all(), "annual budget exceeded"
    else:
        assert (np.cumsum(spend) <= budget * np.arange(1, T + 1) + 1e-6).all(), "cumulative budget exceeded"
