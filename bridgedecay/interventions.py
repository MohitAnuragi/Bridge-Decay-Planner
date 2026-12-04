import numpy as np


def repair_matrix(tr, S, default_jump=2, top=9):
    """Deterministic repair: state s -> s - jump (rating up). Jump per rating =
    median upward jump among detected repair events, clipped to 1..4."""
    ev = tr[tr.type == "repair"]
    if len(ev):
        med = (ev.to_r - ev.from_r).groupby(ev.from_r).median().round().clip(1, 4)
    else:
        med = {}
    R = np.zeros((S, S))
    for s in range(S):
        jump = int(med.get(top - s, default_jump))
        R[s, max(s - jump, 0)] = 1.0
    return R


def maintenance_matrix(tr, S, R, top=9):
    """Average yearly chance that a bridge at each rating gets repaired (from history)."""
    U = np.eye(S)
    expo = tr.groupby("from_r")["gap"].sum()
    reps = tr[tr.type == "repair"].groupby("from_r").size()
    for s in range(1, S):
        r = top - s
        rate = float(reps.get(r, 0)) / max(float(expo.get(r, 0)), 1.0)
        rate = min(max(rate, 0.0), 1.0)
        tgt = int(np.argmax(R[s]))
        U[s, s] -= rate
        U[s, tgt] += rate
    return U


def simulate_plan(model, dist0, age0, lt, action, t_act, T, R, poor_idx):
    """P(poor at end of each year) for every bridge under one plan. Returns (B, T).
    Action happens at the START of year t_act (1-indexed)."""
    B, S = dist0.shape
    dist, age = dist0.copy(), np.asarray(age0, float).copy()
    out = np.zeros((B, T))
    e0 = np.zeros(S)
    e0[0] = 1.0
    for y in range(1, T + 1):
        if action == "repair" and y == t_act:
            dist = dist @ R
        elif action == "replace" and y == t_act:
            dist = np.tile(e0, (B, 1))
            age = np.zeros(B)
        P = model.step_matrices(age, lt)
        dist = np.einsum("bs,bst->bt", dist, P)
        age = age + 1.0
        out[:, y - 1] = dist[:, poor_idx:].sum(1)
    return out
