import numpy as np


def do_nothing(Ppoor):
    return Ppoor[:, 0, :].sum(0)


def worst_first(model, dist0, age0, lt, area, cfg, R, poor_idx, act_below=7.0):
    """Each year: sort bridges by lowest expected rating; replace if likely poor and
    affordable, else repair, until the year's money runs out."""
    T = cfg["plan"]["horizon"]
    S = model.S
    c_rep, c_new = cfg["costs"]["repair_per_m2"], cfg["costs"]["replace_per_m2"]
    budget = cfg["costs"]["annual_budget"]
    carry = cfg["costs"]["budget_mode"] == "cumulative"
    dist, age = dist0.copy(), np.asarray(age0, float).copy()
    e0 = np.zeros(S)
    e0[0] = 1.0
    ratings = model.top - np.arange(S)
    spend, poor, left = [], [], 0.0
    for _ in range(T):
        left = left + budget if carry else budget
        er = dist @ ratings
        pp = dist[:, poor_idx:].sum(1)
        spent = 0.0
        for b in np.argsort(er, kind="stable"):
            if er[b] >= act_below:
                break
            rep, new = area[b] * c_rep, area[b] * c_new
            if pp[b] >= 0.5 and new <= left - spent:
                dist[b] = e0
                age[b] = 0.0
                spent += new
            elif rep <= left - spent:
                dist[b] = dist[b] @ R
                spent += rep
        left -= spent
        dist = np.einsum("bs,bst->bt", dist, model.step_matrices(age, lt))
        age += 1.0
        spend.append(spent)
        poor.append(dist[:, poor_idx:].sum())
    return np.array(spend), np.array(poor)
