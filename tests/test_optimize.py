import itertools
import numpy as np
from bridgedecay.optimize import solve, evaluate, check_budget


def test_matches_bruteforce():
    rng = np.random.default_rng(1)
    B = 6
    plans = [("none", 0), ("repair", 1), ("repair", 2)]
    base = rng.uniform(0.3, 0.9, B)
    obj = np.c_[base, base * rng.uniform(0.2, 0.7, B), base * rng.uniform(0.2, 0.7, B)]
    cost = np.c_[np.zeros(B), rng.uniform(1, 3, B), rng.uniform(1, 3, B)] * 1e3
    budget, T = 4e3, 2
    chosen, _ = solve(obj, cost, plans, budget, T, "annual", time_limit=20)
    got = obj[np.arange(B), chosen].sum()
    best = np.inf
    for combo in itertools.product(range(3), repeat=B):
        spend = [sum(cost[b, p] for b, p in enumerate(combo) if plans[p][1] == t) for t in (1, 2)]
        if max(spend) <= budget:
            best = min(best, sum(obj[b, p] for b, p in enumerate(combo)))
    assert abs(got - best) < 1e-6


def test_budget_check_passes():
    plans = [("none", 0), ("repair", 1), ("replace", 2)]
    Ppoor = np.ones((2, 3, 2))
    cost = np.array([[0.0, 100.0, 300.0], [0.0, 150.0, 400.0]])
    chosen = np.array([1, 2])
    _, spend = evaluate(chosen, Ppoor, cost, plans)
    check_budget(spend, 400.0, "annual")
    check_budget(spend, 250.0, "cumulative")
