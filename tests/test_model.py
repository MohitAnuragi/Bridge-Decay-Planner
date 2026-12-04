import numpy as np
import pandas as pd
from bridgedecay.model import MarkovDeterioration
from bridgedecay.forecast import forecast


def test_rows_sum_to_one():
    m = MarkovDeterioration(7, 3)
    m.theta = np.r_[np.full(6, -2.0), 0.5, 0.2]
    P = m.step_matrices(np.array([10.0, 50.0]), np.array([0.0, 1.0]))
    assert np.allclose(P.sum(2), 1.0)


def test_forecast_sums_to_one():
    m = MarkovDeterioration(7, 3)
    m.theta = np.r_[np.full(6, -2.0), 0.5, 0.2]
    dist0 = np.eye(7)[:3]
    out = forecast(m, dist0, np.array([10.0, 20.0, 30.0]), np.array([0.0, 0.5, -0.5]), T=5)
    assert len(out) == 5
    for d in out:
        assert np.allclose(d.sum(1), 1.0)
        assert (d >= 0).all()


def test_parameter_recovery():
    rng = np.random.default_rng(0)
    S, N = 7, 6000
    true = np.array([-3.0, -2.8, -2.5, -2.2, -1.9, -1.6, 0.8, 0.3])
    x = rng.normal(7, 1.5, N)
    lt = (x - x.mean()) / x.std()
    age0 = rng.integers(0, 60, N)
    s0 = rng.integers(0, S - 1, N)
    k = rng.integers(1, 4, N)
    gen = MarkovDeterioration(S, 3)
    gen.theta = true
    s = s0.copy()
    for step in range(3):
        P = gen.step_matrices(age0 + step, lt)
        q = np.where(s < S - 1, P[np.arange(N), s, np.minimum(s + 1, S - 1)], 0.0)
        drop = (rng.random(N) < q) & (k > step)
        s = np.where(drop, np.minimum(s + 1, S - 1), s)
    tr = pd.DataFrame(
        dict(from_r=9 - s0, to_r=9 - s, gap=k, age=age0, adt=np.expm1(x), type="det")
    )
    fit = MarkovDeterioration(S, 3).fit(tr)
    assert np.allclose(fit.theta, true, atol=0.5)
