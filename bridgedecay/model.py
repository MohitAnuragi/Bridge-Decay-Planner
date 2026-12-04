import pickle
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class MarkovDeterioration:
    """Bidiagonal Markov chain. State index s = top - rating (0 = rating 9).
    Yearly drop probability q_i = sigmoid(alpha_i + beta*age/50 + gamma*z(log1p(adt)))
    theta = [alpha_0..alpha_{S-2}, beta, gamma]; last state is absorbing."""

    def __init__(self, S=7, kmax=4, top=9):
        self.S, self.kmax, self.top = S, kmax, top
        self.theta = None
        self.mu, self.sd = 0.0, 1.0
        self.n_impossible = 0
        self.nobs = 0
        self.converged = False

    def lt(self, adt):
        return (np.log1p(np.asarray(adt, float)) - self.mu) / self.sd

    def step_matrices(self, age, lt, theta=None):
        th = self.theta if theta is None else theta
        S = self.S
        a, b, g = th[: S - 1], th[S - 1], th[S]
        age, lt = np.asarray(age, float), np.asarray(lt, float)
        q = expit(a[None, :] + b * age[:, None] / 50.0 + g * lt[:, None])
        P = np.zeros((len(age), S, S))
        i = np.arange(S - 1)
        P[:, i, i] = 1.0 - q
        P[:, i, i + 1] = q
        P[:, S - 1, S - 1] = 1.0
        return P

    def prepare(self, tr, fit_scaler=True):
        t = tr[(tr.type == "det") & (tr.gap <= self.kmax)]
        i = np.clip(self.top - t.from_r.values, 0, self.S - 1)
        j = np.clip(self.top - t.to_r.values, 0, self.S - 1)
        k = t.gap.values
        self.n_impossible = int(((j - i) > k).sum())  # more drops than years
        ok = (i < self.S - 1) & ((j - i) <= k)
        if fit_scaler:
            x = np.log1p(t.adt.values)
            self.mu = float(x.mean()) if len(x) else 0.0
            sd = float(x.std()) if len(x) else 1.0
            self.sd = sd if sd > 0 else 1.0
        return dict(
            i=i[ok],
            j=j[ok],
            k=k[ok],
            age=t.age.values[ok].astype(float),
            lt=self.lt(t.adt.values[ok]),
        )

    def nll(self, th, X):
        """Exact multi-step negative log-likelihood: P(a) P(a+1) ... P(a+k-1)."""
        N, S = len(X["i"]), self.S
        M = np.tile(np.eye(S), (N, 1, 1))
        for s in range(self.kmax):
            P = self.step_matrices(X["age"] + s, X["lt"], th)
            M = np.where((X["k"] > s)[:, None, None], M @ P, M)
        p = M[np.arange(N), X["i"], X["j"]]
        return -np.log(np.clip(p, 1e-12, None)).sum()

    def fit(self, tr, l2=1e-3):
        X = self.prepare(tr)
        x0 = np.r_[np.full(self.S - 1, -2.2), 0.0, 0.0]
        f = lambda th: self.nll(th, X) + l2 * np.sum(th[self.S - 1 :] ** 2)
        res = minimize(f, x0, method="L-BFGS-B", options={"maxiter": 500})
        self.theta, self.nobs, self.converged = res.x, len(X["i"]), bool(res.success)
        return self

    def mean_years(self, age=40, adt=None):
        lt = [0.0] if adt is None else self.lt([adt])
        P = self.step_matrices([age], lt)[0]
        q = np.array([P[s, s + 1] for s in range(self.S - 1)])
        return {self.top - s: float(1.0 / max(q[s], 1e-12)) for s in range(self.S - 1)}

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path):
        m = cls()
        with open(path, "rb") as f:
            m.__dict__.update(pickle.load(f))
        return m
