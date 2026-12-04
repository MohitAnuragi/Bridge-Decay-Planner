import numpy as np
import pandas as pd
from scipy.linalg import sqrtm
from .config import n_states
from .model import MarkovDeterioration
from .forecast import forecast
from .interventions import repair_matrix, maintenance_matrix
from . import plots


def sqrt_matrix(train, S, top=9):
    """Baseline: empirical 2-year matrix -> matrix square root."""
    t = train[(train.gap == 2) & (train.type == "det")]
    C = np.zeros((S, S))
    for a, b in zip(np.clip(top - t.from_r, 0, S - 1), np.clip(top - t.to_r, 0, S - 1)):
        C[a, b] += 1
    rs = C.sum(1)
    P2 = C / np.where(rs == 0, 1, rs)[:, None]
    P2[rs == 0] = np.eye(S)[rs == 0]
    Y = np.clip(np.real(sqrtm(P2)), 0, None)
    row_sums = Y.sum(1, keepdims=True)
    return Y / np.where(row_sums == 0, 1.0, row_sums)


def run_validation(panel, tr, cfg, outdir):
    end = cfg["model"]["train_end_year"]
    S = n_states(cfg)
    poor_idx = 9 - cfg["model"]["poor_threshold"]
    train = tr[tr.year2 <= end]
    m = MarkovDeterioration(S, cfg["model"]["max_gap_years"]).fit(train)
    R = repair_matrix(train, S, cfg["plan"]["default_repair_jump"])
    U = maintenance_matrix(train, S, R)
    Y = sqrt_matrix(train, S)

    snap = panel[panel.year == end].drop_duplicates("bid").set_index("bid")
    ids = snap.index
    dist0 = np.zeros((len(ids), S))
    dist0[np.arange(len(ids)), np.clip(9 - snap.r.values, 0, S - 1)] = 1.0
    age0 = snap.age.values.astype(float)
    lt = m.lt(snap.adt.values)
    T = 10
    fa = forecast(m, dist0, age0, lt, T)  # A: do-nothing
    fb = forecast(m, dist0, age0, lt, T, U)  # B: + historical maintenance
    fc, d = [], dist0.copy()  # C: sqrt-matrix baseline
    for _ in range(T):
        d = d @ Y
        fc.append(d.copy())

    rows, years, A, PA, PB, PC = [], [], [], [], [], []
    for y in range(1, T + 1):
        cal = end + y
        cur = panel[(panel.year == cal) & panel.bid.isin(ids)].drop_duplicates("bid").set_index("bid")
        cur = cur[cur.year_built == snap.year_built.reindex(cur.index)]  # drop replaced bridges
        if len(cur) == 0:
            continue
        pos = ids.get_indexer(cur.index)
        act = np.bincount(np.clip(9 - cur.r.values, 0, S - 1), minlength=S) / len(cur)
        pa, pb, pc = fa[y - 1][pos].mean(0), fb[y - 1][pos].mean(0), fc[y - 1][pos].mean(0)
        pers = dist0[pos].mean(0)
        rows.append(
            dict(
                year=cal,
                n_bridges=len(cur),
                actual_poor_pct=act[poor_idx:].sum() * 100,
                A_donothing_poor_pct=pa[poor_idx:].sum() * 100,
                B_maintenance_poor_pct=pb[poor_idx:].sum() * 100,
                C_sqrt_poor_pct=pc[poor_idx:].sum() * 100,
                MAE_pp_A=np.abs(pa - act).mean() * 100,
                MAE_pp_B=np.abs(pb - act).mean() * 100,
                MAE_pp_C=np.abs(pc - act).mean() * 100,
                MAE_pp_persistence=np.abs(pers - act).mean() * 100,
            )
        )
        years.append(cal)
        A.append(act)
        PA.append(pa)
        PB.append(pb)
        PC.append(pc)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(f"{outdir}/validation_metrics.csv", index=False)
    if years:
        plots.forecast_vs_actual(years, A, PA, PB, PC, poor_idx, f"{outdir}/forecast_vs_actual.png")
    print(metrics.round(2).to_string(index=False))
    return metrics
