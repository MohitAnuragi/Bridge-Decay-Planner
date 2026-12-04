import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def forecast_vs_actual(years, actual, pa, pb, pc, poor_idx, path):
    actual, pa, pb, pc = (np.array(v) for v in (actual, pa, pb, pc))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for s in range(poor_idx):
        ax[0].plot(years, actual[:, s] * 100, color=f"C{s}", label=f"rating {9 - s} actual")
        ax[0].plot(years, pb[:, s] * 100, "--", color=f"C{s}")
    ax[0].set_title("Share of bridges per rating (solid = actual, dashed = model + maintenance)")
    ax[0].set_xlabel("year")
    ax[0].set_ylabel("% of bridges")
    ax[0].legend(fontsize=7)

    ax[1].plot(years, actual[:, poor_idx:].sum(1) * 100, "k", lw=2, label="actual")
    ax[1].plot(years, pa[:, poor_idx:].sum(1) * 100, "r--", label="model: do-nothing")
    ax[1].plot(years, pb[:, poor_idx:].sum(1) * 100, "b--", label="model: + maintenance")
    ax[1].plot(years, pc[:, poor_idx:].sum(1) * 100, "g:", label="sqrt-matrix baseline")
    ax[1].set_title("Poor bridges (rating <= 4)")
    ax[1].set_xlabel("year")
    ax[1].set_ylabel("%")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def poor_curves(dn, wf, opt, path):
    yrs = np.arange(1, len(dn) + 1)
    plt.figure(figsize=(7, 4.5))
    plt.plot(yrs, dn, "r-o", label="do nothing")
    plt.plot(yrs, wf, "orange", marker="s", label="fix worst first")
    plt.plot(yrs, opt, "g-^", label="optimised plan")
    plt.xlabel("year of plan")
    plt.ylabel("expected number of poor bridges")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def spend_bars(plan_spend, wf_spend, budget, path):
    yrs = np.arange(1, len(plan_spend) + 1)
    w = 0.4
    plt.figure(figsize=(7, 4.5))
    plt.bar(yrs - w / 2, plan_spend, w, label="optimised plan", color="g")
    plt.bar(yrs + w / 2, wf_spend, w, label="fix worst first", color="orange")
    plt.axhline(budget, color="k", ls="--", label="annual budget")
    plt.xlabel("year of plan")
    plt.ylabel("spend")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def drop_probabilities(model, adt_quantiles, path):
    """Plot yearly drop probability q_i vs age for median and low/high ADT."""
    ages = np.linspace(0, 80, 81)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    med_lt = model.lt(np.full_like(ages, adt_quantiles["median"]))
    P = model.step_matrices(ages, med_lt)
    for s in range(model.S - 1):
        ax[0].plot(ages, P[:, s, s + 1] * 100, label=f"rating {model.top - s} -> {model.top - s - 1}")
    ax[0].set_title("Yearly drop probability vs age (median ADT)")
    ax[0].set_xlabel("age (years)")
    ax[0].set_ylabel("drop probability (%)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    s_mid = min(3, model.S - 2)  # rating 6 -> 5
    for label, val in adt_quantiles.items():
        lt_arr = model.lt(np.full_like(ages, val))
        P_q = model.step_matrices(ages, lt_arr)
        ax[1].plot(ages, P_q[:, s_mid, s_mid + 1] * 100, label=f"{label} ADT ({val:,.0f})")
    ax[1].set_title(f"Rating {model.top - s_mid} -> {model.top - s_mid - 1} by ADT")
    ax[1].set_xlabel("age (years)")
    ax[1].set_ylabel("drop probability (%)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
