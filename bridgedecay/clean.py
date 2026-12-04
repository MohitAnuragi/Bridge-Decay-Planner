import numpy as np
import pandas as pd

NUM = [
    "year",
    "year_built",
    "adt",
    "len_m",
    "width_m",
    "deck",
    "sup",
    "sub",
    "year_recon",
]

# FHWA Item 43A text labels (InfoBridge) -> numeric code
MATERIAL_TEXT_TO_CODE = {
    "concrete": 1,
    "concrete continuous": 2,
    "steel": 3,
    "steel continuous": 4,
    "prestressed concrete": 5,
    "prestressed concrete continuous": 6,
    "wood or timber": 7,
    "masonry": 8,
    "aluminum, wrought iron or cast iron": 9,
    "other material main or n/a (no other span)": 0,
    "other": 0,
}


def parse_kind(col):
    """Parse Item 43A material codes whether numeric ('5') or InfoBridge text."""
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().any():
        mapped = col.astype(str).str.strip().str.lower().map(MATERIAL_TEXT_TO_CODE)
        return num.fillna(mapped)
    return col.astype(str).str.strip().str.lower().map(MATERIAL_TEXT_TO_CODE)


def parse_insp_date(col):
    """Item 90 is MMYY stored as a number (0615 -> 615). Returns decimal year."""
    v = pd.to_numeric(col, errors="coerce")
    mm = v // 100
    yy = v % 100
    valid = v.notna() & (mm >= 1) & (mm <= 12)
    year = np.where(yy >= 50, 1900 + yy, 2000 + yy)
    return pd.Series(
        np.where(valid, year + (mm - 1) / 12.0, np.nan),
        index=col.index,
        dtype=float,
    )


def build_panel(raw, cfg):
    funnel = {"raw rows": int(len(raw))}
    df = raw.copy()
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["kind"] = parse_kind(df["kind"])
    df["bid"] = df["bid"].astype(str).str.strip()

    df = df[df["kind"].isin(cfg["bridge_type"]["material_codes"])]
    funnel["assigned bridge type"] = int(len(df))

    df = df.dropna(subset=["deck", "sup", "sub"])  # 'N' became NaN
    df = df[(df[["deck", "sup", "sub"]] >= 0).all(axis=1)]
    df = df[(df[["deck", "sup", "sub"]] <= 9).all(axis=1)]
    funnel["valid ratings"] = int(len(df))

    df = df[(df.year_built > 1800) & (df.len_m > 0) & (df.width_m > 0)]
    funnel["valid build year & geometry"] = int(len(df))

    df["r"] = df[["deck", "sup", "sub"]].min(axis=1).astype(int)  # the state
    df["area"] = df.len_m * df.width_m  # m2
    df["age"] = df.year - df.year_built
    df = df[df.age >= 0]
    funnel["age >= 0"] = int(len(df))

    med = df.loc[df.adt > 0, "adt"].median()
    if pd.isna(med):
        med = 1000.0
    df["adt"] = df["adt"].where(df.adt > 0, med)
    df["year_recon"] = df["year_recon"].fillna(0)

    df["t_insp"] = parse_insp_date(df["insp_date"])
    miss = df["t_insp"].isna().mean() if len(df) else 0.0
    if miss > 0.2:
        print(
            f"WARNING: {miss:.0%} of inspection dates missing; falling back to file year. "
            "Stable ratings may be over-represented."
        )
    df["t_insp"] = df["t_insp"].fillna(df["year"] + 0.5)

    df = df.sort_values(["bid", "year"]).drop_duplicates(["bid", "year"], keep="last")
    # new life segment whenever year_built changes (= replaced bridge)
    df["seg"] = df.groupby("bid")["year_built"].transform(
        lambda s: s.ne(s.shift()).cumsum()
    )
    panel = df.reset_index(drop=True)

    # keep only records that are genuinely new inspections
    prev = panel.groupby(["bid", "seg"])["t_insp"].shift()
    obs = panel[prev.isna() | (panel["t_insp"] != prev)].copy()
    funnel["fresh inspections"] = int(len(obs))
    return panel, obs, funnel


def build_transitions(obs):
    g = obs.groupby(["bid", "seg"])
    nxt = g[["t_insp", "r", "year", "year_recon"]].shift(-1)
    tr = pd.DataFrame(
        {
            "bid": obs.bid,
            "seg": obs.seg,
            "year1": obs.year,
            "year2": nxt.year,
            "t1": obs.t_insp,
            "gap": (nxt.t_insp - obs.t_insp).round(),
            "from_r": obs.r,
            "to_r": nxt.r,
            "age": obs.age,
            "adt": obs.adt,
            "recon_changed": (nxt.year_recon > obs.year_recon) & (nxt.year_recon > 0),
        }
    )
    tr = tr.dropna(subset=["to_r"])
    tr = tr[tr.gap >= 1].copy()
    d = tr.to_r - tr.from_r
    tr["type"] = np.select(
        [d <= 0, (d >= 2) | tr.recon_changed],
        ["det", "repair"],
        default="noise",
    )
    for c in ["from_r", "to_r", "gap", "year1", "year2"]:
        tr[c] = tr[c].astype(int)
    return tr.reset_index(drop=True)


def cleaning_report(funnel, tr):
    counts = {str(k): int(v) for k, v in tr["type"].value_counts().to_dict().items()}
    return {"funnel": {str(k): int(v) for k, v in funnel.items()}, "transition_types": counts}
