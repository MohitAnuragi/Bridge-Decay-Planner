import glob
import os
import re
import numpy as np
import pandas as pd

# FHWA item number -> standardized column name
ITEMS = {
    "008": "bid",
    "027": "year_built",
    "043A": "kind",
    "029": "adt",
    "049": "len_m",
    "052": "width_m",
    "058": "deck",
    "059": "sup",
    "060": "sub",
    "090": "insp_date",
    "106": "year_recon",
}

FT_TO_M = 0.3048
SQFT_TO_M2 = 0.09290304


def _rename(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    upper_cols = {c: c.upper() for c in df.columns}
    mapping = {}
    is_infobridge_ft = False

    # 1. Standard FHWA suffix matching (e.g., STRUCTURE_NUMBER_008, DECK_COND_058)
    for orig, cu in upper_cols.items():
        m = re.search(r"_(\d{3}[A-Z]?)$", cu)
        if m and m.group(1) in ITEMS and ITEMS[m.group(1)] not in mapping.values():
            mapping[orig] = ITEMS[m.group(1)]

    # 2. InfoBridge prefix matching (e.g., "8 - Structure Number", "43A - Main Span Material")
    for orig, cu in upper_cols.items():
        if orig in mapping:
            continue
        m = re.match(r"^(\d{1,3}[A-Z]?)\s*-\s*", cu)
        if m:
            code = m.group(1)
            code_pad = code.zfill(3) if code[-1].isdigit() else code[:-1].zfill(3) + code[-1]
            if code_pad in ITEMS and ITEMS[code_pad] not in mapping.values():
                mapping[orig] = ITEMS[code_pad]
                if code_pad == "049" and "(FT.)" in cu:
                    is_infobridge_ft = True

    df = df.rename(columns=mapping)

    # Handle Year column
    if "year" not in df.columns:
        for c in list(df.columns):
            if c.strip().upper() == "YEAR":
                df["year"] = df[c]
                break

    # Handle InfoBridge length (ft.) and CAT29 deck area (sq. ft.)
    if is_infobridge_ft and "len_m" in df.columns:
        len_ft = pd.to_numeric(df["len_m"], errors="coerce")
        df["len_m"] = (len_ft * FT_TO_M).astype(str)

    area_col = next((c for c in df.columns if "CAT29" in c.upper() and "DECK AREA" in c.upper()), None)
    if area_col is not None and "width_m" not in df.columns:
        area_m2 = pd.to_numeric(df[area_col], errors="coerce") * SQFT_TO_M2
        len_m = pd.to_numeric(df["len_m"], errors="coerce")
        width_m = np.where((len_m > 0) & area_m2.notna(), area_m2 / len_m, np.nan)
        df["width_m"] = pd.Series(width_m, index=df.index).astype(str)

    # Item 90 may be absent in InfoBridge exports; clean.py falls back to file year with warning
    if "insp_date" not in df.columns:
        df["insp_date"] = np.nan

    return df


def load_raw(cfg):
    raw_dir = cfg["data"]["raw_dir"]
    files = sorted(glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(
            f"No CSVs found in {raw_dir} - download the Kaggle dataset first"
        )
    frames = []
    for f in files:
        df = pd.read_csv(f, dtype=str, low_memory=False)
        df = _rename(df)
        if "year" not in df.columns:
            m = re.search(r"(19|20)\d{2}", os.path.basename(f))
            if not m:
                raise ValueError(f"Cannot find the year for {f}")
            df["year"] = m.group(0)
        need = list(ITEMS.values()) + ["year"]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise ValueError(
                f"{f}: missing columns {missing}. Edit ITEMS in ingest.py. "
                f"Columns: {list(df.columns)[:40]}"
            )
        frames.append(df[need])
    return pd.concat(frames, ignore_index=True)
