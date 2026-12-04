import pandas as pd
from bridgedecay.clean import build_panel, build_transitions


def _sample_cfg():
    return {"bridge_type": {"material_codes": [5, 6]}}


def test_clean_rules_and_segments():
    raw = pd.DataFrame(
        [
            # Bridge B1: normal det 8->7, then +1 noise 7->8 (no recon), then repair 8->9 via recon_changed?
            # Actually: 8 -> 7 (det), 7 -> 8 (noise, no recon), 6 -> 8 (repair, jump 2)
            dict(bid="B1", year="2000", year_built="1980", kind="5", adt="5000", len_m="50", width_m="10", deck="8", sup="8", sub="8", insp_date="0600", year_recon="0"),
            # Repeated inspection date in 2001 -> must be filtered out from obs
            dict(bid="B1", year="2001", year_built="1980", kind="5", adt="5000", len_m="50", width_m="10", deck="8", sup="8", sub="8", insp_date="0600", year_recon="0"),
            dict(bid="B1", year="2002", year_built="1980", kind="5", adt="5000", len_m="50", width_m="10", deck="7", sup="8", sub="8", insp_date="0602", year_recon="0"),
            dict(bid="B1", year="2004", year_built="1980", kind="5", adt="5000", len_m="50", width_m="10", deck="8", sup="8", sub="8", insp_date="0604", year_recon="0"),
            dict(bid="B1", year="2006", year_built="1980", kind="5", adt="5000", len_m="50", width_m="10", deck="6", sup="7", sub="7", insp_date="0606", year_recon="0"),
            dict(bid="B1", year="2008", year_built="1980", kind="5", adt="5000", len_m="50", width_m="10", deck="8", sup="8", sub="8", insp_date="0608", year_recon="0"),
            # Replacement in 2010: year_built changes -> new segment, not joined across replacement
            dict(bid="B1", year="2010", year_built="2010", kind="5", adt="5000", len_m="50", width_m="10", deck="9", sup="9", sub="9", insp_date="0610", year_recon="0"),
            dict(bid="B1", year="2012", year_built="2010", kind="5", adt="5000", len_m="50", width_m="10", deck="9", sup="9", sub="9", insp_date="0612", year_recon="0"),
            # Non-matching bridge type -> excluded
            dict(bid="B2", year="2000", year_built="1990", kind="3", adt="2000", len_m="30", width_m="8", deck="7", sup="7", sub="7", insp_date="0500", year_recon="0"),
        ]
    )
    panel, obs, funnel = build_panel(raw, _sample_cfg())
    assert (panel["bid"] == "B1").all()
    assert funnel["fresh inspections"] == len(obs) == 7  # 2001 repeated insp_date dropped
    assert panel["seg"].nunique() == 2

    tr = build_transitions(obs)
    # 2008->2010 is across segments so it must not appear
    assert not ((tr["year1"] == 2008) & (tr["year2"] == 2010)).any()

    det = tr[tr["type"] == "det"]
    assert (det["to_r"] <= det["from_r"]).all()

    rep = tr[tr["type"] == "repair"]
    assert (((rep["to_r"] - rep["from_r"]) >= 2) | rep["recon_changed"]).all()

    noise = tr[tr["type"] == "noise"]
    assert len(noise) == 1
    assert ((noise["to_r"] - noise["from_r"]) == 1).all()


def test_infobridge_schema_and_unit_conversion():
    from bridgedecay.ingest import _rename, FT_TO_M, SQFT_TO_M2

    raw_ib = pd.DataFrame(
        [
            {
                "Year": "2020",
                "8 - Structure Number": "B100",
                "27 - Year Built": "2000",
                "43A - Main Span Material": "Prestressed Concrete",
                "29 - Average Daily Traffic": "5000",
                "49 - Structure Length (ft.)": "100",
                "CAT29 - Deck Area (sq. ft.)": "2000",
                "58 - Deck Condition Rating": "7",
                "59 - Superstructure Condition Rating": "7",
                "60 - Substructure Condition Rating": "8",
                "106 - Year Reconstructed": "0",
            }
        ]
    )
    renamed = _rename(raw_ib)
    panel, obs, _ = build_panel(renamed, _sample_cfg())
    assert len(panel) == 1
    assert len(obs) == 1
    assert abs(panel.loc[0, "len_m"] - 100 * FT_TO_M) < 1e-6
    assert abs(panel.loc[0, "area"] - 2000 * SQFT_TO_M2) < 1e-4
    assert panel.loc[0, "r"] == 7

