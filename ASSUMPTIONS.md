# Assumptions — Case 4: Bridge Deterioration & 10-Year Repair Plan

1. **Condition state definition:** Bridge state is `min(deck, superstructure, substructure)` (FHWA Items 058, 059, 060). Ratings ≤ 3 are merged into a single absorbing floor state (`S = 7` states: 9, 8, 7, 6, 5, 4, ≤3). Records with `N` or invalid ratings are dropped.
2. **Fresh inspections:** NBI files repeat prior ratings in non-inspection years. Genuine inspections are detected by a change in Item 090 (`DATE_OF_INSPECT_090`, `MMYY`). If >20% of inspection dates are missing, the cleaner falls back to file year with a warning.
3. **Replacement & life segments:** When Item 027 (`YEAR_BUILT_027`) changes for a structure ID, a new life segment (`seg`) starts so pre- and post-replacement histories are never joined.
4. **Upward-jump classification:** Between consecutive fresh inspections, `to_r - from_r >= 2` or an increase in Item 106 (`YEAR_RECONSTRUCTED_106`) is classified as a **repair** event; a `+1` jump without reconstruction evidence is treated as **inspector disagreement (noise)** and excluded from deterioration fitting.
5. **Single-step yearly deterioration:** Deterioration follows a discrete-time bidiagonal Markov chain (at most one rating drop per year). Transitions with more rating drops than elapsed years (`j - i > k`) are counted and excluded.
6. **Covariates & traffic:** Yearly drop probability depends on rating intercept, `age / 50`, and standardized `log(1 + ADT)`. Missing/non-positive ADT is imputed with the fleet median and held constant over the 10-year planning horizon.
7. **Interventions:**
   - **Replace:** resets rating to 9 and age to 0; cost = `deck_area_m2 * replace_per_m2`.
   - **Repair:** raises rating by the data-driven median jump per starting rating from historical repair events (clipped to 1–4, default 2), without resetting age (conservative); cost = `deck_area_m2 * repair_per_m2`.
8. **Planning horizon & action timing:** Interventions occur at the start of a year; at most one action per bridge over the 10-year horizon in the main MILP formulation (`none`, `repair@t`, `replace@t` for `t = 1..10`).
9. **Independence:** Bridges deteriorate independently with no network/corridor closure coupling.
10. **Panel inputs (`config.yaml`):** Configurable engineering defaults (`prestressed concrete` codes `[5, 6]`, repair `400/m²`, replace `1500/m²`, annual budget `5,000,000`) are parameterized in `config.yaml` so any panel-assigned bridge type, unit cost, or budget can be swapped in without code changes.
11. **InfoBridge Kaggle schema adaptation:** The downloaded `BridgesExport_AllYear.csv` (425,638 rows, 1990–2022 Georgia) uses InfoBridge labels (`8 - Structure Number`, text `43A - Main Span Material`), reports length in feet and `CAT29 - Deck Area (sq. ft.)` in sq. ft. (converted to m and m² via `0.3048` and `0.09290304`), and omits Item 90 (`DATE_OF_INSPECT_090`), triggering the documented annual-record fallback.
