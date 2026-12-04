# Bridge-Decay-Planner

Predict bridge rating deterioration from 1990–2022 Georgia NBI inspection records and compute a budget-constrained 10-year repair/replacement plan that minimizes poor bridges (lowest component rating ≤ 4) in year 10.

## How to run (under 5 commands)

```bash
pip install -r requirements.txt
kaggle datasets download -d cynthiamengyuanli/nbi-data-1990-2022 -p data/raw --unzip
python -m bridgedecay.run all --config config.yaml
pytest -q
streamlit run app/dashboard.py   # optional interactive dashboard
```

Optional sensitivity sweep across budgets, repair jumps, and objective weights:
```bash
python -m bridgedecay.run sensitivity --config config.yaml
```

## Outputs
- `data/processed/cleaning_report.json` — cleaning funnel and `det` / `repair` / `noise` transition counts
- `outputs/model/drop_probabilities.png` — yearly drop probability vs age and ADT
- `outputs/validation/forecast_vs_actual.png` & `validation_metrics.csv` — 2013–2022 backtest (do-nothing, maintenance-adjusted, sqrt-matrix baseline)
- `outputs/plan/plan_actions.csv`, `yearly_summary.csv`, `summary.json`, `poor_curves.png`, `yearly_spend.png` — 10-year MILP plan vs worst-first and do-nothing
- `outputs/plan/sensitivity.csv` — sensitivity analysis table (when running `sensitivity`)

## Project Layout
- `config.yaml` — panel inputs (bridge material codes, repair/replace cost per m², annual budget, model/solver settings)
- `bridgedecay/` — `ingest.py`, `clean.py`, `model.py`, `forecast.py`, `interventions.py`, `validate.py`, `optimize.py`, `baseline.py`, `plots.py`, `run.py`
- `app/dashboard.py` — Streamlit interactive re-planning dashboard
- `tests/` — `test_clean.py`, `test_model.py`, `test_optimize.py`
- `ASSUMPTIONS.md` — documented modeling and engineering assumptions

## Task 5 — Written Design: Starting in an Indian State with 3,000 Irregularly Inspected Bridges

1. **Bayesian prior from Georgia NBI:** Initialize yearly deterioration logits `(α_i, β, γ)` using the fitted Georgia parameters as an informative prior, adjusting baseline hazard multipliers for local Indian conditions (monsoon intensity, coastal chloride exposure, axle overloading).
2. **Hierarchical partial pooling:** As local inspections arrive, update parameters hierarchically by bridge group (material × age band × climatic/corridor region) so data-sparse groups borrow strength from the prior and larger peer groups.
3. **Risk-based triage for never-inspected bridges:** Prioritize the initial inspection campaign by expected risk `P(poor | age, material, traffic, span) × consequence` (traffic volume, strategic/river/coastal crossing), combining engineering criticality with active learning where model uncertainty is highest.
4. **Standardized first campaign:** Enforce a single rating rubric (IRC/IBMS mapped cleanly to 0–9), mandatory inspection date stamps, and photo verification so consecutive observations yield valid transition intervals.
5. **Irregular-interval likelihood:** Because the multi-step Markov likelihood evaluates `P(a)·P(a+1)·…·P(a+k−1)` for any integer gap `k`, irregular 1-, 3-, or 5-year inspection gaps are handled natively without interpolation bias.
6. **Phased planning:** Use safety-first triage (load restrictions / immediate strengthening for critical structures) during round 1, then transition to the MILP budget optimizer once two inspection rounds provide local transition evidence.
