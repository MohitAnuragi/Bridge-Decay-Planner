# Bridge-Decay-Planner

A data-driven bridge deterioration modeling and 10-year budget-constrained maintenance planning system built on **1990–2022 Georgia National Bridge Inventory (NBI)** inspection records (Case 4).

- **Live Interactive Dashboard:** https://bridge-decay-planner-c3htsbx9wp6jcfhqh7kfde.streamlit.app/
- **Presentation Deck:** [Bridge_Decay_Planner_Case4.pptx](docs/Bridge_Decay_Planner_Case4.pptx) (12 slides)

The pipeline cleans historical inspection records, fits a covariate-dependent bidiagonal Markov deterioration model via exact multi-step maximum likelihood, validates 10-year out-of-time forecasts (`2013–2022`), and solves a **Mixed-Integer Linear Program (MILP)** using SciPy's HiGHS solver to minimize expected poor bridges (lowest component rating $\le 4$) at Year 10 within annual or cumulative budget caps. An interactive **Streamlit** dashboard is included for live scenario re-planning and spatial inspection.

---

## Key Results (Prestressed Concrete Fleet — 3,471 Bridges)

Evaluated on the 2022 Georgia prestressed concrete fleet (`Item 43A ∈ {5, 6}`) over a 10-year horizon (`2023–2032`) with a `$5.0M/year` budget (`$400/m²` repair, `$1,500/m²` replacement):

| Strategy | Expected Poor Bridges (Year 10) | 10-Year Total Spend | Outcome vs. Do-Nothing |
| :--- | :---: | :---: | :---: |
| **Do Nothing** | `43.40` | `$0.00M` | Baseline |
| **Worst-First Heuristic** | `9.05` | `$49.95M` | `-79.2%` |
| **MILP Optimised (HiGHS)** | **`6.45`** | **`$49.92M`** | **`-85.2%`** (`28.7%` fewer than Worst-First) |

- **Data Funnel:** `425,638` raw Georgia NBI rows (1990–2022) $\rightarrow$ `62,486` prestressed concrete rows $\rightarrow$ `62,414` valid inspection records $\rightarrow$ `57,367` deterioration, `124` repair, and `1,180` noise transitions.
- **2013–2022 Out-of-Time Backtest:** Trained on records through `2012` and evaluated on `2,251–2,282` non-replaced bridges. Maintenance-adjusted Markov forecasts achieve `0.63–8.93` percentage points (pp) rating-distribution MAE across the 10-year test window, substantially outperforming the empirical `sqrtm` matrix baseline (`6.75–25.74` pp).

---

## Quick Start (Under 5 Commands)

### Prerequisites
- **Python 3.10+** (developed on Python 3.11)
- **Kaggle API credentials** (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY` environment variables) to download the dataset via the Kaggle CLI.

### Run End-to-End Pipeline & Dashboard

```bash
pip install -r requirements.txt
kaggle datasets download -d cynthiamengyuanli/nbi-data-1990-2022 -p data/raw --unzip
python -m bridgedecay.run all --config config.yaml
streamlit run app/dashboard.py
```

> **Quick Dashboard Preview (No Kaggle Download Needed):** Pre-computed model artifacts (`data/processed/`) and baseline outputs (`outputs/`) are included in this repository. To launch the interactive planner directly after installing dependencies:
> ```bash
> pip install -r requirements.txt
> streamlit run app/dashboard.py
> ```

---

## Verification & Additional Commands

### Run Unit Tests
Verify data cleaning rules (including InfoBridge unit conversions), Markov parameter recovery, and MILP optimality against brute-force enumeration:
```bash
pytest -q
```

### Run Sensitivity Analysis
Sweep budget multipliers (`0.5×`, `1.0×`, `2.0×`), repair rating jumps (`1, 2, 3`), and horizon objective weights (`last_only`, `uniform_small`) to generate `outputs/plan/sensitivity.csv`:
```bash
python -m bridgedecay.run sensitivity --config config.yaml
```

### Run Individual Pipeline Stages
Each stage can be executed independently via `bridgedecay.run`:
```bash
python -m bridgedecay.run ingest --config config.yaml    # Parse & standardize raw CSVs to raw_all.parquet
python -m bridgedecay.run clean --config config.yaml     # Filter fleet, detect life segments & transitions
python -m bridgedecay.run fit --config config.yaml       # Fit Markov model (L-BFGS-B) & plot drop curves
python -m bridgedecay.run validate --config config.yaml  # Run 2013-2022 out-of-time backtest
python -m bridgedecay.run plan --config config.yaml      # Solve 10-year MILP & compare vs. baselines
```

---

## Methodology & Pipeline Overview

1. **Data Ingestion & Cleaning (`ingest.py`, `clean.py`):**
   - Automatically maps both standard FHWA suffixes (`_008`, `_058`, etc.) and Kaggle InfoBridge column prefixes (`8 - Structure Number`, `CAT29 - Deck Area (sq. ft.)`, length in ft.), converting imperial units to metric (`m`, `m²`).
   - Defines bridge condition state as `min(deck, superstructure, substructure)` across `7` states (`9, 8, 7, 6, 5, 4, ≤3` absorbing floor).
   - Splits life segments (`seg`) whenever `YEAR_BUILT_027` changes so replacements never join pre- and post-replacement histories.
   - Separates upward rating transitions into **repairs** (`Δr ≥ 2` or `YEAR_RECONSTRUCTED_106` increase) vs. **inspector disagreement noise** (`Δr = +1` without reconstruction evidence).
2. **Deterioration Model (`model.py`):**
   - Bidiagonal Markov chain where yearly drop probability from state $i$ to $i+1$ is $q_i = \sigma(\alpha_i + \beta \cdot \text{age}/50 + \gamma \cdot z(\log(1 + \text{ADT})))$.
   - Exact multi-step negative log-likelihood $\mathbf{P}(a)\mathbf{P}(a+1)\cdots\mathbf{P}(a+k-1)$ handles irregular $k$-year inspection gaps natively without interpolation.
3. **Out-of-Time Validation (`validate.py`):**
   - Fits on `≤ 2012` data and forecasts `2013–2022` rating shares under Do-Nothing, Maintenance-Adjusted, and an empirical 2-year matrix square-root (`sqrtm`) baseline.
4. **10-Year Budget-Constrained MILP (`optimize.py`, `interventions.py`, `baseline.py`):**
   - Formulates bridge scheduling (`none`, `repair@t`, `replace@t` for $t \in \{1..10\}$) as a Multiple-Choice Knapsack MILP solved to `0.1%` MIP gap via SciPy HiGHS, benchmarked against Do-Nothing and a Worst-First heuristic.

See [ASSUMPTIONS.md](ASSUMPTIONS.md) for the complete list of engineering and modeling assumptions.

---

## Configuration & Generated Outputs

### Key Settings (`config.yaml`)
- `bridge_type`: Material codes (`[5, 6]` for prestressed concrete)
- `costs`: `repair_per_m2` (`400`), `replace_per_m2` (`1500`), `annual_budget` (`5000000`), `budget_mode` (`annual` or `cumulative`)
- `model`: `train_end_year` (`2012`), `max_gap_years` (`4`), `floor_rating` (`3`), `poor_threshold` (`4`)
- `plan`: `horizon` (`10`), `start_year` (`2023`), `default_repair_jump` (`2`), `year_weights` (`last_only` or `uniform_small`), `solver_time_limit_s` (`300`), `mip_gap` (`0.001`)

### Output Artifacts
- `data/processed/cleaning_report.json` — cleaning funnel counts and `det` / `repair` / `noise` transition totals
- `data/processed/panel.parquet`, `transitions.parquet`, `model.pkl` — cleaned panel, transition pairs, and fitted Markov parameters
- `outputs/model/drop_probabilities.png` — yearly rating drop probabilities vs. bridge age and traffic (ADT)
- `outputs/validation/forecast_vs_actual.png` & `validation_metrics.csv` — `2013–2022` backtest trajectories and MAE table
- `outputs/plan/plan_actions.csv` — bridge-level repair/replacement schedule (`bid`, `action`, `year`, `cost`, `deck_area_m2`, `current_rating`)
- `outputs/plan/yearly_summary.csv` & `summary.json` — annual spend and expected poor bridge counts vs. Worst-First and Do-Nothing
- `outputs/plan/poor_curves.png` & `yearly_spend.png` — comparison charts across strategies
- `outputs/plan/sensitivity.csv` — parameter sweep results (generated by the `sensitivity` command)

---

## Project Structure

```text
├── app/
│   └── dashboard.py              # Interactive Streamlit re-planning & spatial dashboard
├── bridgedecay/
│   ├── baseline.py               # Do-Nothing and Worst-First heuristic baselines
│   ├── clean.py                  # Rating cleaning, life segmentation & transition typing
│   ├── config.py                 # YAML config loader & state-space helpers
│   ├── forecast.py               # Multi-year state distribution rollout
│   ├── ingest.py                 # FHWA / InfoBridge CSV parser & unit converter
│   ├── interventions.py          # Data-driven repair matrix & plan simulation
│   ├── model.py                  # Covariate-dependent bidiagonal Markov model (L-BFGS-B)
│   ├── optimize.py               # Multiple-Choice Knapsack MILP solver (SciPy HiGHS)
│   ├── plots.py                  # Diagnostic, validation & plan figures
│   ├── run.py                    # CLI entry point (ingest, clean, fit, validate, plan, all, sensitivity)
│   └── validate.py               # 2013–2022 out-of-time backtest & sqrtm baseline
├── data/processed/               # Pre-computed panel, transitions, metadata & fitted model
├── docs/
│   ├── Bridge_Decay_Planner_Case4.pptx  # 12-slide executive case study presentation
│   └── slides_figures/           # Supporting figures used in the presentation deck
├── notebooks/01_eda.ipynb        # Exploratory data analysis notebook
├── outputs/                      # Generated model plots, backtest metrics & 10-year plan
├── tests/                        # Pytest unit tests (cleaning, Markov recovery, MILP optimality)
├── ASSUMPTIONS.md                # Documented modeling & engineering assumptions
├── config.yaml                   # Fleet, cost, budget, and solver configuration
└── requirements.txt              # Python dependencies
```

---

## Task 5 — Written Design: Starting in an Indian State with 3,000 Irregularly Inspected Bridges

1. **Bayesian Prior from Georgia NBI:** Initialize yearly deterioration logits $(\alpha_i, \beta, \gamma)$ using the fitted Georgia parameters as an informative prior, adjusting baseline hazard multipliers for local Indian conditions (monsoon intensity, coastal chloride exposure, and axle overloading).
2. **Hierarchical Partial Pooling:** As local inspections arrive, update parameters hierarchically by bridge group ($\text{material} \times \text{age band} \times \text{climatic/corridor region}$) so data-sparse groups borrow strength from the prior and larger peer groups.
3. **Risk-Based Triage for Never-Inspected Bridges:** Prioritize the initial inspection campaign by expected risk $P(\text{poor} \mid \text{age, material, traffic, span}) \times \text{consequence}$ (traffic volume, strategic/river/coastal crossing), combining engineering criticality with active learning where model uncertainty is highest.
4. **Standardized First Campaign:** Enforce a single rating rubric (IRC/IBMS mapped cleanly to `0–9`), mandatory inspection date stamps, and photo verification so consecutive observations yield valid transition intervals.
5. **Irregular-Interval Likelihood:** Because the multi-step Markov likelihood evaluates $\mathbf{P}(a)\mathbf{P}(a+1)\cdots\mathbf{P}(a+k-1)$ for any integer gap $k$, irregular 1-, 3-, or 5-year inspection gaps are handled natively without interpolation bias.
6. **Phased Planning:** Apply safety-first triage (load restrictions and immediate strengthening for critical structures) during Round 1, then transition to the MILP budget optimizer once two inspection rounds provide local transition evidence.

---

## Data Sources, Libraries & AI Tools Disclosure

- **Dataset & Coding Standard:**
  - [NBI Data 1990–2022 (Georgia)](https://www.kaggle.com/datasets/cynthiamengyuanli/nbi-data-1990-2022) via Kaggle (FHWA National Bridge Inventory / InfoBridge export, `425,638` raw records).
  - FHWA *Recording and Coding Guide for the Structure Inventory and Appraisal of the Nation's Bridges* (used for Items `008`, `027`, `029`, `043A`, `049`, `052`, `058–060`, `090`, `106`, and `CAT29`).
- **Libraries & Where Used:**
  - `pandas`, `numpy`, `pyarrow` — NBI CSV ingestion, unit conversions, life-segment cleaning, parquet storage, and vectorized state-distribution rollouts (`ingest.py`, `clean.py`, `forecast.py`, `interventions.py`).
  - `scipy` (`scipy.optimize.minimize` with `L-BFGS-B`, `scipy.linalg.sqrtm`, `scipy.optimize.milp` via HiGHS) — exact multi-step Markov MLE fitting (`model.py`), empirical baseline (`validate.py`), and 10-year Multiple-Choice Knapsack optimization (`optimize.py`).
  - `matplotlib` — static diagnostic, validation, and plan comparison figures (`plots.py`).
  - `streamlit`, `plotly` — interactive re-planning dashboard, animated trajectories, and Georgia county/map visualization (`app/dashboard.py`).
  - `pyyaml`, `kaggle`, `pytest` — configuration management (`config.py`), dataset CLI retrieval, and automated unit tests (`tests/`).
- **AI Coding Assistant Disclosure:**
  - AI coding assistants (Claude / Gemini in Antigravity) were used to assist with code structuring, dashboard UI styling, presentation figure generation, README/documentation refinement, and test scaffolding. All modeling assumptions, Markov/MILP formulations, validation checks, and final deliverables were reviewed, executed, and verified by the author.
