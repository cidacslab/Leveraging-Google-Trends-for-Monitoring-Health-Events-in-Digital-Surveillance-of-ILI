# Leveraging Google Trends for Monitoring Health Events in Digital Surveillance of Influenza-like Illness

This repository contains the code and analysis supporting the manuscript of the same name.

We evaluate whether Google Trends (GT) search volumes for Influenza-like-illness (ILI) related terms reflect the behaviour of ILI-related primary health care (PHC) encounters over time in Brazil, to assess GT as an open, auxiliary ("sidecar") indicator for situational awareness when official PHC data are delayed or unavailable.

## Analyses
- Temporal association between GT and PHC series: rolling Pearson correlation with moving block bootstrap CIs, tested at lags of 0–3 weeks (27 states × 3 term categories)
- Association of correlation stability with state-level digital connectivity (IBC)
- Synchronization of growth signals between GT and PHC series (Bayesian exponential growth model)

## Data
The Google Trends series and the IBC are in `data/`. The study period is epidemiological weeks (Sunday to Saturday) 2023-01 to 2025-33; `date` is the first day of the week.

| File | Content |
|---|---|
| `google_trends_weekly_state.csv` | Google Trends search interest (0–100) by week, state and term, retrieved on 10 March 2026 with pytrends, one term and state per request. `-1`: no series available for that term and state (excluded from the analyses) |
| `ibc_state_2024.csv` | Brazilian Connectivity Index (IBC) by state, 2024 (Anatel) |

The PHC data (SISAB) were obtained under an agreement with the Brazilian Ministry of Health that does not permit sharing with third parties, and are **not included**; requests for access should be addressed to the Ministry of Health. To run the scripts marked with * below, place these files in `data/`:

| File | Columns |
|---|---|
| `phc_ili_weekly_state.csv` | `date`, `epi_week`, `state`, `ili_encounters`, `population` (to 24 August 2025; the two weeks after the study period are used only with the lagged GT series in Figure 2B) |
| `phc_ili_weekly_national.csv` | `date`, `epi_week`, `ili_encounters` |

The other scripts run from the derived results in `results/` (weekly rolling correlations and growth probabilities), which reproduce the confidence intervals, optimal lags, IBC association, signal matching, Tables 2 and S1–S4, and Figures 3, 4 and S1–S3. State boundaries for Figure S2 are downloaded with `geobr`.

## Structure
```
code/
  common.py                          term lists, paths, colours, shared functions
  00_data_collection/                Google Trends retrieval
  01_seasonality/                    national overview, Friedman test
  02_correlation/                    rolling correlation, bootstrap CIs, optimal lag, IBC
  03_growth_signals/                 growth model, signal matching, concordance tables
  04_figures/                        one script per figure
data/                                input data
results/                             outputs of the scripts (correlation, growth signals, tables)
figures/                             main and supplementary figures
  high_resolution/                   copies for journal submission: png/ (600 dpi) and pdf/ (vector)
```

| Manuscript item | Script | Output |
|---|---|---|
| Friedman test, PHC totals and peaks | `01_seasonality/seasonality.py` * | `results/tables/friedman_seasonality.csv` |
| Figure 1 | `04_figures/fig1_seasonality.py` * | `figures/main/` |
| Figure 2 | `04_figures/fig2_rolling_correlation.py` * | `figures/main/` |
| Figure 3 | `04_figures/fig3_stable_states.py` | `figures/main/` |
| Figure 4 | `04_figures/fig4_ibc_vs_lower_bound.py` | `figures/main/` |
| Figure 5 | `04_figures/fig5_signal_matching.py` * | `figures/main/` |
| Table 2, Tables S2–S4, stable vs not stable comparison | `03_growth_signals/03_concordance_tables.py` | `results/tables/` |
| Table S1, IBC association | `02_correlation/04_ibc_association.py` | `results/tables/` |
| Figure S1 | `04_figures/figS1_bootstrap_ci.py` | `figures/supplementary/` |
| Figure S2 | `04_figures/figS2_ibc_map.py` | `figures/supplementary/` |
| Figure S3 | `04_figures/figS3_signal_timing.py` | `figures/supplementary/` |

Table 1 (search terms) corresponds to `TERMS` in `code/common.py`.

Each figure script also writes high-resolution copies of its figure to `figures/high_resolution/png/` (600 dpi) and `figures/high_resolution/pdf/` (vector, fonts embedded).

## How to run
```
pip install -r requirements.txt

python code/01_seasonality/seasonality.py               # * requires the PHC data
python code/02_correlation/01_rolling_correlation.py    # * requires the PHC data
python code/02_correlation/02_bootstrap_ci.py
python code/02_correlation/03_optimal_lag.py
python code/02_correlation/04_ibc_association.py
python code/03_growth_signals/02_signal_matching.py
python code/03_growth_signals/03_concordance_tables.py
python code/04_figures/fig1_seasonality.py      # and the other figure scripts
```

Two steps are optional:
- `00_data_collection/collect_google_trends.py` retrieves the series again. Google Trends values vary between retrievals, so it writes to a separate file.
- `03_growth_signals/01_growth_probability.py` * refits the growth model (about 6 minutes per state–category combination, 81 combinations). The sampler has no fixed seed, so the probabilities vary slightly between runs. The run used in the manuscript is archived in `results/growth_signals/growth_probability.csv`, and the new run is written to a separate file.

## Citation
[Add once available.]
