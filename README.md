# A Slow Wedge and Fast Arbitrage

Replication code, data and results for **"A Slow Wedge and Fast Arbitrage: A Continuous-Time State Space Model of Indian ADR Premiums at Non-Synchronous Closes"** by Parnika Sabharwal (Dr. B. R. Ambedkar School of Economics University, Bengaluru). Submitted to QRD 2027, IIT Bombay.

The paper studies five Indian ADRs (Infosys INFY, Wipro WIT, HDFC Bank HDB, ICICI Bank IBN, Dr. Reddy's RDY) against their NSE shares, 2014–2026. It splits the log premium into a slow random-walk wedge and fast pricing errors on each venue. The premium is observed at the NSE and NYSE closes, 10 to 11 hours apart, and the model is estimated by exact-diffuse Kalman filtering and maximum likelihood.

## Repository layout

```
data/
  adr_history_raw.csv        daily ADR, NSE and USD/INR closes (Yahoo Finance)
  shareholding/              NSE shareholding-pattern filing lists, five firms; foreign_room.csv
  xbrl_cache/                the 177 NSE XBRL shareholding filings used
code/
  pipeline.ipynb             data loading, pairs, clock-time model, benchmark models (sections 1-5 are shared setup)
  model.py                   the main model: AltCloseW (w model, exact diffuse start), fit_w, sim_from, band_test
  parse_shp.py               parser for the XBRL shareholding filings
  download_shp.py            downloader that filled data/xbrl_cache/
scripts/                     one script per result, numbered in the order of the paper
results/
  main/                      outputs of scripts 01-10 and 17-19
  appendix/                  outputs of scripts 11-15 (clock-time robustness checks)
  figures/                   Figures 1 and 2
```

## Which script gives which result

| Script | Result in the paper | Output |
|---|---|---|
| `01_main_model.py` | Tables 2, 3 and 6; Table B.4; Figures 1–2 | `main/jobE_main.json`, `main/smoothed_states_w.csv`, `figures/` |
| `02_bootstrap_intervals.py` (once per pair; set `A`) | Bootstrap intervals in Table 3 | `main/boot_*.json` |
| `03_benchmarks.py` | Table 4 | `main/table4_benchmarks.csv` |
| `04_band_tests.py` | Table 5 (residual bootstrap) | `main/jobF1_band.json` |
| `05_shareholding_panel.py`, `06_shareholding_relabel.py` | Shareholding panel used in Table 7 | `main/shareholding_panel_5firms.csv` |
| `07_conversion_flow_tests.py` | Table 7, baseline | `main/receipt_supply_panel.csv`, `main/receipt_supply_tests.json` |
| `08_conversion_flow_robustness.py` | Table 7, robustness rows | `main/receipt_supply_robust.json` |
| `09_conversion_flow_realtime.py` | Table 7, real-time row | `main/receipt_supply_filtered.json` |
| `10_review_checks.py` | Table 7 block-bootstrap and firm-trend rows; 2017 placebo test (Section 7.1); footnote 6; ARIMA gains (Section 6.5) | `main/review_checks.json` |
| `11_fixed_gap_fits.py` | Table B.1, fixed-gap rows | `appendix/timing_fixed_gap.json` |
| `12_model_variants.py` | Table B.1, exact-gap rows; Table B.3, ρ / noise / reverting-μ variants | `appendix/jobA.json` |
| `13_proposition_checks_montecarlo.py` | Table B.2, proposition checks and Monte Carlo 1–2 | `appendix/jobB.json` |
| `14_student_t_bootstrap.py` | Table B.2, Student-t row (Appendix B.4) | `appendix/jobC.json` |
| `15_w_model_variants_hdb_event.py` | Table B.3, LR tests in the w model; HDB event diagnostics | `appendix/jobD.json` |
| `16_split_sample.py` | Table B.5 | `main/jobF2_split.json` |
| `17_review_simulations.py` (run as `PAIR KIND NREP [SEED]`) | Table B.2 last ten rows; Table 5 last two rows | `main/mc_*.json` |
| `18_review_simulations_summary.py` | Summary of the script 17 runs | `main/mc_review_summary.json` |
| `19_foreign_room_panel.py` | Foreign-ownership room for HDB and IBN (Section 9) | `main/foreign_holdings_panel.csv` |

Scripts 05–10 and 18 depend on earlier outputs: run 01 before 07, 09 and 10, and 05 before 06. The Wipro band simulations for Table 5 were run in four parts (`mc_band_WIT.json` and seeds 1–3); script 18 pools them.

## Running

```bash
pip install -r requirements.txt
python scripts/01_main_model.py
```

Every script finds the repository root itself, so it can be run from any folder. Most model scripts take between half an hour and two hours on a laptop; scripts 05–10, 18 and 19 take seconds. Results were produced with Python 3.12, numpy 2.5, pandas 3.1, scipy 1.18, statsmodels 0.15 and matplotlib 3.11.

## Data sources

Prices: Yahoo Finance. Shareholding filings: National Stock Exchange of India (XBRL corporate filings). The data are included for replication only; check the providers' terms before any other use.

## Licence

Code: MIT (see `LICENSE`). The data belong to their providers.
