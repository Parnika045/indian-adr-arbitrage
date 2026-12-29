# A Slow Wedge and Fast Arbitrage

Code, data and results for **"A Slow Wedge and Fast Arbitrage: A Continuous-Time State Space Model of Indian ADR Premiums at Non-Synchronous Closes"** by Parnika Sabharwal. The paper was submitted to QRD 2027 (IITB–Citadel Securities Quant Research Lab, IIT Bombay).

The paper studies five Indian ADRs (Infosys INFY, Wipro WIT, HDFC Bank HDB, ICICI Bank IBN, Dr. Reddy's RDY) against their NSE shares, 2014–2026. It models the log premium as a slow random-walk wedge plus fast pricing errors on each venue. It observes the premium at the NSE and NYSE closes, which are 10 to 11 hours apart. It estimates the model by exact-diffuse Kalman filtering and maximum likelihood.

`paper.pdf` is the submitted version.

## Repository layout

| Path | Contents |
|---|---|
| `QRD2027_ADR_pipeline.ipynb` | Earlier version of the pipeline, used as setup by script 01. |
| `QRD2027_ADR_pipeline_v6.ipynb` | Data loading, premium construction, clock-time model and benchmark models. The job scripts run its first cells as setup. |
| `review_common.py` | The main model: `AltCloseW` (the w model with exact diffuse initialisation), `fit_w` (multi-start ML), `sim_from`, `band_test` and helpers. |
| `scripts/` | The exact code of every job behind the paper's tables and figures (see below). |
| `adr_history_raw.csv` | Daily ADR, NSE and USD/INR prices (Yahoo Finance). |
| `CF-Shareholding-Pattern-*.csv`, `foreign_room.csv` | NSE shareholding-pattern filing lists. |
| `download_shp.py`, `parse_shp.py`, `shareholding_and_dividends.ipynb` | Download and parse the NSE XBRL shareholding filings. |
| `xbrl_cache/` | The 177 XBRL filings used, cached so the panel can be rebuilt without NSE access. |
| `results_review/` | Outputs of scripts 01b–05 (Tables B.1–B.3). |
| `results_v7/` | Main results: JSON outputs of each job, smoothed states, shareholding panels and the two figures. |

## Which script gives which result

| Script | Paper |
|---|---|
| `06_jobE_main_w_model.py` | Table 2, Table 3, Table 6, Table B.4, Figures 1–2 |
| `09_bootstrap_w_model.py` (run once per pair) | Bootstrap intervals in Table 3 |
| `07_jobF1_band_tests.py` | Table 5 |
| `13`–`15_conversion_flow_*.py` | Table 7 (H6) |
| `10`–`12_*` | Shareholding panels used by Table 7 |
| `08_jobF2_split_sample.py` | Table B.5 |
| `01_timing_and_arima_checks.py` | Early clock-time checks (fixed vs 10/24 gap, ARIMA, band tests); its output file was not kept and no table now relies on it |
| `01b_fixed_gap_fits.py` | Table B.1, fixed-gap rows (`results_review/timing_fixed_gap.json`); the exact-gap rows come from `results_review/jobA.json` |
| `02`–`05_job*.py` | Table B.2 (simulations, Student-t bootstrap) and Table B.3 (extensions); outputs in `results_review/` |
| `16_review_checks.py` | Table 7 bootstrap and firm-trend rows, the 2017 placebo test (Section 7.1), Wipro actual prices (footnote 6), ARIMA gains |
| `17_mc_job.py`, `18_mc_summary.py` | Review simulations: Table B.2 last ten rows and Table 5 last two rows (band test with the first stage re-estimated) |

The scripts are the code as it was run. Each one executes the setup cells of the pipeline notebook, loads `review_common.py`, and writes its output to `results_v7/` (scripts 01b–05 write to `results_review/`).

## Running

```bash
pip install -r requirements.txt
cd scripts
python 06_jobE_main_w_model.py
```

Each script changes to the repository root itself. Most jobs take between half an hour and two hours on a laptop. The bootstrap script fits 199 replications per pair, with a 40-minute cap. Results were produced with Python 3.12.15, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, statsmodels 0.15.0 and matplotlib 3.11.2.

## Data sources

Prices: Yahoo Finance. Shareholding filings: National Stock Exchange of India corporate filings (XBRL). The data are included for replication only. Please check the providers' terms before any other use.

## Licence

Code: MIT (see `LICENSE`). The data belong to their providers.
