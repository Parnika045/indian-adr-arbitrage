# A Slow Wedge and Fast Arbitrage

Replication code, data and results for **"A Slow Wedge and Fast Arbitrage: A Continuous-Time State Space Model of Indian ADR Premiums at Non-Synchronous Closes"** by Parnika Sabharwal (Dr. B. R. Ambedkar School of Economics University, Bengaluru). Submitted to QRD 2027, IIT Bombay.

The paper studies five Indian ADRs (Infosys INFY, Wipro WIT, HDFC Bank HDB, ICICI Bank IBN, Dr. Reddy's RDY) against their NSE shares, 2014–2026. It splits the log premium into a slow random-walk wedge and fast pricing errors on each venue. The premium is observed at the NSE and NYSE closes, 10 to 11 hours apart, and the model is estimated by exact-diffuse Kalman filtering and maximum likelihood.

## Repository layout

```
data/
  adr_history_fingerprint.json  hash and summary statistics of the Yahoo Finance price file (the file itself is not distributed)
  shareholding/              NSE shareholding-pattern filing lists, five firms; foreign_room.csv
  xbrl_cache/                the 177 NSE XBRL shareholding filings used
code/
  pipeline.ipynb             data, pairs, clock-time model, proposition checks, benchmarks (shared setup)
  model.py                   the main model of Section 5: AltCloseW (w model, exact diffuse start), fit_w, sim_from, band_test
  parse_shp.py               parser for the XBRL shareholding filings
  download_shp.py            downloader that filled data/xbrl_cache/
  get_prices.py              downloads the price file with the paper's exact query and checks it against the fingerprint
scripts/                     one script per result, numbered in the order of the paper (00-10 main text, 11-19 Appendix B)
results/
  main/                      outputs of scripts 00-10 and 17-20
  appendix/                  outputs of scripts 11-16
  figures/                   Figures 1 and 2
```

## Where each result in the paper comes from

### Main text

| Paper | Script | Output file |
|---|---|---|
| Table 1 | — (literature comparison, no computation) | — |
| Table 2, rows 1–6; footnote 4; footnote 7; yearly premiums (Sections 1, 2, 7.4); HDFC Bank premium path (Section 2); ADR-share ranges (Section 6.6); exchange-rate bound (Section 8.1); Wipro compression (Section 7.6) | `00_descriptive_statistics.py` | `main/descriptives.json` |
| Table 2, rows 7–10; Table 3 point estimates and LR tests; Table 6; Figure 1; Figure 2; clock-time LR and reverting-μ variant (Section 6.2, 8.2, Table B.3); Table B.4 | `01_main_model.py` | `main/jobE_main.json`, `main/smoothed_states_w.csv`, `figures/` |
| Table 3, bootstrap intervals | `02_bootstrap_intervals.py` (once per pair) | `main/boot_*.json` |
| Table 4 | `03_benchmarks.py` | `main/table4_benchmarks.csv` |
| Table 5, residual-bootstrap rows | `04_band_tests.py` | `main/jobF1_band.json` |
| Table 5, rows with the first stage re-estimated | `18_review_simulations.py` (`band`), `19_review_simulations_summary.py` | `main/mc_band_*.json`, `main/mc_review_summary.json` |
| Table 7 (with the shareholding panel built by `05` and `06`) | `07`, `08`, `09` | `main/receipt_supply_*.json`, `main/receipt_supply_panel.csv` |
| Table 7, block-bootstrap and firm-trend rows; ARIMA gains (Section 6.5); 2017 placebo test (Section 7.1); footnote 6 | `10_review_checks.py` | `main/review_checks.json` |
| 2017 RBI event and 2023 merger (Section 7.1) | `12_model_variants.py`, `16_w_model_variants_hdb_event.py` | `appendix/jobA.json` (`events`), `appendix/jobD.json` (`HDB_event_diag`) |
| Table 8 | — (summary of Tables 3–7) | — |
| Foreign-ownership room for HDB and IBN (Section 9) | `20_foreign_room_panel.py` | `main/foreign_holdings_panel.csv` |

### Appendix B

| Paper | Script | Output file |
|---|---|---|
| Table B.1, fixed-gap rows | `11_fixed_gap_fits.py` | `appendix/timing_fixed_gap.json` |
| Table B.1, exact-gap rows; Table B.3 clock-time half-lives | `12_model_variants.py` | `appendix/jobA.json` (`base`) |
| Table B.2, rows 1–10 (Propositions 1, 2, 4 and Monte Carlo 1; also Section 8.2) | `13_proposition_checks_montecarlo1.py` | `appendix/propositions_mc1.json` |
| Table B.2, Monte Carlo 2 (also Section 8.2) | `14_montecarlo2_slow_nse_error.py` | `appendix/jobB.json` (`MC2`) |
| Table B.2, Student-t rows (Appendix B.4) | `15_student_t_bootstrap.py` | `appendix/jobC.json` |
| Table B.2, last ten rows (also Section 8.2) | `18_review_simulations.py` (`power`, `size`), `19_review_simulations_summary.py` | `main/mc_power_*.json`, `main/mc_size_*.json`, `main/mc_review_summary.json` |
| Table B.3, correlated shocks and noise | `16_w_model_variants_hdb_event.py` | `appendix/jobD.json` |
| Table B.3, clock-time LR and reverting μ | `01_main_model.py` | `main/jobE_main.json` |
| Table B.4 | `01_main_model.py` | `main/jobE_main.json` (`enc_*`) |
| Table B.5 | `17_split_sample.py` | `main/jobF2_split.json` |

The entries of `appendix/jobB.json` other than `MC2` are an earlier version of the band test; Table 5 uses `04_band_tests.py`. The Wipro band simulations were run in four parts (`mc_band_WIT.json` and seeds 1–3); script 19 pools them.

## Running

```bash
pip install -r requirements.txt
python code/get_prices.py          # downloads the Yahoo Finance prices and checks them (needs internet)
python scripts/01_main_model.py
```

The first step is optional: every script that needs prices downloads them itself if `data/adr_history_raw.csv` is missing.

Every script finds the repository root itself. Run `01` before `00`, `07`, `09` and `10`; run `05` and `06` before `00` and `07`; run `18` before `19`. `02` is run once per pair (set `A` at the top); `18` takes `PAIR KIND NREP [SEED]` on the command line. Most model scripts take between half an hour and two hours on a laptop; `00`, `03`, `05`–`10`, `19` and `20` take seconds to minutes. Results were produced with Python 3.12 and the exact package versions pinned in `requirements.txt`. All random draws use fixed seeds, so reruns reproduce the saved results.

## Data sources

**Shareholding filings.** National Stock Exchange of India (XBRL corporate filings), public disclosures. The 177 filings used are in `data/xbrl_cache/`.

**Prices.** Yahoo Finance. Its terms do not allow redistribution, so the price file is **not** in this repository. `code/get_prices.py` downloads it with the exact query used for the paper:

- Tickers: `INFY`, `WIT`, `HDB`, `IBN`, `RDY`, `INFY.NS`, `WIPRO.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, `DRREDDY.NS`, `INR=X`, `^NSEI`, `^GSPC`, `^VIX`, `^INDIAVIX`, `DX-Y.NYB`
- Dates: start 2014-01-01, end 2026-12-24 (exclusive, so the last day is 2026-12-23)
- Options: `yf.download(..., auto_adjust=False, actions=True, group_by='column')`; fields Open, Close, Adj Close, Volume, Stock Splits, Dividends
- Library: yfinance 1.2.0 (pinned in `requirements.txt`)
- Original pull: 24 December 2026

Yahoo revises its history from time to time (split and dividend adjustments, late corrections), so a new download may not match the original byte for byte. `get_prices.py` therefore checks the file against `data/adr_history_fingerprint.json` and reports any series that differ. A difference there comes from the data, not the code. The original file has:

- SHA-256: `391edd13c615daa38b57af1f074ca0110a14609380358af3ac47ee3f85da2a51`
- 3,575,649 bytes; 3,387 rows × 96 columns; 2014-01-01 to 2026-12-23

Summary of the closing prices in the original file (raw `Close` column, which Yahoo adjusts for splits but not dividends):

| Ticker | Series | Days | First | Last | Mean | Min | Max |
|---|---|---:|---|---|---:|---:|---:|
| `INFY` | Infosys ADR | 3,264 | 2014-01-02 | 2026-12-23 | 13.3128 | 6.3438 | 26.2000 |
| `WIT` | Wipro ADR | 3,264 | 2014-01-02 | 2026-12-23 | 2.7548 | 1.2850 | 4.9750 |
| `HDB` | HDFC Bank ADR | 3,264 | 2014-01-02 | 2026-12-23 | 25.7503 | 7.6525 | 41.8750 |
| `IBN` | ICICI Bank ADR | 3,264 | 2014-01-02 | 2026-12-23 | 16.4878 | 4.7091 | 37.8900 |
| `RDY` | Dr. Reddy's ADR | 3,264 | 2014-01-02 | 2026-12-23 | 10.9253 | 5.6980 | 16.8420 |
| `INFY.NS` | Infosys NSE | 3,201 | 2014-01-01 | 2026-12-23 | 1025.5182 | 365.5625 | 1999.7000 |
| `WIPRO.NS` | Wipro NSE | 3,201 | 2014-01-01 | 2026-12-23 | 170.5013 | 81.1750 | 360.7500 |
| `HDFCBANK.NS` | HDFC Bank NSE | 3,201 | 2014-01-01 | 2026-12-23 | 588.6169 | 156.6250 | 1012.9000 |
| `ICICIBANK.NS` | ICICI Bank NSE | 3,201 | 2014-01-01 | 2026-12-23 | 653.7188 | 166.3636 | 1685.1000 |
| `DRREDDY.NS` | Dr. Reddy's NSE | 3,201 | 2014-01-01 | 2026-12-23 | 835.8364 | 378.6100 | 1446.8000 |
| `INR=X` | USD/INR | 3,378 | 2014-01-01 | 2026-12-23 | 74.6021 | 58.2780 | 96.8769 |

The author can share the original file with reviewers on request, for replication only.

## Licence

Code: MIT (see `LICENSE`). The data belong to their providers.
