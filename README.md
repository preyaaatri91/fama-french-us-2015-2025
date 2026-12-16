# Do the Fama-French Factors Still Earn Their Premia? US Equities, 2015–2025

Replication code for the paper by Ruchi Atri and Preyaa Atri.

All data are free and come from the
[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
The scripts download them automatically.

## Files

| Script | Reproduces |
|---|---|
| `main_analysis.py` | Table 1 (descriptive statistics), Table 2 (four-factor regressions), Table 4 (COVID break test, Feb–Apr 2020), Figure 2 (cumulative returns) |
| `grs_all_models.py` | Table 3 (Gibbons-Ross-Shanken test, CAPM to five-factor + momentum) |
| `ff5_covid_robustness.py` | Table 5 (COVID test, Feb–Dec 2020) and Table 6 (five-factor model) |

Sample: January 2015 – December 2025 (132 months). Newey-West standard errors with four lags.

## How to run

```
pip install -r requirements.txt
python main_analysis.py
python grs_all_models.py
python ff5_covid_robustness.py
```

Results are written to the folder `output`.

If the automatic download is blocked, download these five files from the library by hand,
put them in one folder, and add `--data-dir FOLDER` to each command:

- F-F_Research_Data_Factors_CSV.zip
- F-F_Momentum_Factor_CSV.zip
- F-F_Research_Data_5_Factors_2x3_CSV.zip
- 25_Portfolios_5x5_CSV.zip
- 6_Portfolios_2x3_CSV.zip

The French library revises its data from time to time, so later downloads can differ slightly
in the second decimal place.
