# Do the Fama-French Factors Still Earn Their Premia? Evidence from the US and Six International Regions, 2015–2025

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
| `cross_market.py` | Table 7 (premia by region), Table 8 (1991–2014 vs 2015–2025), Table 9 (four-factor GRS and big-growth alpha by region), Table 10 (COVID test by region), Figure 3 (cumulative value returns by region) |

Main sample: January 2015 – December 2025 (132 months). Comparison period for Table 8:
January 1991 – December 2014. Newey-West standard errors with four lags; GRS test with
maximum-likelihood covariance matrices.

Regions: US, Developed, Developed ex US, Europe, Japan, Asia Pacific ex Japan, North America.
International returns are in US dollars, and each regional market factor is the region's
value-weighted market return minus the US one-month Treasury bill rate.

## How to run

```
pip install -r requirements.txt
python main_analysis.py
python grs_all_models.py
python ff5_covid_robustness.py
python cross_market.py
```

Results are written to the folder `output`. `cross_market.py` also writes
`check_cross_market.txt`, which compares its US numbers with the US tables.

If the automatic download is blocked, download the files from the library by hand,
put them in one folder, and add `--data-dir FOLDER` to each command.

US files:

- F-F_Research_Data_Factors_CSV.zip
- F-F_Momentum_Factor_CSV.zip
- F-F_Research_Data_5_Factors_2x3_CSV.zip
- 25_Portfolios_5x5_CSV.zip
- 6_Portfolios_2x3_CSV.zip

International files, for each region prefix (`Developed`, `Developed_ex_US`, `Europe`,
`Japan`, `Asia_Pacific_ex_Japan`, `North_America`):

- {prefix}_3_Factors_CSV.zip
- {prefix}_Mom_Factor_CSV.zip (Asia Pacific ex Japan: `Asia_Pacific_ex_Japan_MOM_Factor_CSV.zip`)
- {prefix}_5_Factors_CSV.zip
- {prefix}_6_Portfolios_ME_BE-ME_CSV.zip
- {prefix}_25_Portfolios_ME_BE-ME_CSV.zip

The French library revises its data from time to time, so later downloads can differ slightly
in the second decimal place.
