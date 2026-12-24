"""
Cross-market extension: do the factor premia survive outside the US?

Regions: US, Developed, Developed ex US, Europe, Japan, Asia Pacific ex Japan,
North America. All data come free from the Kenneth R. French Data Library
(returns in US dollars; each region's market is its value-weight market
minus the US one-month T-bill).

Produces (in the folder "output"):
  table7_premia_by_region.csv        Monthly mean and Newey-West t of Mkt-RF, SMB,
                                     HML, WML, RMW, CMA, Jan 2015 - Dec 2025
  table8_before_after_2015.csv       Same factors, 1991-2014 vs 2015-2025, with a
                                     test of the change (post-2015 dummy)
  table9_model_fit_by_region.csv     Four-factor GRS test on each region's 25
                                     size/book-to-market portfolios, mean |alpha|,
                                     and the BIG LoBM (large growth) alpha
  table10_covid_by_region.csv        COVID crash shift (Feb-Apr 2020) per factor
  figure3_cumulative_value_by_region.png
  check_cross_market.txt             US numbers compared with the paper

Settings match the paper: Newey-West standard errors with 4 lags; GRS with
maximum-likelihood covariances (Gibbons, Ross & Shanken 1989).

Run (same folder as ff5_covid_robustness.py):
  python cross_market.py
  python cross_market.py --data-dir FOLDER   (if the download is blocked)
"""
import argparse
import io
import os
import sys
import urllib.request
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ff5_covid_robustness import parse_first_monthly_block

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
NW_LAGS = 4
POST = ("2015-01", "2025-12")
PRE = ("1991-01", "2014-12")       # international momentum starts Dec 1990
COVID = ("2020-02", "2020-04")

# region -> file names (3 factors, momentum, 5 factors, 6 portfolios, 25 portfolios)
US_FILES = ("F-F_Research_Data_Factors_CSV.zip", "F-F_Momentum_Factor_CSV.zip",
            "F-F_Research_Data_5_Factors_2x3_CSV.zip", "6_Portfolios_2x3_CSV.zip",
            "25_Portfolios_5x5_CSV.zip")


def intl(prefix, mom="Mom"):
    return (f"{prefix}_3_Factors_CSV.zip", f"{prefix}_{mom}_Factor_CSV.zip",
            f"{prefix}_5_Factors_CSV.zip", f"{prefix}_6_Portfolios_ME_BE-ME_CSV.zip",
            f"{prefix}_25_Portfolios_ME_BE-ME_CSV.zip")


REGIONS = {
    "US": US_FILES,
    "Developed": intl("Developed"),
    "Developed ex US": intl("Developed_ex_US"),
    "Europe": intl("Europe"),
    "Japan": intl("Japan"),
    "Asia Pacific ex Japan": intl("Asia_Pacific_ex_Japan", mom="MOM"),
    "North America": intl("North_America"),
}
FACTORS = ["Mkt-RF", "SMB", "HML", "WML", "RMW", "CMA"]

# US values printed in the paper, used only for the check file
PAPER = [("US Mkt-RF mean 2015-2025", 0.99), ("US Mkt-RF t 2015-2025", 3.16),
         ("US HML mean 2015-2025", -0.10), ("US four-factor GRS F", 1.053),
         ("US BIG LoBM alpha", 0.16), ("US BIG LoBM t", 3.71),
         ("US HML COVID shift", -6.38)]


# ------------------------------------------------------------------ data
def read_file(name, data_dir):
    if data_dir:
        stem = name.lower().replace("_csv.zip", "")
        for cand in os.listdir(data_dir):
            low = cand.lower()
            if low == name.lower() or low in (stem + ".csv", stem + ".txt"):
                path = os.path.join(data_dir, cand)
                if low.endswith(".zip"):
                    with zipfile.ZipFile(path) as z:
                        return z.read(z.namelist()[0]).decode("latin-1")
                with open(path, encoding="latin-1") as fh:
                    return fh.read()
        sys.exit(f"Could not find {name} in {data_dir}")
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
    except Exception as e:
        sys.exit(f"Download of {name} failed ({e}).\nDownload it from {BASE + name}, "
                 f"put all files in one folder and run: python cross_market.py --data-dir FOLDER")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def load_region(files, data_dir):
    f3, mom, f5, p6, p25 = (parse_first_monthly_block(read_file(n, data_dir)) for n in files)
    mom = mom.rename(columns={mom.columns[0]: "WML"})
    fac = pd.concat([f3[["Mkt-RF", "SMB", "HML", "RF"]], mom["WML"], f5[["RMW", "CMA"]]], axis=1)
    return fac, p6, p25


# ------------------------------------------------------------------ tests
def nw(y, X):
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})


def mean_t(s):
    s = s.dropna()
    r = nw(s.values, np.ones((len(s), 1)))
    return r.params[0], r.tvalues[0], len(s)


def shift_test(s, start, end):
    s = s.dropna()
    d = ((s.index >= pd.Period(start, "M")) & (s.index <= pd.Period(end, "M"))).astype(float)
    r = nw(s.values, sm.add_constant(d))
    return r.params[0], r.params[0] + r.params[1], r.params[1], r.tvalues[1], r.pvalues[1]


def grs(excess, factors):
    T, N = excess.shape
    L = factors.shape[1]
    X = sm.add_constant(factors.values)
    B, *_ = np.linalg.lstsq(X, excess.values, rcond=None)
    a = B[0]
    e = excess.values - X @ B
    mu = factors.values.mean(0)
    fc = factors.values - mu
    sig = e.T @ e / T
    om = (fc.T @ fc / T).reshape(L, L)
    F = (T - N - L) / N * (a @ np.linalg.solve(sig, a)) / (1 + mu @ np.linalg.solve(om, mu))
    return F, 1 - stats.f.cdf(F, N, T - N - L), N, T - N - L, np.abs(a).mean()


def big_growth_col(p6):
    for c in p6.columns:
        if c.replace(" ", "").upper() in ("BIGLOBM", "ME2BM1"):
            return c
    return p6.columns[3]          # 2x3 file order: small L/M/H, big L/M/H


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    t7, t8, t9, t10, cum = [], [], [], [], {}
    for region, files in REGIONS.items():
        fac, p6, p25 = load_region(files, a.data_dir)
        post = fac.loc[POST[0]:POST[1]]
        if len(post) != 132:
            sys.exit(f"{region}: expected 132 months for 2015-2025, got {len(post)}")

        # Table 7: premia 2015-2025
        for f in FACTORS:
            m, t, n = mean_t(post[f])
            t7.append(dict(region=region, factor=f, mean=m, t_nw=t, months=n))

        # Table 8: 1991-2014 vs 2015-2025
        both = fac.loc[PRE[0]:POST[1]]
        for f in FACTORS:
            s = both[f].dropna()
            pre_m, post_m, diff, t, p = shift_test(s, *POST)
            t8.append(dict(region=region, factor=f, pre_start=str(s.index[0]), pre_mean=pre_m,
                           post_mean=post_m, change=diff, t_change=t, p_change=p))

        # Table 9: four-factor model fit
        f4 = post[["Mkt-RF", "SMB", "HML", "WML"]]
        ex25 = p25.loc[POST[0]:POST[1]].sub(post["RF"], axis=0).dropna(axis=1)
        F, p, n1, n2, mabs = grs(ex25, f4)
        bg = big_growth_col(p6)
        r = nw((p6.loc[POST[0]:POST[1], bg] - post["RF"]).values, sm.add_constant(f4.values))
        t9.append(dict(region=region, GRS_F=F, GRS_p=p, portfolios=n1, dof2=n2,
                       mean_abs_alpha=mabs, big_growth_alpha=r.params[0], big_growth_t=r.tvalues[0]))

        # Table 10: COVID crash shift
        for f in ["Mkt-RF", "SMB", "HML", "WML"]:
            nm, cm, sh, t, p = shift_test(post[f], *COVID)
            t10.append(dict(region=region, factor=f, normal_mean=nm, covid_mean=cm,
                            shift=sh, t_shift=t, p_shift=p))

        cum[region] = ((1 + post["HML"] / 100).cumprod() - 1) * 100

    for name, rows, dp in [("table7_premia_by_region.csv", t7, 3), ("table8_before_after_2015.csv", t8, 3),
                           ("table9_model_fit_by_region.csv", t9, 3), ("table10_covid_by_region.csv", t10, 3)]:
        pd.DataFrame(rows).round(dp).to_csv(os.path.join(a.out, name), index=False)

    # Figure 3
    c = pd.DataFrame(cum)
    c.index = c.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=220)
    for col in c.columns:
        ax.plot(c.index, c[col], lw=2.2 if col == "US" else 1.4, label=col)
    ax.axhline(0, color="black", lw=0.7)
    ax.axvline(pd.Timestamp("2020-03-01"), color="grey", ls="--", lw=0.9)
    ax.set_xlabel("Year")
    ax.set_ylabel("Cumulative return (%)")
    ax.set_xlim(c.index[0], c.index[-1])
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "figure3_cumulative_value_by_region.png"))
    plt.close(fig)

    # Check US against the paper
    d7, d9, d10 = pd.DataFrame(t7), pd.DataFrame(t9), pd.DataFrame(t10)
    us7 = d7[d7.region == "US"].set_index("factor")
    us9 = d9[d9.region == "US"].iloc[0]
    us10 = d10[d10.region == "US"].set_index("factor")
    got = [us7.loc["Mkt-RF", "mean"], us7.loc["Mkt-RF", "t_nw"], us7.loc["HML", "mean"], us9.GRS_F,
           us9.big_growth_alpha, us9.big_growth_t, us10.loc["HML", "shift"]]
    lines = ["US results from this script compared with the paper", ""]
    for (lab, want), v in zip(PAPER, got):
        ok = "OK" if abs(v - want) <= max(0.02, 0.03 * abs(want)) else "DIFFERENT"
        lines.append(f"{lab:28s} script {v:8.3f}   paper {want:8.3f}   {ok}")
    with open(os.path.join(a.out, "check_cross_market.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nDone. Upload the cross-market files from '{a.out}' to the chat.")


if __name__ == "__main__":
    main()
