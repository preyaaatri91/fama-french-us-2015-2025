"""
Paper 4 robustness checks: longer COVID window + Fama-French five-factor table.

What it does
  1. Downloads five free files from the Kenneth French Data Library
     (or reads them from a folder you give it).
  2. COVID test with a longer window (Feb-Dec 2020), next to the original
     window (Feb-Apr 2020), for Mkt-RF, SMB, HML, WML, RMW and CMA.
  3. Five-factor table:
       Panel A  RMW and CMA premia (mean, Newey-West t)
       Panel B  GRS test on the 25 size/book-to-market portfolios for the
                four-factor, five-factor and five-factor + momentum models,
                plus the mean absolute alpha
       Panel C  BIG LoBM alpha under the same three models (6 portfolios)
  4. Checks that the four-factor GRS and the original COVID test still
     match the paper, so we know the data vintage is the same.

Same settings as the paper: Jan 2015 - Dec 2025 (132 months),
Newey-West standard errors with 4 lags.

How to run
  pip install pandas numpy statsmodels scipy
  python ff5_covid_robustness.py
  (if the download is blocked:  python ff5_covid_robustness.py --data-dir FOLDER
   where FOLDER holds the five zip or csv files listed in FILES below)

Output: CSV files and check.txt in the folder "output".
Upload all of them back to the chat.
"""

import argparse
import io
import os
import re
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ff3": "F-F_Research_Data_Factors_CSV.zip",
    "mom": "F-F_Momentum_Factor_CSV.zip",
    "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "p25": "25_Portfolios_5x5_CSV.zip",
    "p6": "6_Portfolios_2x3_CSV.zip",
}
START, END = "2015-01", "2025-12"
NW_LAGS = 4
COVID_SHORT = ("2020-02", "2020-04")   # window used in the paper
COVID_LONG = ("2020-02", "2020-12")    # new, longer window

# Values printed in the paper, used only for the check file
PAPER = {"ff4_grs_F": 1.145, "ff4_grs_p": 0.310,
         "hml_shift_short": -6.37, "hml_t_short": -5.16,
         "biglobm_alpha_ff4": 0.16, "biglobm_t_ff4": 3.71}


# ---------------------------------------------------------------- loading
def read_text(key, data_dir):
    name = FILES[key]
    if data_dir:
        stem = name.replace("_CSV.zip", "")
        for cand in os.listdir(data_dir):
            low = cand.lower()
            if low == name.lower() or low in (stem.lower() + ".csv", stem.lower() + ".txt"):
                path = os.path.join(data_dir, cand)
                if low.endswith(".zip"):
                    with zipfile.ZipFile(path) as z:
                        return z.read(z.namelist()[0]).decode("latin-1")
                with open(path, encoding="latin-1") as f:
                    return f.read()
        sys.exit(f"Could not find {name} (or {stem}.csv) in {data_dir}")
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
    except Exception as e:
        sys.exit(f"Download of {name} failed ({e}).\n"
                 f"Download it by hand from {BASE + name}, put all five files in one folder,\n"
                 f"and run:  python ff5_covid_robustness.py --data-dir FOLDER")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def parse_first_monthly_block(text):
    """Return the first monthly table in a French-library CSV as a DataFrame (percent)."""
    lines = text.splitlines()
    header, rows, started = None, [], False
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if not started:
            if line.lstrip().startswith(",") and header is None:
                header = [p for p in parts[1:]]
            elif header is not None and re.fullmatch(r"\d{6}", parts[0] or ""):
                started = True
        if started:
            if re.fullmatch(r"\d{6}", parts[0] or ""):
                rows.append(parts[: len(header) + 1])
            else:
                break
    if header is None or not rows:
        raise ValueError("No monthly table found")
    df = pd.DataFrame(rows, columns=["date"] + header)
    df.index = pd.PeriodIndex(pd.to_datetime(df.pop("date"), format="%Y%m"), freq="M")
    df = df.apply(pd.to_numeric)
    df = df.replace([-99.99, -999], np.nan)
    df.columns = [c.strip() for c in df.columns]
    return df


def load(data_dir):
    d = {k: parse_first_monthly_block(read_text(k, data_dir)) for k in FILES}
    d["mom"] = d["mom"].rename(columns={d["mom"].columns[0]: "WML"})
    for k in d:
        d[k] = d[k].loc[START:END]
        if len(d[k]) != 132 or d[k].isna().any().any():
            sys.exit(f"{FILES[k]}: expected 132 complete months {START}..{END}, got {len(d[k])}")
    return d


# ---------------------------------------------------------------- tests
def nw_ols(y, X):
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})


def mean_test(s):
    r = nw_ols(s.values, np.ones((len(s), 1)))
    return r.params[0], r.tvalues[0], r.pvalues[0]


def covid_shift(s, window):
    dummy = ((s.index >= pd.Period(window[0], "M")) & (s.index <= pd.Period(window[1], "M"))).astype(float)
    r = nw_ols(s.values, sm.add_constant(dummy))
    normal, shift = r.params
    return dict(normal_mean=normal, covid_mean=normal + shift, shift=shift,
                t_shift=r.tvalues[1], p_shift=r.pvalues[1], months=int(dummy.sum()))


def grs(excess, factors):
    """Gibbons-Ross-Shanken test. excess: T x N, factors: T x L (both % per month)."""
    T, N = excess.shape
    L = factors.shape[1]
    X = sm.add_constant(factors.values)
    B, *_ = np.linalg.lstsq(X, excess.values, rcond=None)
    alpha = B[0]
    resid = excess.values - X @ B
    sigma = resid.T @ resid / T                      # maximum-likelihood, as in GRS (1989)
    mu = factors.values.mean(0)
    fc = factors.values - mu
    omega = (fc.T @ fc / T).reshape(L, L)
    F = (T - N - L) / N * (alpha @ np.linalg.solve(sigma, alpha)) / (1 + mu @ np.linalg.solve(omega, mu))
    p = 1 - stats.f.cdf(F, N, T - N - L)
    return F, p, N, T - N - L, np.abs(alpha).mean()


def alpha_t(y, factors):
    r = nw_ols(y.values, sm.add_constant(factors.values))
    return r.params[0], r.tvalues[0]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None, help="folder with the five French files (optional)")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = load(a.data_dir)
    ff3, mom, ff5, p25, p6 = d["ff3"], d["mom"], d["ff5"], d["p25"], d["p6"]

    # Factor sets. Four-factor uses the 3-factor file (as in the paper);
    # five-factor uses the 5-factor file, whose SMB is built differently.
    f4 = pd.concat([ff3[["Mkt-RF", "SMB", "HML"]], mom["WML"]], axis=1)
    f5 = ff5[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]]
    f6 = pd.concat([f5, mom["WML"]], axis=1)
    models = {"Four-factor (paper)": (f4, ff3["RF"]),
              "Five-factor": (f5, ff5["RF"]),
              "Five-factor + momentum": (f6, ff5["RF"])}

    # 1. COVID windows
    series = {"Mkt-RF": ff3["Mkt-RF"], "SMB": ff3["SMB"], "HML": ff3["HML"],
              "WML": mom["WML"], "RMW": ff5["RMW"], "CMA": ff5["CMA"]}
    rows = []
    for name, s in series.items():
        for label, w in [("Feb-Apr 2020 (paper)", COVID_SHORT), ("Feb-Dec 2020 (new)", COVID_LONG)]:
            rows.append(dict(factor=name, window=label, **covid_shift(s, w)))
    covid = pd.DataFrame(rows).round(4)
    covid.to_csv(os.path.join(a.out, "covid_long_window.csv"), index=False)

    # 2A. RMW and CMA premia
    pa = []
    for name in ["RMW", "CMA"]:
        m, t, p = mean_test(ff5[name])
        pa.append(dict(factor=name, mean=m, t_nw=t, p=p))
    pd.DataFrame(pa).round(4).to_csv(os.path.join(a.out, "ff5_panelA_premia.csv"), index=False)

    # 2B. GRS on 25 portfolios
    pb = []
    for name, (f, rf) in models.items():
        ex = p25.sub(rf, axis=0)
        F, p, d1, d2, mabs = grs(ex, f)
        pb.append(dict(model=name, GRS_F=F, GRS_p=p, dof1=d1, dof2=d2, mean_abs_alpha=mabs))
    panelB = pd.DataFrame(pb).round(4)
    panelB.to_csv(os.path.join(a.out, "ff5_panelB_grs.csv"), index=False)

    # 2C. BIG LoBM alpha (6 portfolios)
    big = [c for c in p6.columns if c.replace(" ", "").upper() == "BIGLOBM"]
    if not big:
        sys.exit(f"BIG LoBM column not found in 6-portfolio file: {list(p6.columns)}")
    pc = []
    for name, (f, rf) in models.items():
        al, t = alpha_t(p6[big[0]] - rf, f)
        pc.append(dict(model=name, alpha=al, t_nw=t))
    panelC = pd.DataFrame(pc).round(4)
    panelC.to_csv(os.path.join(a.out, "ff5_panelC_biglobm.csv"), index=False)

    # 3. Check against the paper
    ff4 = panelB.iloc[0]
    hml = covid[(covid.factor == "HML") & (covid.window.str.contains("paper"))].iloc[0]
    checks = [("Four-factor GRS F", ff4.GRS_F, PAPER["ff4_grs_F"]),
              ("Four-factor GRS p", ff4.GRS_p, PAPER["ff4_grs_p"]),
              ("HML COVID shift (Feb-Apr)", hml["shift"], PAPER["hml_shift_short"]),
              ("HML COVID t (Feb-Apr)", hml.t_shift, PAPER["hml_t_short"]),
              ("BIG LoBM alpha, four-factor", panelC.iloc[0].alpha, PAPER["biglobm_alpha_ff4"]),
              ("BIG LoBM t, four-factor", panelC.iloc[0].t_nw, PAPER["biglobm_t_ff4"])]
    lines = ["Check against the numbers already in the paper (small gaps = French data revisions)", ""]
    for lab, got, want in checks:
        ok = "OK" if abs(got - want) <= max(0.02, 0.03 * abs(want)) else "DIFFERENT"
        lines.append(f"{lab:32s} script {got:8.3f}   paper {want:8.3f}   {ok}")
    text = "\n".join(lines)
    with open(os.path.join(a.out, "check.txt"), "w") as fh:
        fh.write(text + "\n")

    for fn in ["covid_long_window.csv", "ff5_panelA_premia.csv", "ff5_panelB_grs.csv",
               "ff5_panelC_biglobm.csv", "check.txt"]:
        print(f"\n=== {fn}")
        with open(os.path.join(a.out, fn)) as fh:
            print(fh.read())
    print(f"Done. Results are in '{a.out}'.")


if __name__ == "__main__":
    main()
