"""
Main analysis: Tables 1, 2 and 4 and Figure 2 of the paper.

  Table 1  Monthly factor descriptive statistics (full sample and three windows)
  Table 2  Four-factor regressions on the six size and book-to-market portfolios
  Table 4  COVID structural-break test (February-April 2020)
  Figure 2 Cumulative factor returns, 2015-2025

Settings: January 2015 - December 2025 (132 months), Newey-West standard
errors with 4 lags, Sharpe ratios annualised with sqrt(12).

Run:  python main_analysis.py            (downloads the data)
      python main_analysis.py --data-dir FOLDER
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from ff5_covid_robustness import COVID_SHORT, covid_shift, load, nw_ols

WINDOWS = {"Full sample": ("2015-01", "2025-12"),
           "Pre-COVID": ("2015-01", "2020-01"),
           "COVID window": COVID_SHORT,
           "Post-COVID": ("2020-05", "2025-12")}
EVENTS = ["2018-12", "2020-03", "2022-01"]   # 2018 selloff, COVID crash, 2022 bear market

# Values printed in the paper, used only for check_main.txt
PAPER = [("Table 1  Mkt-RF full mean", 0.99), ("Table 1  Mkt-RF full t", 3.15),
         ("Table 1  Mkt-RF full Sharpe", 0.76), ("Table 1  HML pre-COVID mean", -0.44),
         ("Table 2  BIG LoBM alpha", 0.16), ("Table 2  BIG LoBM t", 3.71),
         ("Table 2  ME2 BM2 alpha", -0.22), ("Table 2  ME2 BM2 t", -2.31),
         ("Table 4  HML shift", -6.37), ("Table 4  HML t", -5.16), ("Table 4  Mkt-RF shift", -3.71)]


def factors(d):
    return pd.concat([d["ff3"][["Mkt-RF", "SMB", "HML"]], d["mom"]["WML"]], axis=1)


def table1(f):
    rows = []
    for label, (a, b) in WINDOWS.items():
        sub = f.loc[a:b]
        for c in f.columns:
            s = sub[c]
            t = nw_ols(s.values, np.ones((len(s), 1))).tvalues[0]
            rows.append(dict(period=label, factor=c, mean=s.mean(), sd=s.std(ddof=1), min=s.min(),
                             max=s.max(), sharpe_ann=s.mean() / s.std(ddof=1) * np.sqrt(12), t_nw=t))
    return pd.DataFrame(rows).round(2)


def table2(d, f):
    p6, rf = d["p6"], d["ff3"]["RF"]
    X = sm.add_constant(f.values)
    rows = []
    for c in p6.columns:
        r = nw_ols((p6[c] - rf).values, X)
        rows.append(dict(portfolio=c, alpha=r.params[0], t_alpha=r.tvalues[0], b=r.params[1], s=r.params[2],
                         h=r.params[3], w=r.params[4], r2_pct=100 * r.rsquared))
    return pd.DataFrame(rows).round(2)


def table4(f):
    rows = []
    for c in f.columns:
        r = covid_shift(f[c], COVID_SHORT)
        rows.append(dict(factor=c, normal_mean=r["normal_mean"], covid_mean=r["covid_mean"], shift=r["shift"],
                         t_shift=r["t_shift"], p_shift=r["p_shift"], sig_5pct="yes" if r["p_shift"] < 0.05 else "no"))
    return pd.DataFrame(rows).round(3)


def figure2(f, path):
    cum = ((1 + f / 100).cumprod() - 1) * 100
    cum.index = cum.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=220)
    for c in cum.columns:
        ax.plot(cum.index, cum[c], label=c, lw=1.6)
    for e in EVENTS:
        ax.axvline(pd.Period(e, "M").to_timestamp(), color="grey", ls="--", lw=0.9)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_title("Figure 2. Cumulative Fama-French-Carhart Factor Returns, US (2015-2025)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Cumulative return (%)")
    ax.set_xlim(cum.index[0], cum.index[-1])
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load(a.data_dir)
    f = factors(d)

    t1, t2, t4 = table1(f), table2(d, f), table4(f)
    t1.to_csv(os.path.join(a.out, "table1_descriptive.csv"), index=False)
    t2.to_csv(os.path.join(a.out, "table2_four_factor_6portfolios.csv"), index=False)
    t4.to_csv(os.path.join(a.out, "table4_covid_break.csv"), index=False)
    figure2(f, os.path.join(a.out, "figure2_cumulative_returns.png"))

    def g(df, key, val, col):
        return float(df.loc[(df[key[0]] == key[1]) & (df[val[0]] == val[1]), col].iloc[0]) if val else \
            float(df.loc[df[key[0]] == key[1], col].iloc[0])
    big = [c for c in t2.portfolio if c.replace(" ", "").upper() == "BIGLOBM"][0]
    got = [g(t1, ("period", "Full sample"), ("factor", "Mkt-RF"), "mean"),
           g(t1, ("period", "Full sample"), ("factor", "Mkt-RF"), "t_nw"),
           g(t1, ("period", "Full sample"), ("factor", "Mkt-RF"), "sharpe_ann"),
           g(t1, ("period", "Pre-COVID"), ("factor", "HML"), "mean"),
           g(t2, ("portfolio", big), None, "alpha"), g(t2, ("portfolio", big), None, "t_alpha"),
           g(t2, ("portfolio", "ME2 BM2"), None, "alpha"), g(t2, ("portfolio", "ME2 BM2"), None, "t_alpha"),
           g(t4, ("factor", "HML"), None, "shift"), g(t4, ("factor", "HML"), None, "t_shift"),
           g(t4, ("factor", "Mkt-RF"), None, "shift")]
    lines = ["Check against the numbers in the paper (small gaps = French data revisions)", ""]
    for (lab, want), v in zip(PAPER, got):
        ok = "OK" if abs(v - want) <= max(0.02, 0.03 * abs(want)) else "DIFFERENT"
        lines.append(f"{lab:30s} script {v:8.2f}   paper {want:8.2f}   {ok}")
    with open(os.path.join(a.out, "check_main.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nDone. Tables and Figure 2 are in '{a.out}'.")


if __name__ == "__main__":
    main()
