"""
GRS test for all five models on the 25 size/book-to-market portfolios,
computed one consistent way, so Table 3 and the five-factor results match.

Also prints three common variants of the GRS formula next to the values
currently in Table 3 of the paper, to show which one the paper used.

Run from the same folder as ff5_covid_robustness.py:
  python grs_all_models.py                 (downloads the data)
  python grs_all_models.py --data-dir FOLDER
Output: output/grs_all_models.csv and grs_variants.txt
"""
import argparse
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ff5_covid_robustness import load

PAPER_TABLE3 = {"CAPM": 1.250, "Three-factor": 1.160, "Four-factor": 1.145}


def grs_parts(excess, factors):
    T, N = excess.shape
    L = factors.shape[1]
    X = sm.add_constant(factors.values)
    B, *_ = np.linalg.lstsq(X, excess.values, rcond=None)
    a = B[0]
    e = excess.values - X @ B
    mu = factors.values.mean(0)
    f = factors.values - mu
    sig_unb = e.T @ e / (T - L - 1)
    sig_mle = e.T @ e / T
    om_mle = (f.T @ f / T).reshape(L, L)
    om_unb = (f.T @ f / (T - 1)).reshape(L, L)
    q_unb = a @ np.linalg.solve(sig_unb, a)
    q_mle = a @ np.linalg.solve(sig_mle, a)
    d_mle = 1 + mu @ np.linalg.solve(om_mle, mu)
    d_unb = 1 + mu @ np.linalg.solve(om_unb, mu)
    k = (T - N - L) / N
    return dict(
        # Gibbons-Ross-Shanken (1989) as in Campbell, Lo & MacKinlay (1997, eq. 5.3.23)
        # and Cochrane (2005, eq. 12.6): maximum-likelihood covariances (divide by T)
        standard=k * q_mle / d_mle,
        unbiased_sigma=k * q_unb / d_unb,
        double_scaled=(T / N) * ((T - N - L) / (T - L - 1)) * q_mle / d_mle,
        no_sharpe_adjustment=k * q_mle,
        T=T, N=N, L=L, mean_abs_alpha=np.abs(a).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load(a.data_dir)
    ff3, mom, ff5, p25 = d["ff3"], d["mom"], d["ff5"], d["p25"]
    models = {
        "CAPM": (ff3[["Mkt-RF"]], ff3["RF"]),
        "Three-factor": (ff3[["Mkt-RF", "SMB", "HML"]], ff3["RF"]),
        "Four-factor": (pd.concat([ff3[["Mkt-RF", "SMB", "HML"]], mom["WML"]], axis=1), ff3["RF"]),
        "Five-factor": (ff5[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]], ff5["RF"]),
        "Five-factor + momentum": (pd.concat([ff5[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]], mom["WML"]], axis=1), ff5["RF"]),
    }
    rows, var_lines = [], ["GRS F under four formula variants (paper's Table 3 value in brackets)", ""]
    for name, (f, rf) in models.items():
        r = grs_parts(p25.sub(rf, axis=0), f)
        d1, d2 = r["N"], r["T"] - r["N"] - r["L"]
        F = r["standard"]
        rows.append(dict(model=name, GRS_F=round(F, 3), GRS_p=round(1 - stats.f.cdf(F, d1, d2), 3),
                         dof1=d1, dof2=d2, mean_abs_alpha=round(r["mean_abs_alpha"], 3)))
        ref = PAPER_TABLE3.get(name)
        var_lines.append(f"{name:24s} standard {r['standard']:.3f} | unbiased_sigma {r['unbiased_sigma']:.3f} | "
                         f"double_scaled {r['double_scaled']:.3f} | no_sharpe_adjustment {r['no_sharpe_adjustment']:.3f}"
                         + (f"   [paper {ref:.3f}]" if ref else ""))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out, "grs_all_models.csv"), index=False)
    with open(os.path.join(a.out, "grs_variants.txt"), "w") as fh:
        fh.write("\n".join(var_lines) + "\n")
    print(out.to_string(index=False))
    print()
    print("\n".join(var_lines))
    print(f"\nDone. Upload grs_all_models.csv and grs_variants.txt from '{a.out}'.")


if __name__ == "__main__":
    main()
