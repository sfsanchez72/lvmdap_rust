"""Balmer-line recovery of the inject-and-recover runs (30 Dec 2026).

usage: sim_recovery_balmer.py TRUTH_DAP OUT.csv K=RUN_DAP [K=RUN_DAP ...]
For each noise level K, compares the BEST C01 fluxes of H-delta, H-gamma, H-beta and H-alpha of the refit with the
truth fit, aperture by aperture: median relative bias, robust scatter (1.4826 MAD) and the median
|difference| / reported error. Apertures enter when the truth flux of the line is positive and both values are finite
(no detection cut), as in sim_recovery_compare.py.
"""
import csv
import os
import sys
import numpy as np
from astropy.io import fits

LINES = [("BEST_ELINES_B_1_C01", "Hdelta_4101.77"), ("BEST_ELINES_B_1_C01", "Hgamma_4340.49"),
         ("BEST_ELINES_B_2_C01", "Hbeta_4861.36"), ("BEST_ELINES_R_1_C01", "Halpha_6562.85")]

truth_path, out = sys.argv[1], sys.argv[2]
rows = []
for spec in sys.argv[3:]:
    k, run = spec.split("=", 1)
    if not os.path.exists(run):
        print(f"K={k}: no product {run}")
        continue
    for ext, line in LINES:
        col, ecol = f"flux_{line}_best_C01", f"e_flux_{line}_best_C01"
        t, r = fits.getdata(truth_path, ext), fits.getdata(run, ext)
        x, y, e = np.asarray(t[col], float), np.asarray(r[col], float), np.asarray(r[ecol], float)
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
        d = (y[ok] - x[ok]) / x[ok]
        ee = e[ok] / x[ok]
        good = np.isfinite(ee) & (ee > 0)
        rows.append({"K": k, "line": line, "n": int(ok.sum()),
                     "median_rel_bias": float(np.median(d)) if d.size else np.nan,
                     "robust_scatter": float(1.4826 * np.median(np.abs(d - np.median(d)))) if d.size else np.nan,
                     "median_abs_diff_over_error": float(np.median(np.abs(d[good]) / ee[good])) if good.any() else np.nan})
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"K={r['K']:>3} {r['line']:15s} n={r['n']:3d} bias={r['median_rel_bias']:+.4f} "
          f"scatter={r['robust_scatter']:.4f} |d|/err={r['median_abs_diff_over_error']:.3g}")
