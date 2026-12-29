"""Inject-and-recover summary for the Rust manuscript (29 Dec 2026).

usage: sim_recovery_compare.py TRUTH_DAP OUT.csv K=RUN_DAP [K=RUN_DAP ...]
For each noise level K, compares the refit with the truth fit fibre by fibre: median bias, robust scatter
(1.4826 MAD) and the median |difference| / reported error, for stellar and H-alpha quantities.
"""
import csv
import sys
import numpy as np
from astropy.io import fits

QUANT = [("RSP", "Av", "e_Av"), ("RSP", "Teff", "e_Teff"), ("RSP", "Log_g", "e_Log_g"), ("RSP", "Fe", "e_Fe"),
         ("RSP", "disp", "e_disp"), ("RSP", "z", "e_z"),
         ("BEST_ELINES_R_1_C01", "flux_Halpha_6562.85_best_C01", "e_flux_Halpha_6562.85_best_C01"),
         ("BEST_ELINES_R_1_C01", "vel_Halpha_6562.85_best_C01", "e_vel_Halpha_6562.85_best_C01"),
         ("BEST_ELINES_R_1_C01", "disp_Halpha_6562.85_best_C01", "e_disp_Halpha_6562.85_best_C01")]


def table(path, ext):
    return fits.getdata(path, ext)


truth_path, out = sys.argv[1], sys.argv[2]
rows = []
for spec in sys.argv[3:]:
    k, run = spec.split("=", 1)
    for ext, col, ecol in QUANT:
        t, r = table(truth_path, ext), table(run, ext)
        x, y, e = (np.asarray(t[col], float), np.asarray(r[col], float), np.asarray(r[ecol], float))
        ok = np.isfinite(x) & np.isfinite(y)
        if ext.startswith("BEST"):  # apertures with positive truth H-alpha flux
            ok &= np.asarray(t["flux_Halpha_6562.85_best_C01"], float) > 0
        d = y[ok] - x[ok]
        rel = col.startswith("flux")
        if rel:
            d = d / x[ok]
        ee = e[ok] / (x[ok] if rel else 1.0)
        good = np.isfinite(ee) & (ee > 0)
        rows.append({"K": k, "quantity": col, "n": int(ok.sum()), "relative": rel,
                     "median_bias": float(np.median(d)) if d.size else np.nan,
                     "robust_scatter": float(1.4826 * np.median(np.abs(d - np.median(d)))) if d.size else np.nan,
                     "median_abs_diff_over_error": float(np.median(np.abs(d[good]) / ee[good])) if good.any() else np.nan})
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"K={r['K']:>3} {r['quantity'][:30]:30s} n={r['n']:3d} bias={r['median_bias']:+.4g} "
          f"scatter={r['robust_scatter']:.4g} |d|/err={r['median_abs_diff_over_error']:.3g}")
