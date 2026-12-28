"""Two-component and Gaia-cleaning summary of an lvm-dap-conf frame, Python against Rust (read-only products).

Usage: twocomp_gaia_report.py PY_DIR RS_DIR LABEL SFRAME LOG OUT_DIR

PY_DIR / RS_DIR hold the products of the two runs ({LABEL}.dap.fits.gz, {LABEL}.model.fits.gz, compact profile);
SFRAME is the input frame (for the spectra before the Gaia star subtraction); LOG is the Python run log (the
per-fibre "not cleaned" reasons). Writes to OUT_DIR: summary.json (tables for the dashboard), maps.png (H-alpha
flux and velocity of C01 and C02, Python and Rust) and spec_<fiberid>.png (5 fibres, 3 panels each).

Nothing is fitted or recomputed: every number comes from the products. The total model is the compact-product
sum used by lvmdap.production_products (stellar + C01, + C02 where it is non-zero); the residual is observed -
total. Needs matplotlib (run with the plotting environment).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = 299792.458
# rest wavelengths (air, as in the DAP line lists) marked on the panels
LINES = {"[OII]3726": 3726.03, "[OII]3729": 3728.82, "H9": 3835.39, "[NeIII]3869": 3868.75, "H8": 3889.05,
         "Heps": 3970.07, "Hdelta": 4101.74, "Hgamma": 4340.47, "Hbeta": 4861.36, "[OIII]4959": 4958.91,
         "[OIII]5007": 5006.84, "HeI5876": 5875.62, "[OI]6300": 6300.30, "[NII]6548": 6548.05, "Halpha": 6562.85,
         "[NII]6583": 6583.45, "[SII]6716": 6716.44, "[SII]6731": 6730.82, "[SIII]9069": 9068.6, "[SIII]9531": 9531.1}
PANELS = [("full range", 3600.0, 9800.0), ("[OII] 3726,3729 to Hdelta", 3710.0, 4210.0), ("Halpha + [NII]", 6535.0, 6605.0)]


def load(d, label):
    dap = fits.open(Path(d) / f"{label}.dap.fits.gz")
    mod = fits.open(Path(d) / f"{label}.model.fits.gz")
    names = [mod[0].header[f"NAME{k}"] for k in range(mod[0].data.shape[0])]
    h = mod[0].header
    wave = h["CRVAL1"] + h["CDELT1"] * (np.arange(mod[0].data.shape[2]) + 1 - h["CRPIX1"])
    col = {}
    for x in dap:
        if isinstance(x, fits.BinTableHDU):
            for c in x.columns.names:
                if re.fullmatch(r"(flux|vel|e_flux|e_vel)_Halpha_6562\.85_best_C0[12]", c):
                    col[c] = (np.ma.asarray(x.data[c], dtype=float).filled(np.nan), x.columns[c].unit, np.asarray(x.data["id"]))
    return dict(pt=dap["PT"].data, col=col, data=mod[0].data.astype(float), err=mod["ERROR"].data.astype(float),
                names=names, wave=wave)


def planes(r, i):
    n = r["names"]
    obs, st = r["data"][n.index("org_spec"), i], r["data"][n.index("model_spec"), i]
    c1 = r["data"][n.index("gas_model_best_C01"), i]
    c2 = r["data"][n.index("gas_model_best_C02"), i] if "gas_model_best_C02" in n else np.zeros_like(obs)
    fc = r["data"][n.index("gas_model_forced_C02"), i] if "gas_model_forced_C02" in n else np.zeros_like(obs)
    total = st + c1
    total = np.where(c2 != 0, total + c2, total)
    return dict(obs=obs, err=r["err"][i], stellar=st, c01=c1, c02=c2, c02f=fc, total=total, res=obs - total)


def stats(v):
    v = v[np.isfinite(v)]
    return dict(n=int(v.size), median=float(np.median(v)) if v.size else None,
                min=float(v.min()) if v.size else None, max=float(v.max()) if v.size else None)


def fmt(x):
    return "-" if x is None else (f"{x:.6g}" if isinstance(x, float) else str(x))


def main():
    pyd, rsd, label, sframe, log, out = sys.argv[1:7]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    P, R = load(pyd, label), load(rsd, label)
    pt = P["pt"]
    fid = np.asarray(pt["fiberid"])
    tables = []

    # 1. two components
    rows = []
    for v in (0, 1, 2, -1):
        rows.append([f"MWCOMP = {v}", int((np.asarray(P["pt"]["MWCOMP"]) == v).sum()), int((np.asarray(R["pt"]["MWCOMP"]) == v).sum())])
    rows.append(["second component detected (PT second)", int(np.asarray(P["pt"]["second"]).sum()), int(np.asarray(R["pt"]["second"]).sum())])
    tables.append(dict(caption="Fibres per MWCOMP value and with a detected second component", header=["", "Python", "Rust"], rows=rows))
    rows = []
    for comp in ("C01", "C02"):
        for q in ("flux", "vel"):
            k = f"{q}_Halpha_6562.85_best_{comp}"
            a, b = stats(P["col"][k][0]), stats(R["col"][k][0])
            unit = P["col"][k][1] or ("km/s" if q == "vel" else "product units, no TUNIT")
            rows.append([f"H-alpha {q} {comp} [{unit}]", a["n"], fmt(a["median"]), f"{fmt(a['min'])} .. {fmt(a['max'])}",
                         b["n"], fmt(b["median"]), f"{fmt(b['min'])} .. {fmt(b['max'])}"])
    tables.append(dict(caption="H-alpha BEST measurements (finite values)",
                       header=["", "N (Py)", "median (Py)", "range (Py)", "N (Rs)", "median (Rs)", "range (Rs)"], rows=rows))

    # 2. Gaia cleaning
    text = Path(log).read_text(errors="replace")
    missing = sorted(int(m) for m in re.findall(r"Gaia star subtract fiber (\d+): not cleaned \(missing Gaia parameters\)", text))
    nofit = sorted(int(m) for m in re.findall(r"Gaia star subtract fiber (\d+): not cleaned \(no usable star fit\)", text))
    summ = re.findall(r"# Gaia star cleaning: .*", text)
    rows = []
    for side, r in (("Python", P), ("Rust", R)):
        t = r["pt"]
        star = np.asarray(t["gaia_mw_star"], bool)
        cl = np.asarray(t["cleaned"], bool)
        warn = np.asarray(t["gaia_clean_warning"]) != 0
        rest = sorted(set(fid[star & ~cl].tolist()) - set(missing) - set(nofit))
        rows.append([side, int(star.sum()), int(cl.sum()), int((star & ~cl).sum()), int(warn.sum())])
    tables.append(dict(caption="Gaia foreground-star cleaning (subtraction method)",
                       header=["", "fibres with a foreground Gaia star", "subtracted", "not subtracted", "gaia_clean_warning"], rows=rows))
    star = np.asarray(pt["gaia_mw_star"], bool)
    cl = np.asarray(pt["cleaned"], bool)
    rest = sorted(set(fid[star & ~cl].tolist()) - set(missing) - set(nofit))
    same = all(np.array_equal(np.asarray(P["pt"][k]), np.asarray(R["pt"][k])) for k in ("gaia_mw_star", "cleaned", "gaia_clean_warning"))
    tables.append(dict(caption="Gaia cleaning per fibre (fibre ids; Python flags" + (", identical in Rust)" if same else "; Rust differs!)"),
                       header=["group", "N", "fibre ids"],
                       rows=[["subtracted", int(cl.sum()), " ".join(map(str, fid[cl]))],
                             ["not subtracted: missing Gaia parameters", len(missing), " ".join(map(str, missing))],
                             ["not subtracted: no usable star fit", len(nofit), " ".join(map(str, nofit))],
                             ["not subtracted: fewer than 6 eligible neighbour fibres in the two rings", len(rest), " ".join(map(str, rest))]]
                       + [["run summary (log)", "", s] for s in summ]))

    # maps
    ra, dec = np.asarray(pt["ra"], float), np.asarray(pt["dec"], float)
    fig, ax = plt.subplots(2, 4, figsize=(20, 9.5))
    for row, (side, r) in enumerate((("Python", P), ("Rust", R))):
        for k, (comp, q) in enumerate([("C01", "flux"), ("C01", "vel"), ("C02", "flux"), ("C02", "vel")]):
            v = r["col"][f"{q}_Halpha_6562.85_best_{comp}"][0]
            a = ax[row, k]
            if q == "flux":
                pos = v[np.isfinite(v) & (v > 0)]
                vv = np.log10(np.where(v > 0, v, np.nan))
                lo, hi = (np.percentile(np.log10(pos), [2, 98]) if pos.size else (0, 1))
                cmap, lab = "plasma", f"log10 H-alpha flux {comp}"
            else:
                vv = v
                lo, hi = np.nanpercentile(v, [2, 98]) if np.isfinite(v).any() else (0, 1)
                cmap, lab = "RdBu_r", f"H-alpha velocity {comp} [km/s]"
            sc = a.scatter(ra, dec, c=vv, cmap=cmap, vmin=lo, vmax=hi, s=260, marker="h", edgecolors="none")
            plt.colorbar(sc, ax=a, label=lab)
            a.set_title(f"{side}: {lab}")
            a.invert_xaxis()
            a.set_aspect(1 / np.cos(np.deg2rad(np.nanmedian(dec))))
            a.set_xlabel("RA [deg]")
            a.set_ylabel("Dec [deg]")
    fig.tight_layout()
    fig.savefig(out / "maps.png", dpi=90)
    plt.close(fig)
    figures = [dict(file="maps.png", caption="H-alpha flux (log) and velocity of C01 and C02; top Python, bottom Rust")]

    # 3. five fibres
    f1 = P["col"]["flux_Halpha_6562.85_best_C01"][0]
    f2 = P["col"]["flux_Halpha_6562.85_best_C02"][0]
    v1 = P["col"]["vel_Halpha_6562.85_best_C01"][0]
    v2 = P["col"]["vel_Halpha_6562.85_best_C02"][0]
    wave = P["wave"]
    band = (wave > 6000) & (wave < 6500)
    cont = np.array([np.nanmedian(P["data"][P["names"].index("model_spec"), i, band]) for i in range(len(fid))])
    chosen, used = [], set()

    def pick(name, score, ok=None):
        s = np.where(np.isfinite(score) & (True if ok is None else ok), score, -np.inf)
        for i in np.argsort(-s, kind="stable"):
            if np.isfinite(s[i]) and i not in used:
                used.add(i)
                chosen.append((name, int(i)))
                return

    pick("bright H II region (largest H-alpha C01 flux)", f1)
    pick("dominated by stars (largest stellar continuum / H-alpha C01 flux, no Gaia star)", cont * 50.0 / f1, ~star)
    gfrac = np.asarray(pt["gaia_frac"], float)
    pick("Gaia star subtracted (largest gaia_frac among cleaned fibres)", gfrac, cl)
    pick("strongest C02 (largest H-alpha C02 flux)", f2)
    pick("faint (smallest H-alpha C01 flux)", -f1)
    sfr = fits.open(sframe)
    slit_fid = np.asarray(sfr["SLITMAP"].data["fiberid"])
    maxdiff_rows = []
    for name, i in chosen:
        a, b = planes(P, i), planes(R, i)
        d = {k: float(np.nanmax(np.abs(a[k] - b[k]))) if np.isfinite(a[k] - b[k]).any() else 0.0 for k in a}
        dmax = max(d.values())
        nan_mismatch = sum(int((np.isnan(a[k]) != np.isnan(b[k])).sum()) for k in a)
        maxdiff_rows.append([name, int(fid[i]), f"{dmax:.3g}", nan_mismatch])
        orig = None
        if cl[i]:
            r = np.flatnonzero(slit_fid == fid[i])[0]
            ivar = sfr["IVAR"].data[r].astype(float)
            orig = (sfr["FLUX"].data[r].astype(float), np.where(ivar > 0, 1 / np.sqrt(np.where(ivar > 0, ivar, 1)), np.nan))
        fig, axs = plt.subplots(2, 3, figsize=(22, 8.5), gridspec_kw=dict(height_ratios=[3, 1]), sharex="col")
        for k, (ptitle, lo, hi) in enumerate(PANELS):
            m = (wave >= lo) & (wave <= hi)
            ax, axr = axs[0, k], axs[1, k]
            w = wave[m]
            if orig is not None:
                ax.plot(w, orig[0][m], color="0.6", lw=0.8, label="SFrame before Gaia star subtraction")
            ax.fill_between(w, a["obs"][m] - a["err"][m], a["obs"][m] + a["err"][m], color="0.85", step="mid", lw=0, label="observed +- error")
            ax.plot(w, a["obs"][m], color="k", lw=0.8, label="observed (Python)")
            for key, c, lab in (("stellar", "tab:orange", "stellar"), ("c01", "tab:blue", "gas C01"), ("c02", "tab:green", "gas C02"),
                                ("c02f", "olive", "gas C02 forced (not in total)"), ("total", "tab:red", "total model")):
                ax.plot(w, a[key][m], color=c, lw=1.0, label=f"{lab} (Python)")
                ax.plot(w, b[key][m], color=c, lw=1.0, ls=(0, (3, 3)), label=f"{lab} (Rust)")
            axr.plot(w, a["res"][m], color="k", lw=0.7, label="residual (Python)")
            axr.plot(w, b["res"][m], color="tab:purple", lw=0.7, ls=(0, (3, 3)), label="residual (Rust)")
            axr.axhline(0, color="0.5", lw=0.5)
            # y range from this panel's own data
            ys = [a[x][m] for x in ("obs", "stellar", "c01", "c02", "total")] + [b["total"][m]]
            if orig is not None:
                ys.append(orig[0][m])
            yv = np.concatenate([y[np.isfinite(y)] for y in ys]) if ys else np.array([0.0, 1.0])
            if yv.size:
                y0, y1 = np.percentile(yv, 0.5), yv.max()
                pad = 0.08 * (y1 - y0 if y1 > y0 else 1.0)
                ax.set_ylim(min(y0, 0) - pad, y1 + pad)
            rv = a["res"][m][np.isfinite(a["res"][m])]
            if rv.size:
                r0, r1 = np.percentile(rv, [0.5, 99.5])
                pad = 0.1 * (r1 - r0 if r1 > r0 else 1.0)
                axr.set_ylim(r0 - pad, r1 + pad)
            for comp, v, c in (("C01", v1[i], "tab:blue"), ("C02", v2[i], "tab:green")):
                if not np.isfinite(v):
                    continue
                for ln, l0 in LINES.items():
                    lo_obs = l0 * (1 + v / C)
                    if lo <= lo_obs <= hi:
                        ax.axvline(lo_obs, color=c, lw=0.6, ls=":", alpha=0.8)
                        if k > 0:
                            ax.text(lo_obs, 0.98 if comp == "C01" else 0.90, f"{ln} {comp}", transform=ax.get_xaxis_transform(),
                                    rotation=90, va="top", ha="right", fontsize=7, color=c)
            ax.set_title(f"{ptitle}  ({lo:.0f}-{hi:.0f} A)")
            axr.set_xlabel("observed wavelength [A]")
            ax.set_ylabel("flux")
            axr.set_ylabel("residual")
            axr.set_xlim(lo, hi)
        axs[0, 0].legend(fontsize=7, ncol=2, loc="upper right")
        axs[1, 0].legend(fontsize=7, loc="upper right")
        fig.suptitle(f"fibre {fid[i]}: {name}.  MWCOMP={pt['MWCOMP'][i]}, second={bool(pt['second'][i])}, "
                     f"forced_status={pt['forced_status'][i]:g}.  v(C01) = {v1[i]:.1f} km/s, v(C02) = {v2[i]:.1f} km/s.  "
                     f"Largest |Python - Rust| over the plotted spectra: {dmax:.3g}", fontsize=11)
        fig.tight_layout()
        fn = f"spec_{fid[i]}.png"
        fig.savefig(out / fn, dpi=80)
        plt.close(fig)
        figures.append(dict(file=fn, caption=f"fibre {fid[i]}: {name}; largest |Python - Rust| = {dmax:.3g}"))
    tables.append(dict(caption="Selected fibres and the largest Python - Rust difference in their observed, error, stellar, "
                               "C01, C02, forced C02, total and residual spectra (total = stellar + C01 + C02 best, as "
                               "lvmdap.production_products; the forced C02 plane is shown but not added)", header=["fibre", "fibre id", "max |Py - Rs|", "NaN mismatches"],
                       rows=maxdiff_rows))
    json.dump(dict(title=f"{label}: two components and Gaia cleaning, Python vs Rust", tables=tables, figures=figures),
              open(out / "summary.json", "w"), indent=1)
    for t in tables:
        print("##", t["caption"])
        for r in t["rows"]:
            print("  ", r)


if __name__ == "__main__":
    main()
