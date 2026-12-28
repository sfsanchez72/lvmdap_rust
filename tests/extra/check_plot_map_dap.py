"""Data parity of dap_tools.map_plot_DAP (matplotlib, with its scatter class) and src/plot_map_dap.rs::map_figure.

Inputs: SLITMAP ra/dec of the four binned SFrames (BINNED = 19) and per-fibre values measured on their FLUX: the
median flux (med_flux_st) and a continuum-subtracted 6555-6570 A sum (flux_Halpha_6562.85_best_C01, negative for
some fibres), with some entries masked. Variants: the plasma (dap.py, dap_clean_st_mw) and Spectral (dap_v120)
colormaps, gamma 0.3/1, bin_size 1 and 19, include_nonpositive, explicit vmin/vmax, a title, sf, masked
coordinates, a single fibre, all values non-positive (skip message), an unsupported colormap (refused).
Matplotlib comes from a read-only conda environment (MPL_PY, default lvmdap-2.1.5).
Compared exactly: printed lines, error text, whether a figure is saved, its path and size, aspect, scatter offsets,
array and face colours, marker diameter in data units, norm vmin/vmax/gamma, colormap, limits, axis and colorbar labels.
Usage: check_plot_map_dap.py REF BIN_ROOT
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_wls import native_driver

MPL_PY = os.environ.get("MPL_PY", str(Path.home() / "miniconda3/envs/lvmdap-2.1.5/bin/python3"))
HERE = Path(__file__).resolve().parent

RUST = r"""
use std::io::Read;
use lvmdap_rs::plot_map_dap::*;
fn f1(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn fv(s: &str) -> Vec<f64> { if s == "-" { vec![] } else { s.split(',').map(f1).collect() } }
fn hx(s: &str) -> String { format!("x{}", s.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }
fn st(s: &str) -> String { String::from_utf8((1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn bits(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    for l in inp.lines() {
        let p: Vec<&str> = l.split(' ').collect();
        let title = if p[6] == "N" { None } else { Some(st(p[6])) };
        let r = map_figure(&fv(p[0]), &fv(p[1]), &fv(p[2]), &st(p[3]), f1(p[4]), f1(p[5]), title.as_deref(), &st(p[7]), &st(p[8]),
                           f1(p[9]), &st(p[10]), &st(p[11]), f1(p[12]), f1(p[13]), f1(p[14]), p[15] == "1");
        match r {
            Err(e) => println!("ERR {}", hx(&e)),
            Ok(o) => {
                let pr: Vec<String> = o.printed.iter().map(|s| hx(s)).collect();
                match o.fig {
                    None => println!("NONE {}", if pr.is_empty() { "-".into() } else { pr.join(",") }),
                    Some(f) => {
                        let svg = render(&f); assert!(svg.starts_with("<svg"));
                        let off: Vec<f64> = f.x.iter().zip(&f.y).flat_map(|(a, b)| [*a, *b]).collect();
                        let rgba: Vec<f64> = f.rgba.iter().flat_map(|c| c.iter().copied()).collect();
                        println!("FIG {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}", if pr.is_empty() { "-".into() } else { pr.join(",") },
                                 hx(&f.filename), bits(&[f.figsize.0, f.figsize.1]), bits(&[f.aspect]), bits(&off), bits(&f.c), bits(&rgba),
                                 bits(&[f.diameter]), bits(&[f.vmin]), bits(&[f.vmax]), bits(&[f.gamma]), hx(&f.cmap),
                                 bits(&[f.xlim.0, f.xlim.1]), bits(&[f.ylim.0, f.ylim.1]), hx(&f.xlabel), hx(&f.ylabel), hx(&f.cbar_label), f.x.len());
                    }
                }
            }
        }
    }
}
"""


def hb(v):
    return f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}"


def unhex(s):
    return bytes.fromhex(s[1:]).decode()


def main():
    ref, root = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(1227)
    specs = []
    for k, p in enumerate(sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            t = h["SLITMAP"].data
            ra = np.asarray(t["ra"], float); dec = np.asarray(t["dec"], float)
            wl = np.asarray(h["WAVE"].data, float); F = np.asarray(h["FLUX"].data, float)
            binned = h[0].header.get("BINNED", 1) or 1
        with np.errstate(all="ignore"):
            med = np.nanmedian(F, axis=1)
            band = (wl > 6555) & (wl < 6570); cont = ((wl > 6520) & (wl < 6540)) | ((wl > 6590) & (wl < 6610))
            ha = np.nansum(F[:, band], axis=1) - band.sum() * np.nanmedian(F[:, cont], axis=1)
        ha[rng.choice(ha.size, 5, replace=False)] = np.nan
        cols = {"ra": ra, "dec": dec, "med_flux_st": med, "flux_Halpha_6562.85_best_C01": ha}
        cm = ["plasma", "Spectral"][k % 2]
        for field in ("flux_Halpha_6562.85_best_C01", "med_flux_st"):
            specs.append((cols, dict(line=field, bin_size=binned, vmin=0, vmax=0, title=None, filename=f"lvm{k}_{field}", cmap=cm,
                                     fsize=8, figs_dir="out", fig_type="png", gamma=0.3)))
        if k == 0:
            f = "flux_Halpha_6562.85_best_C01"
            specs += [(cols, dict(line=f, bin_size=1, filename="b1", cmap="Spectral", fsize=8, gamma=1.0)),
                      (cols, dict(line=f, bin_size=binned, include_nonpositive=True, title="Subtracted MW Hα flux (C02)", filename="mw",
                                  cmap="plasma", fsize=8, figs_dir="o", fig_type="pdf", gamma=0.3)),
                      (cols, dict(line=f, vmin=-5.0, vmax=40.0, cmap="plasma", gamma=0.5, sf=1.7, bin_size=binned)),
                      (cols, dict(line="med_flux_st", cmap="viridis", gamma=0.3)),
                      (dict(cols, **{f: -np.abs(ha)}), dict(line=f, cmap="plasma", gamma=0.3)),
                      (dict(cols, ra=np.where(np.arange(ra.size) % 9 == 0, np.nan, ra)), dict(line="med_flux_st", cmap="plasma", bin_size=binned, gamma=0.3)),
                      ({kk: v[3:4] for kk, v in cols.items()}, dict(line="med_flux_st", cmap="plasma", bin_size=binned, gamma=0.3)),
                      ({kk: v[3:4] for kk, v in cols.items()}, dict(line="med_flux_st", cmap="Spectral", bin_size=1, gamma=0.3))]
    defaults = dict(vmin=0, vmax=0, title=None, filename="junk", cmap="Spectral", fsize=5, figs_dir=".", fig_type="png",
                    gamma=1.0, sf=1.0, bin_size=1, include_nonpositive=False)
    cases, lines = [], []
    h = lambda s: "x" + s.encode().hex()
    for cols, kw in specs:
        cases.append({"cols": {kk: [float(v).hex() for v in val] for kk, val in cols.items()}, "kw": kw})
        a = dict(defaults, **kw)
        c = cols[a["line"]]
        lines.append(" ".join([",".join(hb(v) for v in cols["ra"]), ",".join(hb(v) for v in cols["dec"]), ",".join(hb(v) for v in c),
                               h(a["line"]), hb(a["vmin"]), hb(a["vmax"]), "N" if a["title"] is None else h(a["title"]), h(a["filename"]),
                               h(a["cmap"]), hb(a["fsize"]), h(a["figs_dir"]), h(a["fig_type"]), hb(a["gamma"]), hb(a["sf"]),
                               hb(a["bin_size"]), "1" if a["include_nonpositive"] else "0"]))
    with tempfile.TemporaryDirectory() as tmp:
        cj = Path(tmp) / "cases.json"; cj.write_text(json.dumps(cases))
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env["MPLBACKEND"] = "Agg"; env["MPLCONFIGDIR"] = tmp
        py = json.loads(subprocess.check_output([MPL_PY, "-I", str(HERE / "plot_capture_map.py"), ref, str(cj)], env=env))
        with native_driver(None, RUST, features="openblas64 plots") as run:
            out = run(("\n".join(lines) + "\n").encode()).decode().splitlines()
    bad = refusals = nfig = npts = 0
    for i, (p, o) in enumerate(zip(py, out)):
        t = o.split(" "); d = []
        if t[0] == "ERR" and unhex(t[1]).startswith("Unsupported"):
            refusals += 1; print(f"case {i}: refused ({unhex(t[1])}); python {'saved a figure' if 'fig' in p else p}"); continue
        if t[0] == "ERR" or "err" in p:
            if t[0] != "ERR" or p.get("err") != unhex(t[1]): d.append(f"py {p.get('err')} rs {o[:120]}")
        else:
            pr = [] if t[1] == "-" else [unhex(s) for s in t[1].split(",")]
            if pr != p["printed"]: d.append(f"printed {p['printed']} {pr}")
            if t[0] == "NONE":
                if "fig" in p: d.append("figure presence")
            elif "fig" not in p:
                d.append("figure presence")
            else:
                nfig += 1; a = p["fig"]
                exp = {"path": unhex(t[2]), "size": t[3].split(","), "aspect": t[4], "offsets": t[5].split(",") if int(t[18]) else [],
                       "array": t[6].split(",") if int(t[18]) else [], "rgba": t[7].split(",") if int(t[18]) else [], "size_data": t[8],
                       "vmin": t[9], "vmax": t[10], "gamma": t[11], "cmap": unhex(t[12]), "xlim": t[13].split(","), "ylim": t[14].split(","),
                       "xlabel": unhex(t[15]), "ylabel": unhex(t[16]), "cbar": unhex(t[17])}
                for key, v in exp.items():
                    if a[key] != v: d.append(f"{key}")
                if a["nsaved"] != 1: d.append("nsaved")
                npts += int(t[18])
        if d:
            bad += 1; print(f"case {i}: MISMATCH {d[:8]}")
        else:
            print(f"case {i}: identical ({p.get('err') or ('figure' if 'fig' in p else 'no figure ' + str(p['printed']))})")
    print(f"map_plot_DAP (matplotlib vs kuva input): {len(specs)} cases, {nfig} figures, {npts} points; "
          f"{len(specs) - bad - refusals} identical, {refusals} refused, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
