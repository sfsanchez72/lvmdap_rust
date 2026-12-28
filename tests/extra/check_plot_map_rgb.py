"""Data parity of dap_tools.map_plot_DAP_rgb (matplotlib, with its scatter class) and src/plot_map_dap.rs::rgb_figure.

Inputs: SLITMAP ra/dec of the four binned SFrames (BINNED = 19) and three continuum-subtracted band sums measured on
their FLUX ([NII] 6583, Halpha, [OIII] 5007; some negative, some masked). Variants: the dap.py call (rgb_scale
(1, 1, 6), gamma 0.35, fsize 6, fs 15), the dap_clean_st_mw call (include_nonpositive), defaults, bin_size 1,
equal=False, explicit vmin/vmax, gamma 1 / 0.5 / 2 (NumPy fast scalar powers), two titles, masked coordinates,
all channels non-positive and an empty dynamic range (the two skip messages).
Matplotlib comes from a read-only conda environment (MPL_PY, default lvmdap-2.1.5); capture in plot_capture_map.py.
Compared exactly: printed lines, error text, whether a figure is saved, path, size, aspect, offsets, face colours,
marker diameter in data units, limits, labels and the channel titles (position, text, colour, fontsize, axes transform,
va='top').
Usage: check_plot_map_rgb.py REF BIN_ROOT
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
KEYS = ("flux_[NII]_6583.45_best_C01", "flux_Halpha_6562.85_best_C01", "flux_[OIII]_5006.84_best_C01")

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
        let (r, g, b) = (fv(p[2]), fv(p[3]), fv(p[4]));
        let rgb: Vec<[f64; 3]> = (0..r.len()).map(|i| [r[i], g[i], b[i]]).collect();
        let sc = fv(p[5]);
        let titles: Vec<String> = p[8].split(',').map(st).collect();
        let o = rgb_figure(&fv(p[0]), &fv(p[1]), &rgb, [sc[0], sc[1], sc[2]], f1(p[6]), f1(p[7]), &titles, &st(p[9]), f1(p[10]),
                           &st(p[11]), &st(p[12]), f1(p[13]), f1(p[14]), f1(p[15]), p[16] == "1", f1(p[17]), p[18] == "1");
        match o {
            Err(e) => println!("ERR {}", hx(&e)),
            Ok(o) => {
                let pr = if o.printed.is_empty() { "-".to_string() } else { o.printed.iter().map(|s| hx(s)).collect::<Vec<_>>().join(",") };
                match o.fig {
                    None => println!("NONE {pr}"),
                    Some(f) => {
                        let svg = render_rgb(&f); assert!(svg.starts_with("<svg"));
                        let off: Vec<f64> = f.x.iter().zip(&f.y).flat_map(|(a, b)| [*a, *b]).collect();
                        let rgba: Vec<f64> = f.colors.iter().flat_map(|c| [c[0], c[1], c[2], 1.0]).collect();
                        let texts: Vec<String> = f.texts.iter().map(|t| format!("{};{};{};{}", bits(&[t.0, t.1]), hx(&t.2), hx(&t.3), bits(&[t.4]))).collect();
                        println!("FIG {pr} {} {} {} {} {} {} {} {} {} {} {} {}", hx(&f.filename), bits(&[f.figsize.0, f.figsize.1]),
                                 f.aspect.map(|a| bits(&[a])).unwrap_or("auto".into()), if off.is_empty() { "-".into() } else { bits(&off) },
                                 if rgba.is_empty() { "-".into() } else { bits(&rgba) }, bits(&[f.diameter]), bits(&[f.xlim.0, f.xlim.1]),
                                 bits(&[f.ylim.0, f.ylim.1]), hx(&f.xlabel), hx(&f.ylabel), if texts.is_empty() { "-".into() } else { texts.join("|") }, f.x.len());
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


def band(wl, F, lo, hi, c1, c2):
    with np.errstate(all="ignore"):
        b = (wl > lo) & (wl < hi); c = ((wl > c1[0]) & (wl < c1[1])) | ((wl > c2[0]) & (wl < c2[1]))
        return np.nansum(F[:, b], axis=1) - b.sum() * np.nanmedian(F[:, c], axis=1)


def main():
    ref, root = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(1228)
    specs = []
    dap_kw = dict(rgb_key=KEYS, rgb_scale=(1, 1, 6), vmin=0, vmax=0.0, titles=("[NII]", r"H$\alpha$", "[OIII]"), fsize=6,
                  figs_dir="out", gamma=0.35, fig_type="png", fs=15)
    for k, p in enumerate(sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            t = h["SLITMAP"].data
            ra = np.asarray(t["ra"], float); dec = np.asarray(t["dec"], float)
            wl = np.asarray(h["WAVE"].data, float); F = np.asarray(h["FLUX"].data, float)
            binned = h[0].header.get("BINNED", 1) or 1
        n2 = band(wl, F, 6578, 6590, (6520, 6540), (6600, 6620))
        ha = band(wl, F, 6555, 6570, (6520, 6540), (6600, 6620))
        o3 = band(wl, F, 5000, 5013, (4960, 4975), (5030, 5050))
        for a in (n2, ha, o3):
            a[rng.choice(a.size, 4, replace=False)] = np.nan
        cols = {"ra": ra, "dec": dec, KEYS[0]: n2, KEYS[1]: ha, KEYS[2]: o3}
        specs.append((cols, dict(dap_kw, bin_size=binned, filename=f"lvm{k}_C01")))
        specs.append((cols, dict(rgb_key=KEYS, rgb_scale=(1, 1, 6), bin_size=binned, titles=("[NII] MW", r"H$\alpha$ MW", "[OIII] MW"),
                                 filename=f"lvm{k}_C02", fsize=6, figs_dir="o", gamma=0.35, fs=15, include_nonpositive=True)))
        if k == 0:
            specs += [(cols, dict(rgb_key=KEYS)),
                      (cols, dict(dap_kw, bin_size=1, filename="b1")),
                      (cols, dict(dap_kw, bin_size=binned, equal=False, filename="ne")),
                      (cols, dict(dap_kw, bin_size=binned, vmin=-2.0, vmax=30.0, filename="ex")),
                      (cols, dict(dap_kw, bin_size=binned, gamma=1.0, filename="g1")),
                      (cols, dict(dap_kw, bin_size=binned, gamma=0.5, filename="g05")),
                      (cols, dict(dap_kw, bin_size=binned, gamma=2.0, sf=1.4, filename="g2")),
                      (cols, dict(dap_kw, bin_size=binned, titles=("a", "b"), filename="t2")),
                      (dict(cols, ra=np.where(np.arange(ra.size) % 7 == 0, np.nan, ra)), dict(dap_kw, bin_size=binned, filename="mra")),
                      (dict(cols, **{kk: -np.abs(cols[kk]) for kk in KEYS}), dict(dap_kw, bin_size=binned, filename="neg")),
                      (cols, dict(dap_kw, vmin=5.0, vmax=1.0, filename="bad"))]
    defaults = dict(rgb_key=("flux_pe_6583.45", "flux_pe_6562.85", "flux_pe_5006.84"), rgb_scale=(1.0, 1.0, 1.0), vmin=0, vmax=0,
                    titles=("r", "g", "b"), filename="junk", fsize=5, figs_dir=".", fig_type="png", gamma=1.0, sf=1.0, fs=18,
                    equal=True, bin_size=1, include_nonpositive=False)
    cases, lines = [], []
    h = lambda s: "x" + s.encode().hex()
    J = lambda a: ",".join(hb(v) for v in a)
    for cols, kw in specs:
        a = dict(defaults, **kw)
        cases.append({"rgb": True, "cols": {kk: [float(v).hex() for v in val] for kk, val in cols.items()},
                      "kw": {kk: (list(v) if isinstance(v, tuple) else v) for kk, v in kw.items()}})
        lines.append(" ".join([J(cols["ra"]), J(cols["dec"]), *[J(cols[kk]) for kk in a["rgb_key"]], J(a["rgb_scale"]), hb(a["vmin"]),
                               hb(a["vmax"]), ",".join(h(t) for t in a["titles"]), h(a["filename"]), hb(a["fsize"]), h(a["figs_dir"]),
                               h(a["fig_type"]), hb(a["gamma"]), hb(a["sf"]), hb(a["fs"]), "1" if a["equal"] else "0", hb(a["bin_size"]),
                               "1" if a["include_nonpositive"] else "0"]))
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
            refusals += 1; print(f"case {i}: refused ({unhex(t[1])})"); continue
        if t[0] == "ERR" or "err" in p:
            if t[0] != "ERR" or p.get("err") != unhex(t[1]): d.append(f"py {p.get('err')} rs {o[:120]}")
        else:
            pr = [] if t[1] == "-" else [unhex(s) for s in t[1].split(",")]
            if pr != p["printed"]: d.append(f"printed {p['printed']} {pr}")
            if (t[0] == "FIG") != ("fig" in p):
                d.append("figure presence")
            elif t[0] == "FIG":
                nfig += 1; a = p["fig"]
                texts = [] if t[12] == "-" else [x.split(";") for x in t[12].split("|")]
                exp = {"path": unhex(t[2]), "size": t[3].split(","), "aspect": t[4], "offsets": [] if t[5] == "-" else t[5].split(","),
                       "rgba": [] if t[6] == "-" else t[6].split(","), "size_data": t[7], "xlim": t[8].split(","), "ylim": t[9].split(","),
                       "xlabel": unhex(t[10]), "ylabel": unhex(t[11]),
                       "texts": [[x[0].split(","), unhex(x[1]), unhex(x[2]), x[3], True, "top"] for x in texts]}
                for key, v in exp.items():
                    if a[key] != v: d.append(key)
                if a["nsaved"] != 1: d.append("nsaved")
                npts += int(t[13])
        if d:
            bad += 1; print(f"case {i}: MISMATCH {d[:8]}")
        else:
            print(f"case {i}: identical ({p.get('err') or ('figure' if 'fig' in p else 'no figure ' + str(p['printed']))})")
    print(f"map_plot_DAP_rgb (matplotlib vs kuva input): {len(specs)} cases, {nfig} figures, {npts} points; "
          f"{len(specs) - bad - refusals} identical, {refusals} refused, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
