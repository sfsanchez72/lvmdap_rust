"""Data parity of dap_tools.plotty (matplotlib) and src/plot_map_dap.rs::plotty_figure (the kuva input).

Inputs (read-only): SLITMAP ra/dec and per-fibre nanmedian fluxes of the four binned SFrames (finite fibres), with
the given limits, None limits (from the data), vmin == vmax and a single fibre (the colorbar's nonsingular widening), narrow limits (under/over colours),
vmin > vmax (swapped by the colorbar) and marker sizes. Matplotlib comes from a read-only conda environment (MPL_PY,
default lvmdap-2.1.5); capture in plot_capture_plotty.py.
Compared exactly: error text and no save on error, savefig path and kwargs, figure size, axes (with the colorbar),
offsets, face colours (viridis lookup), sizes, norm class and limits, colormap name, colour array, title, labels,
limits (reversed RA), aspect and adjustable, colorbar limits (vmin, vmax).
Usage: check_plotty.py REF BIN_ROOT
"""
import json
import os
import shutil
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
fn fv(s: &str) -> Vec<f64> { s.split(',').map(f1).collect() }
fn hx(s: &str) -> String { format!("x{}", s.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }
fn st(s: &str) -> String { String::from_utf8((1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn bits(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    for l in inp.lines() {
        let p: Vec<&str> = l.split(' ').collect();
        let o = |s: &str| if s == "N" { None } else { Some(f1(s)) };
        match plotty_figure(&fv(p[0]), &fv(p[1]), &fv(p[2]), o(p[3]), o(p[4]), &st(p[5]), &st(p[6]), f1(p[7])) {
            Err(e) => println!("ERR {}", hx(&e)),
            Ok(f) => {
                let svg = render_plotty(&f); assert!(svg.starts_with("<svg"));
                let fc: Vec<f64> = f.rgba.iter().flatten().copied().collect();
                let off: Vec<f64> = f.x.iter().zip(&f.y).flat_map(|(a, b)| [*a, *b]).collect();
                println!("FIG {} {} {} {} {} {} {} {} {} {} {} {} {}", hx(&f.path), bits(&[f.figsize.0, f.figsize.1]), bits(&off), bits(&fc),
                         bits(&[f.size]), bits(&[f.vmin, f.vmax]), bits(&f.c), hx(&f.title), hx(&f.xlabel), hx(&f.ylabel),
                         bits(&[f.xlim.0, f.xlim.1]), bits(&[f.ylim.0, f.ylim.1]), bits(&[f.cbar_ylim.0, f.cbar_ylim.1]));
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
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    specs = []
    for k, p in enumerate(sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            sm = h["SLITMAP"].data; F = np.asarray(h["FLUX"].data, float)
            ra, dec = np.asarray(sm["ra"], float), np.asarray(sm["dec"], float)
        with np.errstate(all="ignore"):
            med = np.nanmedian(F, axis=1)
        ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(med)
        ld = {"ra_fib": ra[ok].tolist(), "dec_fib": dec[ok].tolist(), "line": med[ok].tolist()}
        q = np.percentile(med[ok], [10, 50, 90])
        name = p.name.replace(".fits", "")
        specs += [dict(line_dict=ld, vmin=float(q[0]), vmax=float(q[2]), title=f"median flux {name}", filename=name),
                  dict(line_dict=ld, vmin=None, vmax=None, title="auto", filename=f"a{k}", size=10)]
        if k == 0:
            specs += [dict(line_dict=ld, vmin=float(q[1]), vmax=float(q[1]), title="equal", filename="e"),
                      dict(line_dict=ld, vmin=float(q[1]), vmax=None, title="half", filename="h", size=80.5),
                      dict(line_dict={kk: v[:1] for kk, v in ld.items()}, vmin=None, vmax=None, title="one", filename="one"),
                      dict(line_dict=ld, vmin=float(q[2]), vmax=float(q[0]), title="bad", filename="bad"),
                      dict(line_dict={"ra_fib": ld["ra_fib"], "dec_fib": ld["dec_fib"], "line": (np.array(ld["line"]) * -1e-3).tolist()},
                           vmin=-0.5, vmax=0.5, title="neg", filename="neg"),
                      dict(line_dict=ld, vmin=float(q[2]), vmax=float(q[2]) / 7, title="swap+", filename="sp"),
                      dict(line_dict=ld, vmin=0.0, vmax=0.0, title="zero", filename="z")]
    lines = []
    for s in specs:
        ld = s["line_dict"]
        lines.append(" ".join([",".join(hb(v) for v in ld["ra_fib"]), ",".join(hb(v) for v in ld["dec_fib"]), ",".join(hb(v) for v in ld["line"]),
                               "N" if s["vmin"] is None else hb(s["vmin"]), "N" if s["vmax"] is None else hb(s["vmax"]),
                               "x" + s["title"].encode().hex(), "x" + s["filename"].encode().hex(), hb(s.get("size", 30))]))
    cj = tmp / "cases.json"; cj.write_text(json.dumps(specs))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["MPLBACKEND"] = "Agg"; env["MPLCONFIGDIR"] = str(tmp)
    py = json.loads(subprocess.check_output([MPL_PY, "-I", str(HERE / "plot_capture_plotty.py"), ref, str(cj)], env=env))
    with native_driver(None, RUST, features="openblas64 plots") as run:
        out = run(("\n".join(lines) + "\n").encode()).decode().splitlines()
    bad = nfig = nvals = 0
    for i, (p, o) in enumerate(zip(py, out)):
        t = o.split(" "); d = []
        if t[0] == "ERR" or "err" in p:
            if t[0] != "ERR" or p.get("err") != unhex(t[1]) or p.get("nsaved"): d.append(f"py {p.get('err')} rs {unhex(t[1]) if t[0] == 'ERR' else 'figure'}")
        else:
            nfig += 1; a = p["fig"]
            exp = {"path": unhex(t[1]), "skw": {}, "nsaved": 1, "size": t[2].split(","), "naxes": 2, "ncoll": 1, "offsets": t[3].split(","),
                   "fc": t[4].split(","), "sizes": t[5].split(","), "norm": ["Normalize"] + t[6].split(","), "cmap": "viridis",
                   "array": t[7].split(","), "title": unhex(t[8]), "xlabel": unhex(t[9]), "ylabel": unhex(t[10]), "xlim": t[11].split(","),
                   "ylim": t[12].split(","), "aspect": ["1.0", "box"], "cbar": t[13].split(",")}
            for k, v in exp.items():
                if a[k] != v: d.append(f"{k} {str(a[k])[:120]} {str(v)[:120]}")
            nvals += len(a["offsets"]) + len(a["fc"])
        if d:
            bad += 1; print(f"case {i}: MISMATCH {d[:6]}")
        else:
            print(f"case {i}: identical ({p.get('err') or 'figure'})")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"plotty (matplotlib vs kuva input): {len(specs)} cases, {nfig} figures, {nvals} values; {len(specs) - bad} identical, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
