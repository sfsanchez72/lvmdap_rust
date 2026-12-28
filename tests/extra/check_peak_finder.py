"""Replay pyFIT3D stats.median_filter, stats.hyperbolic_fit_par and tools.peak_finder.

Real LVM spectra (both fibers of the example frame, 20 chunks of several sizes, plus NaN/short
inputs) are filtered and searched for peaks with several nsearch/threshold/dmin settings; filtered
arrays, peak indices/wavelengths/hyperbolic peaks/fluxes and the verbose prints must be identical.
"""
import contextlib
import io
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    g = {"np": np, "copy": deepcopy, "sys": sys, "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"round_up_to_odd", "median_filter", "hyperbolic_fit_par"}, g)
    g["st_median_filter"] = g["median_filter"]
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"peak_finder"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    f = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(f.shape[1])
    gen = np.random.default_rng(4)
    code = ["#[allow(non_upper_case_globals)] const NaN: f64 = f64::NAN;",
            "use lvmdap_rs::redshift::*; use lvmdap_rs::spectra::hyperbolic_fit_par; use std::io::Write;",
            "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let mut out=std::io::stdout().lock(); let mut bin:Vec<u8>=Vec::new();",
            "let put=|b:&mut Vec<u8>,v:&[f64]|{for x in v {b.extend_from_slice(&x.to_ne_bytes());}};"]
    want, logs = [], io.StringIO()
    n = 0
    for k in range(20):
        size = int(gen.choice([30, 80, 150, 400, 1200]))
        fib = k % 2
        s0 = int(gen.integers(0, f.shape[1] - size))
        w, fl = wl[s0:s0 + size], f[fib, s0:s0 + size].copy()
        if k % 7 == 3:
            fl[gen.integers(0, size, 3)] = np.nan
        box = int(gen.choice([1, 3, 10, 27]))
        mf = g["median_filter"](box, fl.copy())
        want += list(np.asarray(mf, float))
        lit = lambda a: json.dumps([float(x) for x in a])
        code += [f"let w:Vec<f64>={lit(w)}.to_vec(); let fl:Vec<f64>={lit(fl)}.to_vec();",
                 f"put(&mut bin,&st_median_filter({box},&fl));"]
        for ns, thr, dmin in ((1, 2, 1), (2, 1.5, 3), (3, 3, 0)):
            verbose = int(k % 3 == 0)
            with contextlib.redirect_stdout(logs):
                ip, wp, wh, fp = g["peak_finder"](w, fl, ns, peak_threshold=thr, dmin=dmin, verbose=verbose)
            want += [len(ip)] + [float(x) for x in ip] + list(wp) + list(wh) + list(fp)
            code += ["let mut log=Vec::new();",
                     f"let p=peak_finder(&w,&fl,{ns},{float(thr)!r},{dmin},{str(bool(verbose)).lower()},&mut log);",
                     "put(&mut bin,&[p.i_peaks.len() as f64]); put(&mut bin,&p.i_peaks.iter().map(|&i| i as f64).collect::<Vec<_>>());",
                     "put(&mut bin,&p.wave_peaks); put(&mut bin,&p.wave_hyperb); put(&mut bin,&p.flux);",
                     "for l in &log {writeln!(out,\"{l}\").unwrap();}"]
            n += 1
    # hyperbolic_fit_par on numpy triples (incl. den == 0 and equal x)
    for t in range(60):
        x = list(np.sort(gen.normal(size=3)) + 5000)
        y = list(gen.normal(size=3))
        if t % 10 == 0: y = [1.0, 2.0, 3.0]
        x, y = [np.float64(v) for v in x], [np.float64(v) for v in y]
        par, epar = g["hyperbolic_fit_par"](x, y)
        want += [float(par), np.nan if epar is None else float(epar)]
        code.append(f"let (p,e)=hyperbolic_fit_par(&{lit(x)},&{lit(y)}).unwrap(); put(&mut bin,&[p,e.unwrap_or(f64::NAN)]);")
    code.append("std::fs::write(d.trim(),bin).unwrap();}")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp, native_driver(None, "\n".join(code)) as run:
        sout = run((tmp + "/bin\n").encode()).decode()
        got = np.frombuffer(Path(tmp, "bin").read_bytes(), dtype=float)
    want = np.array(want, float)
    assert got.size == want.size, (got.size, want.size)
    bad = np.flatnonzero((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)))
    assert bad.size == 0, (bad[:5], got[bad[:5]], want[bad[:5]])
    if sout != logs.getvalue():
        import difflib
        print("".join(list(difflib.unified_diff(logs.getvalue().splitlines(True), sout.splitlines(True)))[:30])); sys.exit(1)
    print(f"median_filter/peak_finder/hyperbolic_fit_par: 20 real-spectrum chunks, {n} peak searches, 60 triples "
          f"({want.size} values) and verbose output ({len(sout)} chars) identical")


if __name__ == "__main__":
    main()
