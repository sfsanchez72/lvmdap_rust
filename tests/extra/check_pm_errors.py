"""Replay dap_core.pm_cluster_weighted_errors (NumPy SVD covariance) on the real m_lvmSCFrame-00006109 error
spectra: line clusters, background on/off, bad pixels, paddings, fallbacks and shape errors, bit for bit."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit


def main():
    ref = sys.argv[1]
    g = {"np": np}
    reference(ref, "lvmdap/dap_core.py", {"pm_cluster_weighted_errors"}, g)
    f = g["pm_cluster_weighted_errors"]
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    rng = np.random.default_rng(5)
    bad = (~np.isfinite(F[0])) | (rng.random(wl.size) < 0.05)
    clusters = [([6548.05, 6562.85, 6583.45], [30.1, 250.7, 81.2]), ([6716.44, 6730.82], [40.0, 29.5]),
                ([4861.36], [90.3]), ([5006.84, 4958.91], [120.0, 40.0]), ([9800.5], [10.0]), ([3601.0], [5.0])]
    cases = []
    for fib in (0, 1):
        for (rw, fl) in clusters:
            for vel, sig in ((-22.0, 1.4), (31.0, 2.7), (0.0, 0.0), (np.nan, 1.0)):
                for bg in (True, False):
                    for pad, use_bad in ((30.0, False), (12.5, True)):
                        cases.append((fib, rw, fl, vel, sig, bg, pad, use_bad))
    cases.append((0, [6562.85], [np.nan], -22.0, 1.4, True, 30.0, False))
    cases.append((0, [6562.85, np.inf], [1.0, 2.0], -22.0, 1.4, True, 30.0, False))
    want = []
    for fib, rw, fl, vel, sig, bg, pad, ub in cases:
        e = E[fib] * (1.0 + 0.0 * fib)
        r = f(wl, e, rw, fl, vel, sig, bad_pixel_mask=bad.astype(np.int8) if ub else None, fit_padding=pad, fit_background=bg)
        want.extend(list(r[0]) + [r[1], r[2]])
    errs = []
    for args in ((wl, E[0][:-1], [6562.85], [1.0]), (wl, E[0], [6562.85, 6583.4], [1.0]), (wl, E[0], [], [])):
        try:
            f(*args, -22.0, 1.4); errs.append("ok")
        except ValueError:
            errs.append("ValueError")
    tmp = Path(tempfile.mkdtemp())
    np.r_[E[0], E[1], bad.astype(float)].tofile(tmp / "in.bin")
    rs = []
    for fib, rw, fl, vel, sig, bg, pad, ub in cases:
        rs.append(f"run(&e[{fib}], &[{','.join(lit(x) for x in rw)}], &[{','.join(lit(x) for x in fl)}], {lit(vel)}, {lit(sig)}, "
                  f"{'Some(&bad[..])' if ub else 'None'}, {lit(pad)}, {'true' if bg else 'false'}, &mut o);")
    code = f"""use lvmdap_rs::dap_pm::*;
fn rd(p:&str)->Vec<f64>{{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}}
fn main(){{ let wl:Vec<f64>=(0..{wl.size}).map(|i| 3600.0+0.5*(i as f64)).collect(); let nw=wl.len();
 let v=rd("{tmp}/in.bin"); let e=[v[..nw].to_vec(), v[nw..2*nw].to_vec()]; let bad:Vec<bool>=v[2*nw..].iter().map(|&x| x!=0.0).collect();
 let mut o:Vec<f64>=Vec::new();
 let run=|e:&[f64],rw:&[f64],fl:&[f64],vel:f64,sig:f64,b:Option<&[bool]>,pad:f64,bg:bool,o:&mut Vec<f64>| {{
   let (a,b2,c)=pm_cluster_weighted_errors(&wl,e,rw,fl,vel,sig,b,pad,bg).unwrap(); o.extend(a); o.push(b2); o.push(c); }};
 {chr(10).join(rs)}
 let k=|r:Result<(Vec<f64>,f64,f64),PmError>| if r.is_err() {{"ValueError"}} else {{"ok"}};
 println!("{{}},{{}},{{}}", k(pm_cluster_weighted_errors(&wl,&e[0][..nw-1],&[6562.85],&[1.0],-22.0,1.4,None,30.0,true)),
   k(pm_cluster_weighted_errors(&wl,&e[0],&[6562.85,6583.4],&[1.0],-22.0,1.4,None,30.0,true)),
   k(pm_cluster_weighted_errors(&wl,&e[0],&[],&[],-22.0,1.4,None,30.0,true)));
 std::fs::write("{tmp}/o.bin", o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); }}
"""
    with native_driver(None, code) as run:
        sout = run(b"").decode().strip()
    got = np.fromfile(tmp / "o.bin")
    w = np.asarray(want, float)
    assert sout == ",".join(errs), (sout, errs)
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k] if k is not None else ''!r} rs {got[k] if k is not None else ''!r}")
    nfin = int(np.isfinite(w).sum())
    print(f"pm_cluster_weighted_errors on the real error spectra: {len(cases)} cases, {w.size} values ({nfin} finite) "
          f"identical; shape errors {errs} identical")


if __name__ == "__main__":
    main()
