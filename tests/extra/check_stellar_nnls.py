"""Replay of Claude's port of scipy.optimize.nnls (SciPy 1.17 __nnls.c) and lvmdap.stellar_nnls on real data.

nnls: design matrices from real DESI RSP templates (desi-d48ts-obs-cl-4/-36) interpolated onto LVM wavelengths and
weighted by real IVAR errors, with real fibre spectra as targets; plus duplicated columns (rank deficiency),
negated targets (x = 0) and tall/wide shapes. fit_stellar_kinematics_nnls: real LVM fibres (FLUX/IVAR/MASK/LSF)
with the DESI file as rsp_file, one pass and the line_rest two-pass with detect_lines, ratio_dw None and 5. All
outputs bit for bit, including coefficients and models."""
import os
import sys
import types
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.optimize import nnls
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
import check_batch8_audit as B

LIBS = ["/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits", "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"]
LINES = [4861.36, 4958.91, 5006.84, 5875.62, 6548.05, 6562.85, 6583.45, 6716.44, 6730.82]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from numpy.polynomial import Legendre
    from scipy.interpolate import UnivariateSpline
    import lvmdap
    g = {"np": np, "UnivariateSpline": UnivariateSpline, "Legendre": Legendre}
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum"}, g)
    stub = types.ModuleType("lvmdap.dap_tools"); stub.median_fit_spectrum = g["median_fit_spectrum"]
    sys.modules["lvmdap.dap_tools"] = stub; lvmdap.dap_tools = stub
    import lvmdap.stellar_nnls as N
    inp, want, nn, nf = [], [], 0, 0
    with fits.open(LIBS[0]) as h:
        hd = h[0].header; tw = hd["CRVAL1"] + hd["CDELT1"] * (np.arange(hd["NAXIS1"]) + 1 - hd["CRPIX1"]); tf = np.asarray(h[0].data, float)
    for fr in B.frames(root):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); flux = h["FLUX"].data.astype(float); ivar = h["IVAR"].data.astype(float)
            mask = h["MASK"].data > 0; lsf = h["LSF"].data.astype(float)
        with np.errstate(divide="ignore"):
            ef = np.where(ivar > 0, 1 / np.sqrt(ivar), np.nan)
        med = np.nanmedian(np.where(mask, np.nan, flux), axis=1)
        fibs = [int(k) for k in np.argsort(-np.nan_to_num(med, nan=-np.inf))[:3]]
        for fib in fibs:
            ok = (wl > 4800) & (wl < 5400) & ~mask[fib] & np.isfinite(flux[fib]) & np.isfinite(ef[fib]) & (ef[fib] > 0)
            models = np.array([np.interp(wl[ok], tw, t) for t in tf[::(1 + fib % 3)]])
            A = (models / ef[fib][ok]).T
            b = flux[fib][ok] / ef[fib][ok]
            for variant in range(4):
                AA, bb = A, b
                if variant == 1:
                    AA = np.c_[A, A[:, :3]]  # duplicated columns
                if variant == 2:
                    bb = -b
                if variant == 3:
                    AA, bb = A[:5], b[:5]  # wide
                x, rn = nnls(AA, bb, maxiter=2000)
                inp += [0.0, float(AA.shape[0]), float(AA.shape[1])] + list(AA.ravel()) + list(bb)
                want += list(x) + [rn]; nn += 1
            for k, (wr, line_rest, rdw, sr) in enumerate([((4800.0, 5400.0), None, None, (0.0, 300.0)), ((4800.0, 5400.0), LINES, None, (20.0, 250.0)),
                                                         ((6200.0, 6900.0), LINES, 5.0, (0.0, 200.0)), ((4200.0, 4700.0), None, 5.0, (50.0, 50.0))]):
                z0 = 1e-4 * (fib % 3)
                zr = (z0 - 0.0005, z0 + 0.0005) if k != 3 else (z0, z0)
                li = (fib + k) % 2
                r = N.fit_stellar_kinematics_nnls(wl, flux[fib], ef[fib], lsf[fib], mask[fib], rsp_file=LIBS[li], w_range_nl=wr, z0=z0,
                                                  z_range=zr, sigma_range=sr, av=0.2 * k, line_rest=line_rest, tol_kms=150.0, ratio_dw=rdw)
                inp += [1.0, float(li), wr[0], wr[1], z0, zr[0], zr[1], sr[0], sr[1], 0.2 * k, 150.0, -1.0 if rdw is None else rdw,
                        0.0 if line_rest is None else float(len(line_rest))] + ([] if line_rest is None else LINES)
                inp += [float(fr == B.frames(root)[0]) * 0 + B.frames(root).index(fr), float(fib)]
                want += [r["z"], r["e_z"], float(r["z_at_edge"]), r["sigma"], r["e_sigma"], float(r["sigma_at_edge"]), r["chi2"],
                         float(r["n_pixels"]), r["av"], float(len(r["lines_masked"]))] + list(map(float, r["lines_masked"])) + list(r["coeffs"]) + list(r["model"])
                nf += 1
    os.environ["LIBS"] = "|".join(LIBS); os.environ["FRAMES"] = "|".join(map(str, B.frames(root)))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:6]]}"); sys.exit(1)
    print(f"stellar_nnls: scipy nnls {nn} systems (real template designs, rank-deficient, x=0, wide) and "
          f"fit_stellar_kinematics_nnls {nf} fits (one/two-pass, ratio_dw None/5, fixed z): {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::stellar_nnls::*; use lvmdap_rs::pyfits::*; use std::io::{Read, Write}; use std::path::Path;
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let libs: Vec<String> = std::env::var("LIBS").unwrap().split('|').map(String::from).collect();
    let frames: Vec<String> = std::env::var("FRAMES").unwrap().split('|').map(String::from).collect();
    let load = |p: &str| -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<bool>>, Vec<Vec<f64>>) {
        let h = read_hdus(Path::new(p)).unwrap();
        let get = |name: &str| -> Vec<f64> { let x = h.iter().find(|x| matches!(x.header.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end() == name)).unwrap();
            match &x.data.as_ref().unwrap().pixels { Pixels::F32(v) => v.iter().map(|&a| a as f64).collect(), Pixels::F64(v) => v.clone(),
                Pixels::U8(v) => v.iter().map(|&a| a as f64).collect(), Pixels::I16(v) => v.iter().map(|&a| a as f64).collect(),
                Pixels::I32(v) => v.iter().map(|&a| a as f64).collect(), Pixels::I64(v) => v.iter().map(|&a| a as f64).collect() } };
        let wave = get("WAVE"); let n = wave.len();
        let rows = |a: Vec<f64>| a.chunks(n).map(|c| c.to_vec()).collect::<Vec<_>>();
        let flux = rows(get("FLUX")); let ivar = rows(get("IVAR"));
        let ef = ivar.iter().map(|r| r.iter().map(|&i| if i > 0.0 { 1.0 / i.sqrt() } else { f64::NAN }).collect()).collect();
        let mask = rows(get("MASK")).iter().map(|r| r.iter().map(|&m| m > 0.0).collect()).collect();
        (wave, flux, ef, mask, rows(get("LSF")))
    };
    let data: Vec<_> = frames.iter().map(|f| load(f)).collect();
    let mut p = 0usize; let mut o: Vec<f64> = Vec::new();
    while p < v.len() {
        let kind = v[p]; p += 1;
        if kind == 0.0 {
            let (m, n) = (v[p] as usize, v[p + 1] as usize); p += 2;
            let a = v[p..p + m * n].to_vec(); p += m * n; let bb = v[p..p + m].to_vec(); p += m;
            let (x, rn) = nnls(&a, m, n, &bb, 2000).unwrap(); o.extend(x); o.push(rn);
        } else {
            let h = v[p..p + 12].to_vec(); p += 12;
            let nl = h[11] as usize; let lines = v[p..p + nl].to_vec(); p += nl;
            let (fi, fib) = (v[p] as usize, v[p + 1] as usize); p += 2;
            let (wl, flux, ef, mask, lsf) = &data[fi];
            let r = fit_stellar_kinematics_nnls(wl, &flux[fib], &ef[fib], &lsf[fib], &mask[fib], Path::new(&libs[h[0] as usize]), (h[1], h[2]), h[3],
                (h[4], h[5]), (h[6], h[7]), h[8], if nl > 0 { Some(&lines[..]) } else { None }, h[9], 10.0, 10.0, if h[10] < 0.0 { None } else { Some(h[10]) }).unwrap();
            o.extend([r.z, r.e_z, r.z_at_edge as i64 as f64, r.sigma, r.e_sigma, r.sigma_at_edge as i64 as f64, r.chi2, r.n_pixels as f64, r.av, r.lines_masked.len() as f64]);
            o.extend(r.lines_masked.iter()); o.extend(r.coeffs.iter()); o.extend(r.model.iter());
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
