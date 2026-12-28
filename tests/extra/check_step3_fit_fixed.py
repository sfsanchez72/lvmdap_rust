"""Replay of Claude's port of lvmdap.step3_refine._fit_fixed on real LVM fibres.

Residual-like spectra (real FLUX minus a running median), real IVAR errors and MASK, centres at the strong lines
(Hbeta, [OIII], [NII], Halpha, [SII]) shifted by -200..+200 km/s, widths from the real LSF (and 0.5x / 3x), centres
at both ends of the wavelength grid (clipped duplicate pixels) and inside masked/NaN regions. Flux, error and
pixel counts bit for bit, including the QR rank rejection and invalid windows."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
import check_batch8_audit as B

C = 299792.458
LINES = np.array([4861.36, 4958.91, 5006.84, 6548.05, 6562.85, 6583.45, 6716.44, 6730.82])


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np}
    reference(ref, "lvmdap/step3_refine.py", {"_fit_fixed"}, g)
    fit_fixed = g["_fit_fixed"]
    inp, want, stats = [], [], {"valid": 0, "nan": 0}
    for fi, fr in enumerate(B.frames(root)):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); fl = h["FLUX"].data.astype(float); iv = h["IVAR"].data.astype(float)
            mask = h["MASK"].data > 0; lsf = h["LSF"].data.astype(float)
        with np.errstate(divide="ignore"):
            ef = np.where(iv > 0, 1 / np.sqrt(iv), np.nan)
        for fib in range(fi % 4, fl.shape[0], 7):
            res = fl[fib] - median_filter(np.nan_to_num(fl[fib]), 61)
            res[mask[fib] & (np.arange(len(wl)) % 5 == 0)] = np.nan
            for k, (dv, wf) in enumerate([(0.0, 1.0), (-200.0, 0.5), (150.0, 3.0)]):
                centers = np.r_[LINES * (1 + (dv + 7 * fib) / C), wl[0] + 0.3, wl[-1] - 0.2, wl[len(wl) // 2]]
                widths = np.interp(centers, wl, np.nan_to_num(lsf[fib], nan=2.5)) / 2.355 * wf
                f, e, npx = fit_fixed(wl, res, ef[fib], mask[fib], centers, widths)
                inp += [float(fi), float(fib), float(len(centers))] + list(centers) + list(widths)
                inp += list(res)
                want += list(f) + list(e) + list(map(float, npx))
                stats["valid"] += int(np.isfinite(f).sum()); stats["nan"] += int((~np.isfinite(f)).sum())
    import os
    os.environ["FRAMES"] = "|".join(map(str, B.frames(root)))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:6]]}"); sys.exit(1)
    print(f"step3_refine: _fit_fixed centres {stats}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::step3_refine::*; use lvmdap_rs::pyfits::*; use std::io::{Read, Write}; use std::path::Path;
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let frames: Vec<String> = std::env::var("FRAMES").unwrap().split('|').map(String::from).collect();
    let load = |p: &str| {
        let h = read_hdus(Path::new(p)).unwrap();
        let get = |name: &str| -> Vec<f64> { let x = h.iter().find(|x| matches!(x.header.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end() == name)).unwrap();
            match &x.data.as_ref().unwrap().pixels { Pixels::F32(v) => v.iter().map(|&a| a as f64).collect(), Pixels::F64(v) => v.clone(),
                Pixels::U8(v) => v.iter().map(|&a| a as f64).collect(), Pixels::I16(v) => v.iter().map(|&a| a as f64).collect(),
                Pixels::I32(v) => v.iter().map(|&a| a as f64).collect(), Pixels::I64(v) => v.iter().map(|&a| a as f64).collect() } };
        let wave = get("WAVE"); let n = wave.len();
        let rows = |a: Vec<f64>| a.chunks(n).map(|c| c.to_vec()).collect::<Vec<_>>();
        let ef: Vec<Vec<f64>> = rows(get("IVAR")).iter().map(|r| r.iter().map(|&i| if i > 0.0 { 1.0 / i.sqrt() } else { f64::NAN }).collect()).collect();
        let mask: Vec<Vec<bool>> = rows(get("MASK")).iter().map(|r| r.iter().map(|&m| m > 0.0).collect()).collect();
        (wave, ef, mask)
    };
    let data: Vec<_> = frames.iter().map(|f| load(f)).collect();
    let mut p = 0usize; let mut o: Vec<f64> = Vec::new();
    while p < v.len() {
        let (fi, fib, k) = (v[p] as usize, v[p + 1] as usize, v[p + 2] as usize); p += 3;
        let c = v[p..p + k].to_vec(); p += k; let w = v[p..p + k].to_vec(); p += k;
        let (wl, ef, mask) = &data[fi];
        let res = v[p..p + wl.len()].to_vec(); p += wl.len();
        let (f, e, n) = fit_fixed(wl, &res, &ef[fib], &mask[fib], &c, &w).unwrap();
        o.extend(f); o.extend(e); o.extend(n.iter().map(|&x| x as f64));
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
