"""median_fit_spectrum (spline) with repeated wavelengths (formerly refused under D7; np.argsort tie order now
replicated, D8). Real SFrame fibres; the wavelength vector is the native grid plus duplicated subsets (overlapping
arm-like repeats) in shuffled order, with NaN fluxes from the frames. Trends must be identical bit for bit."""
import sys, warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.interpolate import UnivariateSpline
from numpy.polynomial import Legendre
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    g = {"np": np, "warnings": warnings, "UnivariateSpline": UnivariateSpline, "Legendre": Legendre}
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum"}, g)
    rng = np.random.default_rng(2312)
    stream, want, n, nties = [], [], 0, 0
    for path in frames(root):
        with fits.open(path) as h:
            wave = np.asarray(h["WAVE"].data, float); flux = np.asarray(h["FLUX"].data, float)
        for fib in rng.integers(0, flux.shape[0], 5):
            for dup_frac, dw, k, mp in ((0.3, 50.0, 3, 1), (1.0, 120.0, 3, 3), (0.05, 30.0, 1, 1), (0.6, 400.0, 2, 5)):
                d = rng.choice(wave.size, int(dup_frac * wave.size), replace=True)
                w = np.r_[wave, wave[d]]; s = np.r_[flux[fib], flux[fib][d] * (1 + 0.01 * rng.standard_normal(d.size))]
                p = rng.permutation(w.size); w, s = w[p], s[p]
                nties += 1
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        out = g["median_fit_spectrum"](w, s, dw, method="spline", spline_k=k, min_points_bin=mp)
                    want += [1, out.size] + list(out)
                except ValueError as e:
                    want += [2] + text(f"ValueError: {e}")
                stream += [w.size, *w, *s, dw, k, mp]
                n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    m = min(got.size, want.size)
    bad = np.flatnonzero(~((got[:m].view(np.uint64) == want[:m].view(np.uint64)) | (np.isnan(got[:m]) & np.isnan(want[:m]))))
    if got.size != want.size or bad.size:
        print("mismatch", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"median_fit_spectrum (spline): {n} calls with repeated wavelengths on 4 real SFrame frames identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let n = v[i] as usize; i += 1; let w = v[i..i + n].to_vec(); i += n; let s = v[i..i + n].to_vec(); i += n;
        let (dw, k, mp) = (v[i], v[i + 1] as usize, v[i + 2] as usize); i += 3;
        match lvmdap_rs::decompose::median_fit_spectrum_spline(&w, &s, dw, k, mp) {
            Ok(t) => { o.push(1.0); o.push(t.len() as f64); o.extend(t); }
            Err(e) => { o.push(2.0); o.push(e.len() as f64); o.extend(e.bytes().map(|x| x as f64)); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
