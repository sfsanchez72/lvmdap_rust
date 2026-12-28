"""redshift::find_peaks vs scipy.signal.find_peaks(x, height, prominence, distance) (SciPy 1.17.0) with equal peak
heights: _select_by_peak_distance uses np.argsort(priority) (default kind, float64), whose tie order is now replicated
(D8). Real SFrame fibre spectra, quantized (np.round to few digits) so many peaks share a height, distances 1-25."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.signal import find_peaks
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    root = sys.argv[1]
    from check_wls import native_driver
    from check_batch8_audit import frames
    rng = np.random.default_rng(674)
    stream, want, n, ntie = [], [], 0, 0
    for path in frames(root):
        with fits.open(path) as h:
            flux = np.asarray(h["FLUX"].data, float)
        for fib in rng.integers(0, flux.shape[0], 8):
            x0 = np.nan_to_num(flux[fib][2000:5000])
            scale = np.nanmax(np.abs(x0)) or 1.0
            for q in (1, 2, 3):
                x = np.round(x0 / scale * 10 ** q) / 10 ** q
                for d in (1.0, 2.0, 3.0, 7.0, 25.0):
                    hmin, pmin = float(np.median(x)), float(rng.choice([0.0, 0.5, 2.0]) / 10 ** q)
                    p = find_peaks(x, height=hmin, prominence=pmin, distance=d)[0]
                    pk = find_peaks(x, height=hmin, prominence=pmin)[0]
                    ntie += len(np.unique(x[pk])) != len(pk)
                    stream += [x.size, *x, hmin, pmin, d]
                    want += [len(p), *p.astype(float)]
                    n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or np.any(got != want):
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"find_peaks: {n} calls on quantized real fibre spectra ({ntie} with tied peak heights) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let n = v[i] as usize; let x = v[i + 1..i + 1 + n].to_vec(); i += 1 + n;
        let p = lvmdap_rs::redshift::find_peaks(&x, v[i], v[i + 1], v[i + 2]); i += 3;
        o.push(p.len() as f64); o.extend(p.iter().map(|&k| k as f64));
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
