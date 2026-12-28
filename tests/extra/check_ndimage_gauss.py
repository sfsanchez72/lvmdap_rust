"""Replay of Claude's port of scipy.ndimage.gaussian_filter1d / correlate1d (SciPy 1.17) on real LVM spectra.

Inputs: real SFrame flux rows (1.4.0-alpha-bin), finite segments and segments with injected NaN/-inf; sigma from 0.05 to 13.2 px
(radius 0 included); all five modes; correlate1d with symmetric, antisymmetric, generic odd and even weights.
Bit for bit."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d, correlate1d
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver
import check_batch8_audit as B

MODES = ["nearest", "reflect", "mirror", "wrap", "constant"]


def main():
    root = sys.argv[2]
    rng = np.random.default_rng(16)
    inp, want, n = [], [], 0
    for fr in B.frames(root):
        flux = np.asarray(fits.getdata(fr, "FLUX"), dtype=float)
        for r in range(0, flux.shape[0], 23):
            row = flux[r]
            a = int(rng.integers(0, row.size - 400))
            segn = row[a + 50:a + 350].copy(); segn[::37] = np.nan; segn[5] = -np.inf
            for seg in (row[a:a + 300], row[a:a + 7], row[a:a + 1], segn):
                for sg in (0.05, 0.3, 0.7, 1.0, 2.37, 5.5, 13.2):
                    for mi, m in enumerate(MODES):
                        inp += [0.0, float(seg.size), sg, float(mi), 1.5] + list(seg)
                        want += list(gaussian_filter1d(seg, sg, mode=m, cval=1.5))
                        n += 1
                for wts in (np.array([0.2, 0.5, 0.2]), np.array([-1.0, 0.0, 1.0]), rng.random(5), rng.random(4), np.array([0.7])):
                    for mi, m in enumerate(MODES):
                        inp += [1.0, float(seg.size), float(wts.size), float(mi), -2.0] + list(seg) + list(wts)
                        want += list(correlate1d(seg, wts, mode=m, cval=-2.0))
                        n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:4]]}"); sys.exit(1)
    print(f"ndimage gaussian_filter1d/correlate1d: {n} calls on real LVM spectra (5 modes, radius 0-53, NaN/-inf injected segments), {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::ndimage_gauss::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let modes = [Mode::Nearest, Mode::Reflect, Mode::Mirror, Mode::Wrap, Mode::Constant];
    let mut p = 0usize; let mut o: Vec<f64> = Vec::new();
    while p < v.len() {
        let kind = v[p]; let n = v[p + 1] as usize; let a = v[p + 2]; let m = modes[v[p + 3] as usize]; let cval = v[p + 4]; p += 5;
        let x = v[p..p + n].to_vec(); p += n;
        if kind == 0.0 { o.extend(gaussian_filter1d(&x, a, m, cval, 4.0).unwrap()); }
        else { let k = a as usize; let w = v[p..p + k].to_vec(); p += k; o.extend(correlate1d(&x, &w, m, cval)); }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
