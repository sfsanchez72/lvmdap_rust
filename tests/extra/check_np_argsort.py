"""Replay of Claude's np_argsort: NumPy 2.3.5 default-kind np.argsort for float64 on this AVX2 host
(x86-simd-sort avx2_argsort, libstdc++ std::sort for NaN arrays).

Cases:
- random tie-heavy arrays of sizes 2..6000, including the 256/257 network boundary and the 128/129 unroll
  boundary;
- NaN-containing arrays, already sorted inputs, ±0 and ±inf;
- all-equal, descending and ~90%-minimum arrays (depth-limit std::sort fallback);
- real data: pixel distances from get_image_distance-like grids, the real LVM FLUX rows (with NaNs) and
  rounded real fluxes (massive ties).
Every permutation must equal np.argsort exactly."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    root = sys.argv[2]
    from check_wls import native_driver
    from check_batch8_audit import frames
    g = np.random.default_rng(20261223)
    arrays = []
    for n in list(range(2, 40)) + [127, 128, 129, 130, 255, 256, 257, 258, 300, 511, 512, 513, 1000, 1023, 1024, 1025, 2047, 4096, 6000]:
        for k in (2, 5, 50, 10 ** 9):
            arrays.append((g.integers(0, k, n) * 0.25).astype(float))
    for t in range(150):
        n = int(g.integers(2, 4000)); a = (g.integers(0, int(g.integers(1, 60)), n) * 1.5).astype(float)
        if t % 3 == 0: a[g.random(n) < 0.03] = np.nan
        if t % 5 == 0: a[g.random(n) < 0.05] = np.inf
        if t % 7 == 0: a[g.random(n) < 0.05] = -np.inf
        if t % 11 == 0: a[a == 0] = -0.0
        arrays.append(a)
    for n in (300, 2000, 5000):  # ~90% equal minimum: the pivot repeatedly equals the minimum -> depth fallback (std::sort)
        for frac in (0.9, 0.97):
            a = np.where(g.random(n) < frac, 0.0, g.integers(1, 9, n) * 1.0); arrays.append(a)
    arrays += [np.zeros(300), np.arange(500.0), np.arange(500.0)[::-1].copy(), np.r_[np.zeros(200), -0.0 * np.ones(200)], np.r_[np.arange(300.0), 5.0]]
    for ny, nx, x0, y0, pa, ba in ((50, 40, 20, 25, 0.3, 0.7), (78, 74, 37, 38, 0.0, 1.0), (31, 33, 15, 16, -1.1, 0.45), (12, 12, 6, 6, 0.5, 0.9)):
        y, x = np.indices((ny, nx)); dx = x - x0; dy = y - y0
        c, s = np.cos(pa), np.sin(pa); ab = 1 / ba
        arrays.append(np.sqrt((c * c + ab * ab * s * s) * dx ** 2 - 2 * c * s * (ab * ab - 1) * dx * dy + (s * s + ab * ab * c * c) * dy ** 2).ravel())
    for f in list(map(str, frames(root)))[:2]:
        with fits.open(f) as hd: fl = np.asarray(hd["FLUX"].data, float)
        arrays += [fl[100, :3000].copy(), fl[80, 1000:1300].copy(), np.round(np.nan_to_num(fl[50, :5000]), 0), np.round(np.nan_to_num(fl[:, 4000]), 1)]
    want = [np.argsort(a) for a in arrays]
    payload = []
    for a in arrays: payload += [a.size] + list(a)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(payload, float).tobytes()), float)
    fallbacks = int(got[-1]); got = got[:-1]
    k = 0; bad = []
    for i, w in enumerate(want):
        gi = got[k:k + w.size].astype(np.int64); k += w.size
        if not np.array_equal(gi, w): bad.append((i, arrays[i].size))
    ties = sum(np.unique(a[~np.isnan(a)]).size < a.size for a in arrays)
    if bad or k != got.size:
        print("mismatch", len(bad), "of", len(arrays), bad[:12]); sys.exit(1)
    if fallbacks == 0: print("depth fallback never exercised"); sys.exit(1)
    print(f"np_argsort: {len(arrays)} float64 arrays ({fallbacks} depth-limit std::sort fallbacks, {ties} with ties, {sum(np.isnan(a).any() for a in arrays)} with NaN, real distances and LVM fluxes) "
          f"give permutations identical to NumPy {np.__version__} np.argsort on this host")


DRIVER = r"""
use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let n = v[i] as usize; i += 1;
        o.extend(lvmdap_rs::np_argsort::np_argsort_f64(&v[i..i + n]).iter().map(|&x| x as f64));
        i += n;
    }
    o.push(lvmdap_rs::np_argsort::DEPTH_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed) as f64);
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
