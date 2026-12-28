"""Bitwise replay of `scipy.special.chndtr` (Boost.Math non-central chi-squared cdf under scipy 1.17's SpecialPolicy;
src/boost_gamma.rs) on the complete argument grid of `gaia_stars.aperture_lookup` (x = radius**2, df = 2,
nc = max(relative_offset + radius, 0)**2 for the 2001 x 2001 grid, nc != 0 as routed by `ncx2._cdf`), plus random
arguments over every branch (Ding series, the q series with Temme / continued fraction / finite sums / large-x
asymptotics, the l >= 200 p series, gamma_p_derivative underflow through lgamma) for df = 2, 4, 6, 10, 40, and the
wrapper edge cases (nan, negative, inf, df = 0)."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import chndtr
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    from check_wls import native_driver
    rel = np.linspace(-10., 10., 2001); rad = np.linspace(0., 100., 2001)
    off = np.maximum(rel[:, None] + rad[None, :], 0.)
    X = np.broadcast_to(rad[None, :] ** 2, off.shape).ravel(); NC = (off ** 2).ravel()
    keep = NC != 0
    X, NC = X[keep], NC[keep]; DF = np.full(X.size, 2.0)
    rng = np.random.default_rng(20261223)
    n = 200000
    xs = 10 ** rng.uniform(-6, 4.3, n); ncs = 10 ** rng.uniform(-6, 4.3, n)
    dfs = rng.choice([2.0, 4.0, 6.0, 10.0, 40.0], n)
    near = rng.uniform(0.5, 1.5, n) * (ncs + dfs)
    X = np.concatenate([X, xs, near, [np.nan, 1.0, -1.0, 1.0, np.inf, 1.0, 0.0, 5.0]])
    NC = np.concatenate([NC, ncs, ncs, [1.0, np.nan, 1.0, -1.0, 2.0, np.inf, 3.0, 1e-300]])
    DF = np.concatenate([DF, dfs, dfs, [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]])
    with np.errstate(all="ignore"):
        want = chndtr(X, DF, NC)
    payload = np.stack([X, DF, NC], axis=1).astype("<f8").tobytes()
    code = """use std::io::{Read, Write};
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
  let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
  let mut out = Vec::with_capacity(v.len() / 3 * 8);
  for t in v.chunks_exact(3) { let r = lvmdap_rs::boost_gamma::chndtr(t[0], t[1], t[2]).unwrap(); out.extend_from_slice(&r.to_le_bytes()); }
  std::io::stdout().write_all(&out).unwrap(); }"""
    with native_driver(None, code) as run:
        got = np.frombuffer(run(payload), dtype="<f8")
    same = (want.view(np.uint64) == got.view(np.uint64)) | (np.isnan(want) & np.isnan(got))
    if not same.all():
        bad = np.flatnonzero(~same)
        for i in bad[:10]:
            print("MISMATCH x=%r df=%r nc=%r want=%r got=%r" % (X[i], DF[i], NC[i], want[i], got[i]))
        print(f"{bad.size} of {X.size} differ"); sys.exit(1)
    print(f"scipy.special.chndtr: {keep.sum()} aperture_lookup grid arguments + {2 * n} random + 8 edge cases, bitwise identical")


if __name__ == "__main__":
    main()
