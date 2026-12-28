"""Bitwise replay of `scipy.special.chdtr` (xsf cephes igam / igamc; src/cephes_igam.rs): the nc == 0 cells of the
`gaia_stars.aperture_lookup` grid (df = 2, x = radius**2), a dense x sweep for df = 2 across every igam / igamc branch
(series, continued fraction, igamc_series near 1, igam_fac's lanczos and log forms), other degrees of freedom outside
the asymptotic region (df = 1, 3, 4, 7, 10, 30, 41) and edge cases."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import chdtr
sys.path.insert(0, str(Path(__file__).resolve().parent))


def asym(a, x):
    r = np.abs(x - a) / a
    return ((a > 20) & (a < 200) & (r < 0.3)) | ((a > 200) & (r < 4.5 / np.sqrt(a)))


def main():
    from check_wls import native_driver
    rel = np.linspace(-10., 10., 2001); rad = np.linspace(0., 100., 2001)
    off = np.maximum(rel[:, None] + rad[None, :], 0.)
    X = np.broadcast_to(rad[None, :] ** 2, off.shape)[off == 0]
    DF = np.full(X.size, 2.0)
    rng = np.random.default_rng(7)
    xs = np.concatenate([np.linspace(0, 4, 40001), 10 ** rng.uniform(-8, 4, 100000)])
    X = np.concatenate([X, xs]); DF = np.concatenate([DF, np.full(xs.size, 2.0)])
    for df in (1.0, 3.0, 4.0, 7.0, 10.0, 30.0, 41.0):
        x = 10 ** rng.uniform(-6, 3.5, 30000)
        x = x[~asym(df / 2, x / 2)]
        X = np.concatenate([X, x]); DF = np.concatenate([DF, np.full(x.size, df)])
    X = np.concatenate([X, [np.nan, -1.0, np.inf, 0.0, 1.0]]); DF = np.concatenate([DF, [2.0, 2.0, 2.0, 2.0, np.nan]])
    want = chdtr(DF, X)
    code = """use std::io::{Read, Write};
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
  let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(); let mut o = Vec::new();
  for t in v.chunks_exact(2) { let (r, u) = match lvmdap_rs::cephes_igam::chdtr(t[0], t[1]) { Ok(r) => (r, 0.0), Err(_) => (0.0, 1.0) }; o.extend_from_slice(&r.to_le_bytes()); o.extend_from_slice(&f64::to_le_bytes(u)); }
  std::io::stdout().write_all(&o).unwrap(); }"""
    with native_driver(None, code) as run:
        res = np.frombuffer(run(np.stack([DF, X], 1).astype("<f8").tobytes()), "<f8").reshape(-1, 2)
    got, unp = res[:, 0], res[:, 1] == 1
    if np.any(unp & (DF == 2.0)):
        print("unported path for df = 2"); sys.exit(1)
    want, got, X, DF = want[~unp], got[~unp], X[~unp], DF[~unp]
    same = (want.view(np.uint64) == got.view(np.uint64)) | (np.isnan(want) & np.isnan(got))
    if not same.all():
        bad = np.flatnonzero(~same)
        for i in bad[:8]: print("MISMATCH df=%r x=%r want=%r got=%r" % (DF[i], X[i], want[i], got[i]))
        print(f"{bad.size} of {X.size} differ"); sys.exit(1)
    print(f"scipy.special.chdtr: {X.size} arguments ({unp.sum()} out-of-scope odd-df calls excluded) ; aperture_lookup nc == 0 cells, df = 2 sweep, df 1-41; bitwise identical")


if __name__ == "__main__":
    main()
