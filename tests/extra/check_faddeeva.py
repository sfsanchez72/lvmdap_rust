"""Bitwise replay of `scipy.special.wofz` (scipy 1.17.0, xsf Faddeeva::w) against src/faddeeva.rs: every branch
region (real / imaginary axis, continued fraction nu=1/2/general, algorithm 916 small-|x| Taylor and full sums,
large-|x| sums, y > 5, y < -6, negative y reflection, huge |z|, signed zeros, inf and nan) on structured grids and
log-uniform random samples; the real parts and imaginary parts are compared as bit patterns."""
import struct, sys
from pathlib import Path
import numpy as np
from scipy.special import wofz
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    from check_wls import native_driver
    rng = np.random.default_rng(20261223)
    vals = [0.0, -0.0, 1e-300, 1e-12, 1e-10, 3e-10, 1e-5, 4.9e-4, 5e-4, 5.1e-4, 1e-3, 5e-3, 0.05, 0.1, 0.11, 0.5, 1.0,
            2.0, 4.0, 5.0, 5.5, 6.0, 6.1, 6.5, 7.0, 7.5, 8.0, 8.5, 9.99, 10.0, 12.0, 26.7, 28.0, 30.0, 45.0, 45.5, 50.0,
            51.0, 100.0, 3999.0, 4001.0, 1e5, 9.9e6, 1.1e7, 5e7, 6e7, 1e200, np.inf, np.nan]
    grid = sorted(set(vals + [-v for v in vals]), key=lambda v: (np.isnan(v), v))
    z = [complex(a, b) for a in grid for b in grid]
    mag = 10 ** rng.uniform(-8, 4, size=(40000, 2))
    sgn = rng.choice([-1.0, 1.0], size=(40000, 2))
    rnd = mag * sgn
    z += [complex(a, b) for a, b in rnd]
    z += [complex(a, b) for a, b in rng.uniform(-12, 12, size=(40000, 2))]
    z += [complex(a, b) for a, b in zip(rng.uniform(-12, 12, 20000), rng.uniform(0, 1e-2, 20000))]
    zz = np.array(z, dtype=np.complex128)
    want = wofz(zz)
    payload = zz.view(np.float64).tobytes()
    code = """use std::io::{Read, Write};
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
  let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
  let mut out = Vec::with_capacity(b.len());
  for p in v.chunks_exact(2) { let (r, i) = lvmdap_rs::faddeeva::wofz(p[0], p[1]); out.extend_from_slice(&r.to_le_bytes()); out.extend_from_slice(&i.to_le_bytes()); }
  std::io::stdout().write_all(&out).unwrap(); }"""
    with native_driver(None, code) as run:
        got = np.frombuffer(run(payload), dtype=np.complex128)
    wb = want.view(np.uint64).reshape(-1, 2); gb = got.view(np.uint64).reshape(-1, 2)
    nanw = np.isnan(want.view(np.float64)).reshape(-1, 2); nang = np.isnan(got.view(np.float64)).reshape(-1, 2)
    same = (wb == gb) | (nanw & nang)
    bad = np.flatnonzero(~same.all(axis=1))
    if bad.size:
        for i in bad[:8]:
            print("MISMATCH z=", repr(zz[i]), "want", repr(want[i]), "got", repr(got[i]))
        print(f"{bad.size} of {zz.size} differ"); sys.exit(1)
    print(f"scipy.special.wofz: {zz.size} arguments ({len(grid)}x{len(grid)} branch grid + 100000 random), bitwise identical (nan payload ignored)")


if __name__ == "__main__":
    main()
