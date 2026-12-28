"""Replay of str(ndarray) for 1-D float64 (src/np_arrayprint.rs) against NumPy 2.3.5 default print options and
under precision=4, suppress=True, linewidth=200 (set by pyFIT3D gas.py), bit for bit. Arrays: real normalised fibre peak fluxes and spectra (SFrame FLUX slices), random magnitudes across the
positional / exponential switch (1e-4, 1e8, ratio 1000), values needing the 8-digit cutoff, exact halves, -0.0,
nan/inf/-inf mixes, line wrapping and >1000-element summarisation."""
import glob, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def main():
    rng = np.random.default_rng(31337)
    arrs = [np.array([]), np.array([0.0]), np.array([-0.0, 0.0]), np.array([np.nan]), np.array([np.inf, -np.inf]),
            np.array([1.0, 2.5, np.nan]), np.array([0.125, 0.5]), np.array([1e8]), np.array([99999999.0]),
            np.array([1e-4, 1.0]), np.array([9.99999e-5, 1.0]), np.array([1.0, 1000.0]), np.array([1.0, 1000.0001]),
            np.array([0.123456785, 0.123456775, 2.000000005, 1.000000015]), np.array([1e300, -1e-300, np.nan]),
            np.array([5e-324]), np.array([123456789.123, 1.0, -np.inf]), np.array([0.1 + 0.2, 1 / 3, 2 / 3])]
    for f in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(f) as h:
            F = np.asarray(h["FLUX"].data, float)
        for r in rng.choice(F.shape[0], 8, replace=False):
            x = F[r][rng.integers(0, 12000):][:int(rng.integers(1, 40))]
            arrs.append(x / np.nanmax(np.abs(x)) if np.isfinite(x).any() else x)
            arrs.append(x * 1e16); arrs.append(x)
        arrs.append(F[0][:1500] * 1e16); arrs.append(F[1][:1001])
    for _ in range(400):
        n = int(rng.integers(1, 30)); sc = 10.0 ** rng.uniform(-12, 12, n) if rng.random() < 0.5 else 10.0 ** rng.uniform(-3, 7) * rng.random(n)
        x = sc * rng.choice([-1, 1], n)
        if rng.random() < 0.2: x[rng.integers(n)] = rng.choice([np.nan, np.inf, -np.inf, 0.0, -0.0])
        if rng.random() < 0.2: x = np.round(x, int(rng.integers(0, 10)))
        arrs.append(x)
    want = [str(a) for a in arrs]
    # the same arrays under pyFIT3D modelling/gas.py's np.set_printoptions(precision=4, suppress=True, linewidth=200)
    with np.printoptions(precision=4, suppress=True, linewidth=200):
        want += [str(a) for a in arrs]
    blob = b"".join(np.r_[a.size, a].astype("<f8").tobytes() for a in arrs)
    with native_driver(None, DRIVER) as run:
        got = run(blob).decode().split("\x00")[:-1]
    arrs = arrs + arrs
    if len(got) != len(want): print("MISMATCH count", len(got), len(want)); sys.exit(1)
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w: print("MISMATCH", i, repr(arrs[i][:8]), "\n rust:", repr(g[:400]), "\n py:  ", repr(w[:400])); sys.exit(1)
    print(f"np_arrayprint: {len(arrs) // 2} arrays x 2 print-option sets (default; precision 4, suppress, linewidth 200) (real fibre fluxes, exp/positional switch, cutoff rounding, non-finite, "
          f"wrapping, summarisation) identical to str(ndarray)")


DRIVER = r"""
use std::io::{Read, Write};
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
 let mut o = String::new(); let mut i = 0;
 while i < v.len() { let n = v[i] as usize; i += 1; o.push_str(&lvmdap_rs::np_arrayprint::array_str_f64(&v[i..i+n])); o.push('\0'); i += n; }
 i = 0;
 while i < v.len() { let n = v[i] as usize; i += 1; o.push_str(&lvmdap_rs::np_arrayprint::array_str_f64_opts(&v[i..i+n], 4, true, 200)); o.push('\0'); i += n; }
 std::io::stdout().write_all(o.as_bytes()).unwrap(); }
"""

if __name__ == "__main__":
    main()
