"""Replay npcompat::py_repr_f64 against Python repr(float) / str(np.float64).

Cases:
- random bit patterns and random magnitudes;
- constructed exact ties: halfway between two shortest strings, e.g. integers + 0.25/0.75 near 2**50..2**53 and
  dyadic fractions at many scales;
- the -4 / 16 notation boundaries, subnormals, signed zeros, inf and nan.

Usage: python3 check_py_repr_f64.py
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

DRIVER = r'''
use std::io::BufRead;
fn main() {
    for l in std::io::stdin().lock().lines() {
        let b = u64::from_str_radix(l.unwrap().trim(), 16).unwrap();
        println!("{}", lvmdap_rs::npcompat::py_repr_f64(f64::from_bits(b)));
    }
}
'''


def main():
    rng = np.random.default_rng(20261224)
    xs = list(rng.integers(0, 2**63, 40000, dtype=np.uint64).view(np.float64))
    xs += list(rng.uniform(-1, 1, 20000) * 10.0 ** rng.integers(-320, 308, 20000))
    for k in range(40, 54):
        base = rng.integers(2**k, 2**(k + 1), 300).astype(np.float64)
        for frac in (0.25, 0.5, 0.75, 0.125, 0.375, 0.625, 0.875):
            xs += list(base + frac)
    for p in range(-60, 60):
        xs += list((rng.integers(1, 2**20, 50) * 2.0 ** p).astype(np.float64))
    xs += [1359694344624045.25, 1e16, 9999999999999998.0, 1e-4, 9.999999999999999e-05, 1e-5, 0.0001, 5e-324,
           2.2250738585072014e-308, 1.7976931348623157e308, -0.0, 0.0, float("inf"), float("-inf"), float("nan"),
           0.1, 0.2, 0.30000000000000004, 123456789012345678.0, 1e22, 1e23, 2.5, -2.5e-7]
    xs = [float(x) for x in xs] + [-float(x) for x in xs[:20000]]
    data = "".join(f"{struct.unpack('<Q', struct.pack('<d', x))[0]:016x}\n" for x in xs).encode()
    with native_driver(None, DRIVER) as run:
        got = run(data).decode().splitlines()
    want = [repr(x) for x in xs]
    np_ok = all(str(np.float64(x)) == repr(x) for x in xs[:5000])
    bad = [(w, g) for w, g in zip(want, got) if w != g]
    for w, g in bad[:15]:
        print("MISMATCH", w, g)
    print(f"npcompat.py_repr_f64: {len(xs)} values (random bits, magnitudes, {14 * 300 * 7} constructed ties, "
          f"boundaries); identical {len(xs) - len(bad)}; mismatches {len(bad)}; str(np.float64)==repr: {np_ok}")
    sys.exit(1 if bad or not np_ok or len(got) != len(xs) else 0)


if __name__ == "__main__":
    main()
