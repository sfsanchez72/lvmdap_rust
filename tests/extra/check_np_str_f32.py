"""Replay the float32 formatters readers::np_str_f32 and fit3d_rebin::py_repr_f32 against str(np.float32(x)).

The pinned callers format np.float32 scalars with f-strings, i.e. str(np.float32) (NumPy Dragon4, unique mode).
Cases: random bit patterns, random magnitudes, constructed exact ties (k + 0.25/0.75 near 2**20..2**24, dyadic
fractions), the 1e-4 / 1e16 boundaries, subnormals and specials.

Usage: python3 check_np_str_f32.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

DRIVER = r'''
use std::io::BufRead;
fn main() {
    for l in std::io::stdin().lock().lines() {
        let b = u32::from_str_radix(l.unwrap().trim(), 16).unwrap();
        let x = f32::from_bits(b);
        println!("{} {}", lvmdap_rs::readers::np_str_f32(x), lvmdap_rs::fit3d_rebin::py_repr_f32(x));
    }
}
'''


def main():
    rng = np.random.default_rng(20261224)
    xs = [rng.integers(0, 2**31, 40000, dtype=np.uint32).view(np.float32)]
    xs.append((rng.uniform(-1, 1, 20000) * 10.0 ** rng.integers(-44, 38, 20000)).astype(np.float32))
    for k in range(16, 25):
        base = rng.integers(2**k, 2**(k + 1), 300).astype(np.float64)
        for frac in (0.25, 0.5, 0.75, 0.125, 0.375):
            xs.append((base + frac).astype(np.float32))
    for p in range(-30, 30):
        xs.append((rng.integers(1, 2**12, 50) * 2.0 ** p).astype(np.float32))
    xs.append(np.array([2097152.25, 1e16, 9.999999e15, 1e-4, 9.9999e-05, 1e-45, 1.1754944e-38, 3.4028235e38, -0.0,
                        0.0, np.inf, -np.inf, np.nan, 0.1, 16777217.0, 1e-5], dtype=np.float32))
    x = np.concatenate(xs)
    x = np.concatenate([x, -x[:20000]])
    data = "".join(f"{b:08x}\n" for b in x.view(np.uint32)).encode()
    with native_driver(None, DRIVER) as run:
        got = [l.split(" ") for l in run(data).decode().splitlines()]
    want = [str(v) for v in x]
    bad = {"np_str_f32": [], "py_repr_f32": []}
    for w, (a, b), v in zip(want, got, x):
        if a != w:
            bad["np_str_f32"].append((w, a))
        if b != w:
            bad["py_repr_f32"].append((w, b))
    for k, v in bad.items():
        for w, g in v[:8]:
            print("MISMATCH", k, w, g)
    print(f"float32 formatters vs str(np.float32): {x.size} values; np_str_f32 mismatches "
          f"{len(bad['np_str_f32'])}; py_repr_f32 mismatches {len(bad['py_repr_f32'])}")
    sys.exit(1 if any(bad.values()) or len(got) != x.size else 0)


if __name__ == "__main__":
    main()
