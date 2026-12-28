"""Bitwise check of float64 exp/hypot/sqrt: NumPy vs Rust (glibc). usage: check_ufuncs.py TRACE_BIN OUTDIR"""
import os, subprocess, sys
import numpy as np
exe, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(5)
n = 2_000_000
cases = {
  "exp": (np.concatenate([-0.5 * rng.uniform(0, 60, n) ** 2 / rng.uniform(0.5, 3, n) ** 0 , rng.uniform(-745, 709, n // 4),
                           -0.5 * (rng.standard_normal(n // 2) * 8) ** 2, [0.0, -0.0, -1e-300, 1e-300, np.inf, -np.inf, np.nan, -746, 710]]), None),
  "hypot": (rng.standard_normal(n) * 10 ** rng.uniform(-3, 3, n), rng.uniform(0, 1, n) * 10 ** rng.uniform(-3, 1, n)),
  "sqrt": (np.abs(rng.standard_normal(n)) * 10 ** rng.uniform(-20, 20, n), None),
}
for name, (x, y) in cases.items():
    x = np.ascontiguousarray(x, dtype=np.float64); yy = np.zeros_like(x) if y is None else np.ascontiguousarray(y, np.float64)
    x.astype("<f8").tofile(f"{out}/x.bin"); yy.astype("<f8").tofile(f"{out}/y.bin")
    subprocess.run([exe, "ufunc", name, f"{out}/x.bin", f"{out}/y.bin", f"{out}/o.bin"], check=True)
    rs = np.fromfile(f"{out}/o.bin", "<f8")
    with np.errstate(all="ignore"):
        py = {"exp": np.exp, "sqrt": np.sqrt}.get(name, None)
        py = py(x) if py else np.hypot(x, yy)
    bad = np.flatnonzero(rs.view(np.uint64) != py.view(np.uint64))
    print(name, len(x), "values, bit mismatches:", bad.size, "" if not bad.size else f"e.g. x={x[bad[0]]!r} py={py[bad[0]]!r} rs={rs[bad[0]]!r}")
