"""Compare npcompat::dgemv_t_haswell / dgemv_n_haswell with NumPy A @ v (OpenBLAS).
usage: check_gemv.py TRACE_BIN OUTDIR [c|f0|f1|f2 ...]
c: C-ordered A; fN: F-ordered A made as in matched_line_grid (x[:, boolean_mask]), dgemv_n tail variant N."""
import os, subprocess, sys
import numpy as np
exe, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(11)
shapes = [(k, m) for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 61, 161, 2048, 2049, 2050, 2051, 4099) for m in (1, 2, 3, 4, 5, 6, 7, 8, 11, 15, 16, 17, 31, 33, 37, 600, 2047, 2048, 2050, 2051, 4099, 5000, 9999)]

variants = sys.argv[3:] or ["c"]
res = {t: 0 for t in variants}; tot = 0; bad_by_tail = {}
for k, m in shapes:
    if k * m > 3_000_000: continue
    A0 = rng.standard_normal((k, m + 1)) * 10 ** rng.uniform(-3, 3, (k, m + 1)); v = rng.standard_normal(m) * 10 ** rng.uniform(-2, 2, m)
    tot += 1
    for t in variants:
        keep = np.ones(m + 1, bool); keep[rng.integers(0, m + 1)] = False
        A = np.ascontiguousarray(A0[:, keep]) if t == "c" else A0[:, keep]
        assert t == "c" or A.strides == (8, 8 * k)
        ref = A @ v
        np.ascontiguousarray(A).astype("<f8").tofile(f"{out}/A.bin"); v.astype("<f8").tofile(f"{out}/v.bin")
        subprocess.run([exe, "gemv", f"{out}/A.bin", f"{k}:{m}", f"{out}/v.bin", t, f"{out}/y.bin"], check=True)
        y = np.fromfile(f"{out}/y.bin", "<f8")
        if y.tobytes() == ref.tobytes(): res[t] += 1
        else: bad_by_tail.setdefault(t, []).append((k, m, int((y != ref).sum())))
print("shapes", tot, "exact matches by tail variant", res)
for t, b in bad_by_tail.items(): print("tail", t, "mismatching shapes (k, m, n_elements):", b[:12])
