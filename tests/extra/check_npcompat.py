"""Bitwise check of src/npcompat.rs kernels against NumPy/SciPy. usage: check_npcompat.py TRACE_BIN OUTDIR [REAL_FITS]"""
import os, subprocess, sys, json
import numpy as np
from scipy.ndimage import median_filter

exe, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(20261220)
cases = []
for dt in (np.float64, np.float32):
    for (nr, nc) in ((3, 7), (2, 25), (4, 26), (3, 51), (2, 52), (5, 129), (3, 1000), (2, 4487), (2, 12401)):
        for frac in (0.0, 0.01, 0.2, 0.5):
            a = (rng.standard_normal((nr, nc)) * 10 ** rng.uniform(-2, 2, (nr, nc))).astype(dt)
            a[rng.random((nr, nc)) < frac] = np.nan
            if frac >= 0.2:
                a[0, : min(nc, 60)] = np.nan          # NaN runs
            if nc > 30:
                a[-1, 10:30] = a[-1, 10]             # ties
                a[-1, 5] = np.inf; a[-1, 6] = -np.inf
            cases.append((f"{dt.__name__}-{nr}x{nc}-nan{frac}", a))
if len(sys.argv) > 3:
    from astropy.io import fits
    d = fits.getdata(sys.argv[3]).astype(np.float64)
    cases.append(("real-IC342-f64", np.ascontiguousarray(d)))
    cases.append(("real-IC342-f32", np.ascontiguousarray(d.astype(np.float32))))
res = {}
for name, a in cases:
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    a.astype(a.dtype.newbyteorder("<")).tofile(os.path.join(d, "in.bin"))
    subprocess.run([exe, "npcheck", os.path.join(d, "in.bin"), a.dtype.name, f"{a.shape[0]}:{a.shape[1]}", d], check=True)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        ref = {"sum": np.sum(a, axis=1), "nanstd": np.nanstd(a, axis=1), "medfilt": median_filter(a, size=(1, 51))}
    r = {}
    for k, v in ref.items():
        got = np.fromfile(os.path.join(d, k + ".bin"), dtype=a.dtype)
        v = np.ascontiguousarray(v, dtype=a.dtype).ravel()
        bad = np.flatnonzero(got.view(np.uint8).reshape(len(got), -1).tobytes() != b"" and
                             (got.view(np.uint8).reshape(len(got), -1) != v.view(np.uint8).reshape(len(v), -1)).any(axis=1))
        r[k] = int(bad.size)
    res[name] = r
tot = {k: sum(v[k] for v in res.values()) for k in ("sum", "nanstd", "medfilt")}
json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
print(len(cases), "cases; mismatching elements:", tot)
for n, v in res.items():
    if any(v.values()): print("  ", n, v)
