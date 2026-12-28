"""Bitwise check of decompose_spectrum / median_fit_spectrum (spline) against the unchanged reference functions on
real spectra. usage: check_decompose.py REF TRACE_BIN OUTDIR FITS... (prepare options via env PREP_ARGS)"""
import os, subprocess, sys, json, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_prepare_fit_inputs as tp  # noqa: E402
from scipy.interpolate import UnivariateSpline
from numpy.polynomial import Legendre

ref, exe, out = sys.argv[1:4]; frames = sys.argv[4:]
g = dict(np=np, warnings=warnings, UnivariateSpline=UnivariateSpline, Legendre=Legendre)
for name, src in tp.extract(os.path.join(ref, "lvmdap", "dap_tools.py"), ["median_fit_spectrum", "decompose_spectrum"]).items():
    exec(compile(src, f"ref:{name}", "exec"), g)
os.makedirs(out, exist_ok=True)
prep = os.environ["PREP_ARGS"].split()
res = {"cases": 0, "exact": 0, "errors_same": 0, "fail": []}
def cmp(tag, py, rsdir):
    ok = all(np.asarray(py[k], float).tobytes() == np.fromfile(f"{rsdir}/{k}.bin", "<f8").tobytes() for k in py)
    res["cases"] += 1; res["exact"] += ok
    if not ok: res["fail"].append(tag)
def run_dec(tag, wl, f, params):
    wl.astype("<f8").tofile(f"{out}/wl.bin"); f.astype("<f8").tofile(f"{out}/f.bin")
    with warnings.catch_warnings(record=True) as wr:
        warnings.simplefilter("always")
        py = g["decompose_spectrum"](wl, f, params[0], params[1], params[2], n_iter=params[3])
    r = subprocess.run([exe, "decompose", f"{out}/wl.bin", f"{out}/f.bin", *map(str, params), "x", f"{out}/rs"], capture_output=True, text=True)
    if r.returncode: res["fail"].append(tag + " rust-error " + r.stderr[-200:]); res["cases"] += 1; return
    cmp(tag, py, f"{out}/rs")
for fr in frames:
    L, buf, _, _ = tp.run([ref, fr, "/dev/null"] + prep)
    wl = np.asarray(L["wl__w"], float); fl = np.asarray(L["rss_flux"], float)
    n = os.path.basename(fr)[-13:-5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); mean = np.nanmean(fl, axis=0)
    spectra = {"mean": mean}
    for r in (0, len(fl) // 2, len(fl) - 1):
        spectra[f"fib{r}"] = fl[r]
    for sname, f in spectra.items():
        good = np.isfinite(f)
        f = f.copy(); f[~good] = np.interp(wl[~good], wl[good], f[good])
        for params in ((3, 5, 21, 5), (3, 5, 11, 11), (2.5, 7.5, 30.0, 0)):
            run_dec(f"{n}-{sname}-{params}", wl, f, params)
    # short inputs: spline orders k = 1, 2, 3 and the < 2 node branch, with NaNs in the input
    for npx, dw in ((40, 30.0), (60, 20.0), (80, 10.0), (12, 100.0), (500, 0.7)):
        w = wl[3000:3000 + npx]; s = fl[len(fl) // 3, 3000:3000 + npx].copy(); s[5] = np.nan
        w.astype("<f8").tofile(f"{out}/w.bin"); s.astype("<f8").tofile(f"{out}/s.bin")
        py = g["median_fit_spectrum"](w, s, dw, method="spline")
        subprocess.run([exe, "median-fit", f"{out}/w.bin", f"{out}/s.bin", str(dw), "3", f"{out}/m.bin"], check=True)
        ok = py.tobytes() == np.fromfile(f"{out}/m.bin", "<f8").tobytes()
        res["cases"] += 1; res["exact"] += ok
        if not ok: res["fail"].append(f"{n}-medfit-{npx}-{dw}")
print(json.dumps(res))
json.dump(res, open(f"{out}/results.json", "w"))
