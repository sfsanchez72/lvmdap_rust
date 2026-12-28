"""Bitwise check of pyFIT3D pdl_stats, calc_chi_sq, _eline_model, _poly1d_model (unchanged reference) against
lvmdap-trace gas-prims on windows of real spectra. usage: check_gas_prims.py REF TRACE_BIN OUTDIR FITS (env PREP_ARGS)"""
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_prepare_fit_inputs as tp  # noqa: E402
ref, exe, out, fr = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
g = {"np": np, "__c__": 299792.458}
for f, names in (("stats.py", ["pdl_stats", "calc_chi_sq"]), ("../modelling/gas.py", ["_eline_model", "_poly1d_model"])):
    for name, src in tp.extract(os.path.join(ref, "lvmdap", "pyFIT3D", "common", f), names).items():
        exec(compile(src, name, "exec"), g)
L, _, _, _ = tp.run([ref, fr, "/dev/null"] + os.environ["PREP_ARGS"].split())
wl = np.asarray(L["wl__w"], float); fl = np.asarray(L["rss_flux"], float); ef = np.asarray(L["rss_eflux"], float)
res = {"cases": 0, "exact": 0, "fail": []}
rng = np.random.RandomState(3)
for k in range(40):
    r = rng.randint(len(fl)); i0 = rng.randint(0, wl.size - 400); n = rng.randint(5, 400)
    w, f, e = wl[i0:i0+n].copy(), fl[r, i0:i0+n].copy(), ef[r, i0:i0+n].copy()
    if k % 5 == 0: e[::7] = 0.0
    if k % 7 == 0: f[3] = np.nan
    mu = float(w[n // 2]); pars = np.array([mu, rng.uniform(-50, 500), rng.uniform(0.3, 3) if k % 9 else 0.0, rng.uniform(-300, 300), 0, 0, 0, 0, 0])
    poly = rng.uniform(-1, 1, size=1 + k % 4) * (10.0 ** -np.arange(1 + k % 4) * 3)   # 1-4 coefficients (j up to 3: libm pow)
    for nm, a in (("w", w), ("f", f), ("e", e)): a.astype("<f8").tofile(f"{out}/{nm}.bin")
    subprocess.run([exe, "gas-prims", f"{out}/w.bin", f"{out}/f.bin", f"{out}/e.bin", ",".join(map(repr, pars.tolist())),
                    ",".join(map(repr, poly.tolist())), f"{out}/rs"], check=True)
    em = g["_eline_model"](pars, w); en = g["_eline_model"](pars, w, normed=True); pm = g["_poly1d_model"](poly, w)
    c0 = g["calc_chi_sq"](f, em, e, 0); c3 = g["calc_chi_sq"](f, pm, e, 3)
    py = {"stats": np.array(g["pdl_stats"](f), float), "eline": em, "eline_normed": en, "poly": pm,
          "chi": np.array([c0[0], c0[1], c3[0], c3[1]], float)}
    ok = all(np.asarray(v, float).tobytes() == open(f"{out}/rs/{kk}.bin", "rb").read() for kk, v in py.items())
    res["cases"] += 1; res["exact"] += ok
    if not ok: res["fail"].append(k)
print(json.dumps(res)); json.dump(res, open(f"{out}/results.json", "w"))
