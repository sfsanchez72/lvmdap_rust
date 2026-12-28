"""Bitwise check of decompose_spectrum_masked_iterative and interpolate_emission_line_regions (unchanged reference
functions) against lvmdap-trace on real fibres. usage: check_masked_decompose.py REF TRACE_BIN OUTDIR FITS...
(prepare options via env PREP_ARGS)"""
import os, subprocess, sys, json, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_prepare_fit_inputs as tp  # noqa: E402
from scipy.interpolate import UnivariateSpline
from numpy.polynomial import Legendre

ref, exe, out = sys.argv[1:4]; frames = sys.argv[4:]
class InsufficientEmissionLineDataError(ValueError):
    pass
g = dict(np=np, warnings=warnings, UnivariateSpline=UnivariateSpline, Legendre=Legendre,
         InsufficientEmissionLineDataError=InsufficientEmissionLineDataError)
for name, src in tp.extract(os.path.join(ref, "lvmdap", "dap_tools.py"), ["median_fit_spectrum", "decompose_spectrum_masked_iterative",
                            "interpolate_emission_line_regions"]).items():
    exec(compile(src, f"ref:{name}", "exec"), g)
os.makedirs(out, exist_ok=True)
prep = os.environ["PREP_ARGS"].split()
res = {"cases": 0, "exact": 0, "same_error": 0, "fail": []}
KEYS = ["trend_cw", "trend_cw_broad", "eline_only", "st_flux_cw", "pos_abs_flux_cw", "bg_spec", "res_bg_spec",
        "stellar_interpolated", "eline_residual"]
def wr(name, a, dt="<f8"):
    if a is None: return "none"
    p = f"{out}/{name}.bin"; np.asarray(a).astype(dt).tofile(p); return p
def case(tag, kind, wl, fl, lsf, bad, cm, rest, z, ns=3.0, sc=(5, 15, 21), nit=5):
    args = [exe, kind, wr("wl", wl), wr("fl", fl), wr("lsf", lsf), wr("bad", bad, "u1"), wr("cm", cm, "u1"), wr("rest", rest),
            repr(z), repr(ns), ",".join(map(repr, sc)), str(nit), f"{out}/rs", "-"]
    tab = None if rest is None else {"wl": rest}
    err = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind == "interp-lines":
                c, m = g["interpolate_emission_line_regions"](wl, fl, lsf, tab, z, mask_nsigma=ns, bad_pixel_mask=bad, continuum_mask=cm)
                py = {"cleaned": c, "line_mask": m}
            else:
                py = g["decompose_spectrum_masked_iterative"](wl, fl, n_narrow=sc[0], n_medium=sc[1], n_broad=sc[2], tab_el=tab,
                       redshift=z, mask_nsigma=ns, lsf=lsf, bad_pixel_mask=bad, continuum_mask=cm, n_iter=nit)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    r = subprocess.run(args, capture_output=True, text=True)
    res["cases"] += 1
    if err is not None or r.returncode:
        rerr = r.stderr.strip().splitlines()[-1] if r.returncode else None
        if err is not None and rerr is not None and err in rerr:
            res["same_error"] += 1
        else:
            res["fail"].append(f"{tag}: py={err} rs={rerr}")
        return
    ok = True
    for k, v in py.items():
        v = np.asarray(v)
        rs = np.fromfile(f"{out}/rs/{k}.bin", np.uint8 if v.dtype == bool else "<f8")
        ok &= (v.astype(np.uint8) if v.dtype == bool else v).tobytes() == rs.tobytes()
    res["exact"] += ok
    if not ok: res["fail"].append(tag)
for fr in frames:
    L, buf, _, _ = tp.run([ref, fr, "/dev/null"] + prep)
    wl = np.asarray(L["wl__w"], float); fl = np.asarray(L["rss_flux"], float); ef = np.asarray(L["rss_eflux"], float)
    lsf = np.asarray(L["LSF_rss"], float); bp = np.asarray(L["bad_pixels"], bool)
    strong = np.asarray(L["configured_strong_lines"]["wl"], dtype=float)
    n = os.path.basename(fr)[-13:-5]
    z0 = float(L["args"].redshift[0]) if hasattr(L["args"], "redshift") else 0.0009375640589717304
    rows = [0, len(fl) // 2, len(fl) - 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); lsf_mean = np.mean(np.asarray(L["LSF_rss"]), axis=0).astype(float)
    cm = np.zeros(wl.size, bool); cm[(wl > 6540) & (wl < 6600)] = True; cm[(wl > 4990) & (wl < 5020)] = True
    for r in rows:
        f = fl[r]; b = bp[r]
        case(f"{n}-r{r}-dec", "masked-decompose", wl, f, lsf[r], b, None, strong, z0)
        case(f"{n}-r{r}-dec-cm", "masked-decompose", wl, f, lsf[r], b, cm, strong, z0, sc=(3, 5, 11), nit=2)
        case(f"{n}-r{r}-int", "interp-lines", wl, np.where(b, np.nan, f), lsf[r], b, None, strong, z0)
        case(f"{n}-r{r}-int-cm", "interp-lines", wl, f, lsf[r], None, cm, strong, 0.0012, ns=2.0)
    fm = np.nanmean(np.where(bp, np.nan, fl), axis=0); fm = np.where(np.isfinite(fm), fm, 0.0)
    case(f"{n}-mean-dec-nobad", "masked-decompose", wl, fm, lsf_mean, None, None, strong, z0, sc=(4.5, 9.5, 30.0), nit=0)
    case(f"{n}-mean-dec-norest", "masked-decompose", wl, fm, lsf_mean, None, cm, None, z0)
    case(f"{n}-mean-dec-highz", "masked-decompose", wl, fm, lsf_mean, None, None, strong, 0.6)
# error branches
case("err-z", "masked-decompose", wl, fm, lsf_mean, None, None, strong, -1.0)
case("err-nsig", "interp-lines", wl, fm, lsf_mean, None, None, strong, z0, ns=-1.0)
allm = np.ones(wl.size, bool); allm[:1] = False
case("err-anchors-dec", "masked-decompose", wl, fm, lsf_mean, None, allm, strong, z0)
case("err-anchors-int", "interp-lines", wl, fm, lsf_mean, None, allm, strong, z0)
case("err-trend", "masked-decompose", wl, fm, lsf_mean, allm, None, None, z0)
print(json.dumps(res)); json.dump(res, open(f"{out}/results.json", "w"))
