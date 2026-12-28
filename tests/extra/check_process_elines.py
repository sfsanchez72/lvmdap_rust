"""Bitwise check of process_elines_spec (unchanged reference, with peak_finder, running_std_spec, eline,
median_fit_spectrum, interpolate_emission_line_regions) against lvmdap-trace on real fibres. The eline_spec input is
the reference decompose_spectrum_masked_iterative eline_residual, as in fit_individual_rss_spectrum_or_adopt_result.
usage: check_process_elines.py REF TRACE_BIN OUTDIR FITS...  (prepare options via env PREP_ARGS)"""
import contextlib, io, os, subprocess, sys, json, warnings, copy as _copy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_prepare_fit_inputs as tp  # noqa: E402
import trace_integrated as ti  # noqa: E402

ref, exe, out = sys.argv[1:4]; frames = sys.argv[4:]
class InsufficientEmissionLineDataError(ValueError):
    pass
g = dict(np=np, warnings=warnings, InsufficientEmissionLineDataError=InsufficientEmissionLineDataError)
ti.load_redshift(ref, g)     # peak_finder and its helpers, median_fit_spectrum, ...
for name, src in tp.extract(os.path.join(ref, "lvmdap", "dap_tools.py"), ["decompose_spectrum_masked_iterative",
        "interpolate_emission_line_regions", "running_std_spec", "eline", "process_elines_spec"]).items():
    exec(compile(src, f"ref:{name}", "exec"), g)
os.makedirs(out, exist_ok=True)
prep = os.environ["PREP_ARGS"].split()
res = {"cases": 0, "exact": 0, "same_error": 0, "fail": []}
def wr(name, a, dt="<f8"):
    if a is None: return "none"
    p = f"{out}/{name}.bin"; np.asarray(a).astype(dt).tofile(p); return p
def case(tag, wl, fl, ef, el, lsf, rest, bad, z, pt=2.0, ncut=1.0, smooth=15, vt=150.0, verbose=True, interp=False):
    args = [exe, "process-elines", wr("wl", wl), wr("fl", fl), wr("ef", ef), wr("el", el), wr("lsf", lsf), wr("rest", rest),
            wr("bad", bad, "u1"), repr(z), ",".join(map(repr, (pt, ncut, float(smooth), vt))), f"{int(verbose)},{int(interp)}", f"{out}/rs"]
    err = None; buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            py = g["process_elines_spec"](wl, fl, ef, el, lsf, {"wl": rest}, z_guess=z, peak_threshold=pt, n_cut_peaks=ncut,
                                          smooth_size=smooth, velocity_tolerance=vt, do_plot=False, verbose=verbose,
                                          bad_pixel_mask=bad, interpolate_stellar=interp)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    r = subprocess.run(args, capture_output=True, text=True)
    res["cases"] += 1
    if err is not None or r.returncode:
        rerr = r.stderr.strip().splitlines()[-1] if r.returncode else None
        if err is not None and rerr is not None and err in rerr: res["same_error"] += 1
        else: res["fail"].append(f"{tag}: py={err} rs={rerr}")
        return
    ok = buf.getvalue() == open(f"{out}/rs/log.txt").read()
    for k, v in py.items():
        v = np.asarray(v)
        rs = np.fromfile(f"{out}/rs/{k}.bin", np.uint8 if v.dtype == bool else "<f8")
        ok &= (v.astype(np.uint8) if v.dtype == bool else v.astype(float)).tobytes() == rs.tobytes()
    res["exact"] += ok
    if not ok: res["fail"].append(tag)
    res.setdefault("matched", []).append(int(np.count_nonzero(py["mask_matched_peaks"])))
for fr in frames:
    L, buf, _, _ = tp.run([ref, fr, "/dev/null"] + prep)
    wl = np.asarray(L["wl__w"], float); fl = np.asarray(L["rss_flux"], float); ef = np.asarray(L["rss_eflux"], float)
    lsf = np.asarray(L["LSF_rss"], float); bp = np.asarray(L["bad_pixels"], bool)
    strong = np.asarray(L["configured_strong_lines"]["wl"], dtype=float)
    n = os.path.basename(fr)[-13:-5]; z0 = 0.0009375640589717304
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fm = np.nanmean(np.where(bp, np.nan, fl), axis=0); fm = np.where(np.isfinite(fm), fm, 0.0)
        em = np.sqrt(np.nanmean(np.where(bp, np.nan, ef) ** 2, axis=0)) / np.sqrt(len(fl)); em = np.where(np.isfinite(em), em, 1.0)
        lsf_mean = np.mean(np.asarray(L["LSF_rss"]), axis=0).astype(float)
    spectra = [("mean", fm, em, lsf_mean, None)] + [(f"r{r}", fl[r], ef[r], lsf[r], bp[r]) for r in (0, len(fl) // 2, len(fl) - 1)]
    for sname, f, e, l, b in spectra:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = g["decompose_spectrum_masked_iterative"](wl, f, n_narrow=5, n_medium=15, n_broad=21, tab_el={"wl": strong},
                                                             redshift=z0, mask_nsigma=3.0, lsf=l, bad_pixel_mask=b, n_iter=5)
            el = d["eline_residual"]
        except Exception as exc:
            res["fail"].append(f"{n}-{sname}: decomposition failed {exc}"); continue
        case(f"{n}-{sname}-prod", wl, f, e, el, l, strong, b, z0)
        case(f"{n}-{sname}-interp", wl, f, e, el, l, strong, b, z0, interp=True, verbose=False)
    case(f"{n}-mean-loose", wl, fm, em, el, lsf_mean, strong, None, z0, pt=1.0, ncut=0.0, smooth=5, vt=600.0)
case("err-width", wl, fm, em, el, lsf_mean, strong, None, z0, smooth=1)
print(json.dumps(res)); json.dump(res, open(f"{out}/results.json", "w"))
