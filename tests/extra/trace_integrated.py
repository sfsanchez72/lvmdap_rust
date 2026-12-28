"""Run the reference stage up to dap.py:509, then dap.py lines 550-614 verbatim (integrated spectra, integrated
repair, prepare_integrated_spectrum, automatic flux scale); dump the outputs for replay comparison.

usage: trace_integrated.py REF FITS OUTDIR <prepare options> [--z X] [--auto-z-min X] [--auto-z-max X]
       [--sn-cut TOKEN] [--integrated-fiberids a,b,...|none] [--flux-scale-org A:B]
       [--negate-band LO:HI] [--nan-band LO:HI] [--redshift 1] [--zr R1,R2,R3] [--rz-params N_NARROW,N_MEDIUM,
       N_BROAD,N_ITER,PEAK_THRESHOLD,N_CUT_PEAKS,VEL_TOL,MIN_MATCHES] [--rz-verbose 0|1] [--rz-auto 0|1]
       [--gas-prior-z X] [--rz-mask none|general]
--redshift 1 also runs dap.py lines 630-651 (estimate_integrated_redshift on the gas-weighted spectrum).
--int-masks 1 then runs dap.py line 520 (lsf_mean), 525 (gas_prior_z) and 694-705 (integrated make_masks), with
[--cloud SOURCE:MIN:MAX:HALF] [--scan-half X] [--mm-sn-cut X] [--peak-nsigma X] [--mask-nsigma X] [--sigma-int X].
Branch probes (applied identically by the Rust driver before the block): --negate-band sets rss_flux to -|flux|
and --nan-band sets rss_flux to NaN for wavelengths LO <= wl <= HI.
"""
import ast, contextlib, io, json, os, sys, textwrap, warnings
import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_prepare_fit_inputs as tp  # noqa: E402

OWN = ("--z", "--auto-z-min", "--auto-z-max", "--sn-cut", "--integrated-fiberids", "--flux-scale-org", "--negate-band",
       "--nan-band", "--redshift", "--zr", "--rz-params", "--rz-verbose", "--rz-auto", "--gas-prior-z", "--rz-mask",
       "--int-masks", "--cloud", "--scan-half", "--mm-sn-cut", "--peak-nsigma", "--mask-nsigma", "--sigma-int")
RZ_DEFAULT = "5,15,21,5,2,1,150,3"   # production YAML (n_narrow ... min_matches)
ZR_DEFAULT = "0.00016678230239632811,-0.002398081988954832,0.004273210106898293"


def sol_str(s):
    return "|".join([repr(float(s.z)), repr(float(s.velocity_kms)), str(s.n_matches), repr(float(s.score)),
                     repr(float(s.rms_velocity_kms)), ",".join(m["name"] for m in s.matches), repr(float(s.matched_weight)),
                     repr(float(s.group_bonus)), ",".join(s.detected_groups), repr(float(s.residual_penalty))])


def load_redshift(ref, g):
    """Bring estimate_integrated_redshift and its callees, unchanged, into the namespace g."""
    import sys as _sys
    from dataclasses import dataclass
    from scipy.interpolate import UnivariateSpline
    from scipy.optimize import linear_sum_assignment
    from numpy.polynomial import Legendre
    from copy import deepcopy
    L = os.path.join(ref, "lvmdap")
    g.update(dataclass=dataclass, UnivariateSpline=UnivariateSpline, linear_sum_assignment=linear_sum_assignment,
             Legendre=Legendre, copy=deepcopy, sys=_sys, math=__import__("math"))
    g["__sigma_to_FWHM__"] = 2*(2*np.log(2))**0.5
    srcs = []
    srcs += tp.extract(os.path.join(L, "pyFIT3D", "common", "io.py"), ["print_verbose"]).values()
    st = tp.extract(os.path.join(L, "pyFIT3D", "common", "stats.py"), ["median_filter", "hyperbolic_fit_par", "round_up_to_odd"])
    srcs += [st["round_up_to_odd"], st["hyperbolic_fit_par"], st["median_filter"].replace("def median_filter(", "def st_median_filter(", 1)]
    srcs += tp.extract(os.path.join(L, "pyFIT3D", "common", "tools.py"), ["peak_finder"]).values()
    srcs += tp.extract(os.path.join(L, "dap_tools.py"), ["median_fit_spectrum", "decompose_spectrum", "velocity_residual",
                       "match_lines", "refine_redshift", "redshift_to_velocity", "find_redshift_weights", "print_solution"]).values()
    srcs += tp.extract(os.path.join(L, "dap_core.py"), ["estimate_integrated_redshift"]).values()
    tools = open(os.path.join(L, "dap_tools.py")).read()
    t = ast.parse(tools)
    for n in t.body:
        if isinstance(n, ast.ClassDef) and n.name == "RedshiftSolution":
            # get_source_segment excludes decorators; the reference class is decorated with a bare @dataclass
            assert [ast.unparse(d) for d in n.decorator_list] == ["dataclass"]
            srcs.append("@dataclass\n" + ast.get_source_segment(tools, n))
    core = open(os.path.join(L, "dap_core.py")).read().splitlines()
    srcs.append("\n".join(core[3298:3367]))      # REFERENCE_LINES, LINE_WEIGHTS, LINE_GROUPS (dap_core.py 3299-3367)
    g["C_KMS"] = 299792.458                        # dap_tools.py:7432
    for src in srcs:
        exec(compile(src, "ref", "exec"), g)


def main(argv):
    ref = argv[0]
    o = {"--z": "0.0009375640589717304", "--auto-z-min": "0.0006039994541790742",
         "--auto-z-max": "0.0012711286637643866", "--sn-cut": "5", "--integrated-fiberids": "none",
         "--flux-scale-org": "-1:1"}
    rest = []
    it = iter(argv[3:])
    for k in it:
        v = next(it)
        if k in OWN:
            o[k] = v
        else:
            rest += [k, v]
    L, buf, g, outdir = tp.run(argv[:3] + rest)
    core = tp.extract(os.path.join(ref, "lvmdap", "dap_core.py"),
                      ["create_integrated_spectra", "_mean_valid_spectra", "prepare_integrated_spectrum"])
    tools = tp.extract(os.path.join(ref, "lvmdap", "dap_tools.py"), ["nanaverage"])
    g["median_filter"] = median_filter
    for name, src in list(core.items()) + list(tools.items()):
        exec(compile(src, f"ref:{name}", "exec"), g)
    args = L["args"]
    args.redshift = [float(o["--z"])]
    args.auto_z_min, args.auto_z_max = float(o["--auto-z-min"]), float(o["--auto-z-max"])
    tok = o["--sn-cut"]; args.SN_CUT = int(tok) if tok.lstrip("-").isdigit() else float(tok)
    if o["--integrated-fiberids"] != "none":
        args.integrated_fiberids = [int(x) for x in o["--integrated-fiberids"].split(",")]
    a, b = o["--flux-scale-org"].split(":")
    num = lambda t: int(t) if t.lstrip("-").isdigit() else float(t)
    args.flux_scale = [num(a), num(b)]
    lines = open(os.path.join(ref, "lvmdap", "_cmdline", "dap.py")).read().splitlines()
    block = textwrap.dedent("\n".join(lines[549:614]))   # dap.py lines 550-614
    buf2 = io.StringIO()
    loc = dict(L)
    for opt in ("--negate-band", "--nan-band"):
        if opt in o:
            lo, hi = map(float, o[opt].split(":"))
            cols = (L["wl__w"] >= lo) & (L["wl__w"] <= hi)
            fl = np.array(loc["rss_flux"], copy=True)
            fl[:, cols] = -np.abs(fl[:, cols]) if opt == "--negate-band" else np.nan
            loc["rss_flux"] = fl
    with contextlib.redirect_stdout(buf2), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(block, "dap.py:550-614", "exec"), g, loc)
    os.makedirs(outdir, exist_ok=True)
    arrays = {}
    def put(name, x):
        x = np.asarray(x)
        if x.dtype == bool:
            x = x.astype(np.uint8)
        open(os.path.join(outdir, f"{name}.bin"), "wb").write(x.astype(x.dtype.newbyteorder("<"), copy=False).tobytes())
        arrays[name] = {"dtype": x.dtype.name, "shape": list(x.shape)}
    I = loc["integrated"]
    for k in sorted(I):
        if k != "int_cw_fallback":
            put("I_" + k, I[k])
    for k in ("bad_integrated", "int_fit_flux", "int_fit_eflux", "m_flux", "e_flux", "s_flux", "m_flux_rss"):
        put(k, loc[k])
    fs = loc["args"].flux_scale
    meta = {"arrays": arrays,
            "header": {"int_cw_fallback": bool(I["int_cw_fallback"]), "m_flux_SN": repr(float(loc["m_flux_SN"])),
                       "flux_scale": [repr(float(x)) for x in fs], "flux_scale_types": [type(x).__name__ for x in fs]},
            "log": buf2.getvalue().split("\n")}
    if o.get("--redshift") == "1":
        load_redshift(ref, g)
        rz = [float(x) for x in o.get("--rz-params", RZ_DEFAULT).split(",")]
        a2 = loc["args"]
        a2.redshift = [float(o["--z"])] + [float(x) for x in o.get("--zr", ZR_DEFAULT).split(",")]
        a2.n_narrow, a2.n_medium, a2.n_broad, a2.n_iter = (int(x) for x in rz[:4])
        a2.peak_threshold, a2.n_cut_peaks, a2.velocity_tolerance = rz[4], rz[5], rz[6]
        a2.min_matches = int(rz[7])
        a2.verbose = o.get("--rz-verbose", "0") == "1"
        a2.auto_redshift = o.get("--rz-auto", "1") == "1"
        a2.plot = False
        a2.w_range_nl = [3750, 4200]
        if "--gas-prior-z" in o:
            a2.gas_prior_redshift = float(o["--gas-prior-z"])
        loc["general_wave_mask"] = loc["general_wave_mask"] if o.get("--rz-mask", "general") == "general" else None
        lines2 = lines[629:651]                      # dap.py lines 630-651
        buf3 = io.StringIO()
        with contextlib.redirect_stdout(buf3), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                exec(compile(textwrap.dedent("\n".join(lines2)), "dap.py:630-651", "exec"), g, loc)
            except Exception as e:
                meta["log"] = buf2.getvalue().split("\n")[:-1] + buf3.getvalue().split("\n")
                json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"), indent=1)
                raise SystemExit(f"{type(e).__name__}: {e}")
        D = loc["out_decompose_flux_rss"]
        for k in ("trend_cw", "trend_cw_broad", "eline_only", "st_flux_cw", "pos_abs_flux_cw", "bg_spec", "res_bg_spec"):
            put("D_" + k, D[k])
        ga = loc["gas_args"]
        meta["header"].update({"z_guess": repr(float(loc["z_guess"])), "z_guess_type": type(loc["z_guess"]).__name__,
                               "gas_redshift": [repr(float(x)) for x in ga.redshift],
                               "gas_redshift_types": [type(x).__name__ for x in ga.redshift],
                               "args_redshift": [repr(float(x)) for x in loc["args"].redshift],
                               "solutions": [sol_str(s) for s in loc["find_z_out_w"]]})
        meta["log"] = buf2.getvalue().split("\n")[:-1] + buf3.getvalue().split("\n")
    if o.get("--int-masks") == "1":
        import trace_make_masks as tm
        from collections import defaultdict
        from time import perf_counter
        tm.load_modules(ref)
        from lvmdap.multicomp_continuum import MASK_DEFAULTS
        from astropy.io import fits
        a3 = loc["args"]
        if "--gas-prior-z" in o:
            a3.gas_prior_redshift = float(o["--gas-prior-z"])
        names = {"--scan-half": "multicomp_scan_half_range_kms", "--mm-sn-cut": "multicomp_scan_sn_cut",
                 "--peak-nsigma": "multicomp_peak_nsigma", "--mask-nsigma": "multicomp_mask_nsigma",
                 "--sigma-int": "multicomp_sigma_int_kms"}
        cloud_windows = None
        if o.get("--cloud", "none") != "none":
            src_, lo, hi, half = o["--cloud"].split(":")
            a3.gas_prior_source, a3.gas_map_velocity_half_range_kms = src_, float(half)
            a3.gas_prior_secondary_min_kms, a3.gas_prior_secondary_max_kms = float(lo), float(hi)
            dsrc = open(os.path.join(ref, "lvmdap", "_cmdline", "dap.py")).read()
            seg = [ast.get_source_segment(dsrc, n) for n in ast.parse(dsrc).body
                   if isinstance(n, ast.FunctionDef) and n.name == "_cloud_scan_windows"][0]
            ns = dict(np=np); exec(compile(seg, "ref:_cloud_scan_windows", "exec"), ns)
            cloud_windows = ns["_cloud_scan_windows"](a3)
        loc.update(hdr_0=fits.getheader(a3.lvm_file, 0), multicomp_enabled=True, stage1=True, perf_counter=perf_counter,
                   stage_times=defaultdict(float), cloud_windows=cloud_windows,
                   mask_settings={k: float(o.get(opt, MASK_DEFAULTS[k])) for opt, k in names.items()})
        g["make_masks"] = sys.modules["lvmdap.multicomp_continuum"].make_masks
        pre = "\n".join(lines[i].strip() for i in (519, 524))   # dap.py 520 (lsf_mean) and 525 (gas_prior_z)
        blk = textwrap.dedent("\n".join(lines[693:705]))                          # dap.py 694-705
        buf4 = io.StringIO()
        with contextlib.redirect_stdout(buf4), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                exec(compile(pre, "dap.py:520,525", "exec"), g, loc)
                exec(compile(blk, "dap.py:694-705", "exec"), g, loc)
            except Exception as e:
                meta["log"] = meta["log"][:-1] + buf4.getvalue().split("\n")
                json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"), indent=1)
                raise SystemExit(f"{type(e).__name__}: {e}")
        put("M_lsf_mean", loc["lsf_mean"])
        put("M_integrated_continuum_mask", loc["integrated_continuum_mask"])
        put("M_masks", loc["masks"])
        put("M_velocities", loc["m_velocities"]); put("M_kinds", loc["m_kinds"]); put("M_scores", loc["m_scores"])
        meta["log"] = meta["log"][:-1] + buf4.getvalue().split("\n")
    json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
