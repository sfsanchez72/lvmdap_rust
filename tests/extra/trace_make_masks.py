"""Run the reference stage up to dap.py:509 (trace_prepare_fit_inputs.run), then dap.py lines 520-548 verbatim
(LSF mean, multi-component scan and masks, scan columns, summary line); dump the outputs for replay comparison.

usage: trace_make_masks.py REF FITS OUTDIR <prepare options> [--stellar-z X] [--gas-z X|none] [--cloud SOURCE:MIN:MAX:HALF|none]
       [--scan-half X] [--sn-cut X] [--peak-nsigma X] [--mask-nsigma X] [--sigma-int X] [--stage1 0|1]
Modules multicomp_continuum and component_scan are loaded from REF unchanged; lvmdap.pek_tools is reduced to its
unchanged print_progress_bar (its other imports are not needed by this stage).
"""
import ast, contextlib, importlib.util, io, json, os, sys, textwrap, types, warnings
from collections import defaultdict
from time import perf_counter
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_prepare_fit_inputs as tp  # noqa: E402


def load_modules(ref):
    pkg = types.ModuleType("lvmdap"); pkg.__path__ = [os.path.join(ref, "lvmdap")]; sys.modules["lvmdap"] = pkg
    pek = types.ModuleType("lvmdap.pek_tools")
    src = open(os.path.join(ref, "lvmdap", "pek_tools.py")).read()
    seg = [ast.get_source_segment(src, n) for n in ast.parse(src).body
           if isinstance(n, ast.FunctionDef) and n.name == "print_progress_bar"][0]
    exec(compile(seg, "ref:print_progress_bar", "exec"), pek.__dict__); sys.modules["lvmdap.pek_tools"] = pek
    for name in ("component_scan", "multicomp_continuum"):
        spec = importlib.util.spec_from_file_location(f"lvmdap.{name}", os.path.join(ref, "lvmdap", f"{name}.py"))
        mod = importlib.util.module_from_spec(spec); sys.modules[f"lvmdap.{name}"] = mod; spec.loader.exec_module(mod)


def main(argv):
    ref = argv[0]
    o = {"--stellar-z": "0.0009375640589717304", "--gas-z": "same", "--cloud": "none", "--stage1": "1"}
    rest = []
    it = iter(argv[3:])
    for k in it:
        v = next(it)
        if k in ("--stellar-z", "--gas-z", "--cloud", "--scan-half", "--sn-cut", "--peak-nsigma", "--mask-nsigma",
                 "--sigma-int", "--stage1"):
            o[k] = v
        else:
            rest += [k, v]
    load_modules(ref)
    from lvmdap.multicomp_continuum import MASK_DEFAULTS
    L, buf, g, outdir = tp.run(argv[:3] + rest)
    args = L["args"]
    args.redshift = [float(o["--stellar-z"])]
    gz = o["--gas-z"]
    if gz != "none":
        args.gas_prior_redshift = float(o["--stellar-z"] if gz == "same" else gz)
    names = {"--scan-half": "multicomp_scan_half_range_kms", "--sn-cut": "multicomp_scan_sn_cut",
             "--peak-nsigma": "multicomp_peak_nsigma", "--mask-nsigma": "multicomp_mask_nsigma",
             "--sigma-int": "multicomp_sigma_int_kms"}
    mask_settings = {k: float(o.get(opt, MASK_DEFAULTS[k])) for opt, k in names.items()}
    cloud_windows = None
    if o["--cloud"] != "none":   # dap.py _cloud_scan_windows, unchanged
        src_, lo, hi, half = o["--cloud"].split(":")
        args.gas_prior_source, args.gas_map_velocity_half_range_kms = src_, float(half)
        args.gas_prior_secondary_min_kms, args.gas_prior_secondary_max_kms = float(lo), float(hi)
        dsrc = open(os.path.join(ref, "lvmdap", "_cmdline", "dap.py")).read()
        seg = [ast.get_source_segment(dsrc, n) for n in ast.parse(dsrc).body
               if isinstance(n, ast.FunctionDef) and n.name == "_cloud_scan_windows"][0]
        ns = dict(np=np); exec(compile(seg, "ref:_cloud_scan_windows", "exec"), ns)
        cloud_windows = ns["_cloud_scan_windows"](args)
    stage1 = o["--stage1"] == "1"
    lines = open(os.path.join(ref, "lvmdap", "_cmdline", "dap.py")).read().splitlines()
    block = textwrap.dedent("\n".join(lines[519:548]))   # dap.py lines 520-548
    from astropy.io import fits
    hdr_0 = fits.getheader(args.lvm_file, 0)
    loc = dict(L, hdr_0=hdr_0, multicomp_enabled=True, mask_settings=mask_settings, cloud_windows=cloud_windows,
               stage1=stage1, perf_counter=perf_counter, stage_times=defaultdict(float))
    buf2 = io.StringIO()
    with contextlib.redirect_stdout(buf2), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(block, "dap.py:520-548", "exec"), g, loc)
    os.makedirs(outdir, exist_ok=True)
    arrays = {}
    def put(name, a):
        a = np.asarray(a)
        if a.dtype == bool:
            a = a.astype(np.uint8)
        open(os.path.join(outdir, f"{name}.bin"), "wb").write(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
        arrays[name] = {"dtype": a.dtype.name, "shape": list(a.shape)}
    put("lsf_mean", loc["lsf_mean"])
    put("multicomp_masks", loc["multicomp_masks"]); put("reference_mask", loc["reference_mask"])
    put("multicomp_velocities", loc["multicomp_velocities"])
    if stage1:
        put("multicomp_kinds", loc["multicomp_kinds"]); put("multicomp_scores", loc["multicomp_scores"])
    t = loc["tab_PT"]
    for c in ["ncomp_scan"] + [f"vcomp_scan_{j+1}" for j in range(loc["multicomp_velocities"].shape[1])]:
        put("pt_" + c, t[c])
    a = loc["args"]
    meta = {"arrays": arrays,
            "header": {"bad_pixels_dtype": np.asarray(L["bad_pixels"]).dtype.name, "LVMCUBE": bool(hdr_0.get("LVMCUBE", False)),
                       "ge1": a.multicomp_n_fibers_ge1, "ge2": a.multicomp_n_fibers_ge2,
                       "units": [str(t[f"vcomp_scan_{j+1}"].unit) for j in range(3)],
                       "pt_colnames": t.colnames, "cloud_windows": cloud_windows},
            "log": buf2.getvalue().split("\n")}
    json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
