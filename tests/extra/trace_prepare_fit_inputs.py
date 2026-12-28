"""Run reference load_input_data and then dap.py lines 423-509 verbatim; dump the outputs for replay comparison.

usage: trace_prepare_fit_inputs.py REF FITS OUTDIR --el-file F --el-long F --mask-file F|none --sky-file F|none
                                   [--sigma-gas X] [--max-span X] [--max-adj X] [--mask-to-val 0|1] [--sky-half X]
"""
import argparse, ast, contextlib, io, json, os, re, sys, textwrap, warnings
from copy import deepcopy as copy
import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack as tab_vstack
from astropy.wcs import WCS
from scipy.ndimage import median_filter


def extract(path, names):
    src = open(path).read()
    out = {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body
           if isinstance(n, ast.FunctionDef) and n.name in names}
    missing = set(names) - set(out)
    if missing:
        raise SystemExit(f"missing in reference: {missing}")
    return out


class _Mem:
    def report(self, *a, **k):
        pass


def main(argv):
    L, buf, g, outdir = run(argv)
    dump(L, buf, outdir)


def run(argv):
    """Execute load_input_data and dap.py 423-509 unchanged; return (locals, stdout buffer, globals, outdir)."""
    ref, fits_path, outdir = argv[:3]
    o = {"--sigma-gas": "0.8", "--max-span": "300", "--max-adj": "100", "--mask-to-val": "1", "--sky-half": None}
    it = iter(argv[3:])
    for k in it:
        o[k] = next(it)
    g = dict(np=np, fits=fits, Table=Table, WCS=WCS, os=os, re=re, warnings=warnings, argparse=argparse,
             median_filter=median_filter, copy=copy, tab_vstack=tab_vstack, _mem=_Mem())
    tools = extract(os.path.join(ref, "lvmdap", "dap_tools.py"),
                    ["load_LVM_rss", "sky_hack_f", "read_PT", "repair_masked_rss_spectra", "read_tab_EL",
                     "find_closest_indices", "find_closest_indices_different", "cluster_emission_lines"])
    core = extract(os.path.join(ref, "lvmdap", "dap_core.py"),
                   ["load_input_data", "str_to_bool", "load_general_wavelength_mask", "select_pm_strong_clusters"])
    for name, src in list(tools.items()) + list(core.items()):
        exec(compile(src, f"ref:{name}", "exec"), g)
    lines = open(os.path.join(ref, "lvmdap", "_cmdline", "dap.py")).read().splitlines()
    block = textwrap.dedent("\n".join(lines[422:509]))   # dap.py lines 423-509
    none = lambda v: None if v in (None, "none") else v
    args = argparse.Namespace(lvm_file=fits_path, in_cube=False, lvmsim=False, in_rss=False, remask=False,
                              sigma_gas=float(o["--sigma-gas"]), emission_lines_file=o["--el-file"],
                              emission_lines_file_long=o["--el-long"], mask_file=none(o["--mask-file"]),
                              emission_lines_file_sky=none(o["--sky-file"]),
                              max_cluster_span=int(o["--max-span"]), max_adjacent_distance=int(o["--max-adj"]))
    if o["--sky-half"] is not None:
        args.sky_mask_half_width = float(o["--sky-half"])
    mask_to_val = o["--mask-to-val"] == "1"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (wl__w, rss_flux_org, rss_eflux_org, hdr_flux_org, hdr_0, LSF_rss_org, tab_PT_org, LSF_mean,
         input_mask_org, bad_pixels_org) = g["load_input_data"](args, ny_range=None, nx_range=None, sky_hack=False,
                                                                mask_to_val=mask_to_val, flux_scale=1e16)
        loc = dict(args=args, wl__w=wl__w, rss_flux_org=rss_flux_org, rss_eflux_org=rss_eflux_org,
                   hdr_flux_org=hdr_flux_org, hdr_0=hdr_0, LSF_rss_org=LSF_rss_org, tab_PT_org=tab_PT_org,
                   LSF_mean=LSF_mean, input_mask_org=input_mask_org, bad_pixels_org=bad_pixels_org,
                   mask_to_val=mask_to_val)
        exec(compile(block, "dap.py:423-509", "exec"), g, loc)
    return loc, buf, g, outdir


def dump(L, buf, outdir):
    os.makedirs(outdir, exist_ok=True)
    arrays = {}
    def put(name, a):
        a = np.asarray(a)
        if a.dtype == bool:
            a = a.astype(np.uint8)
        le = a.astype(a.dtype.newbyteorder("<"), copy=False)
        open(os.path.join(outdir, f"{name}.bin"), "wb").write(le.tobytes(order="C"))
        arrays[name] = {"dtype": a.dtype.name, "shape": list(a.shape)}
    for k in ("rss_flux", "rss_eflux", "LSF_rss", "input_mask", "bad_pixels", "general_wave_mask"):
        put(k, L[k])
    for k in ("ra", "dec", "mask", "fiberid", "exposure"):
        put("pt_" + k, L["tab_PT"][k])
    te = L["tab_el"]
    put("el_wl", te["wl"]); put("el_blended", te["blended"]); put("el_lsf", te["lsf"])
    put("el_cluster_id", L["el_cluster_id"]); put("strong_wl", L["tab_el_strong"]["wl"])
    def flat(clusters, prefix):
        put(prefix + "_sizes", np.array([len(c) for c in clusters], dtype=np.int64))
        cat = tab_vstack(clusters) if clusters else Table()
        for col in ("wl", "blended", "lsf"):
            if col in cat.colnames:
                put(f"{prefix}_{col}", cat[col])
        return [str(x) for x in cat["id"]] if len(cat) else []
    ids_cl = flat(L["el_clusters"], "cl"); ids_pm = flat(L["pm_strong_clusters"], "pm")
    put("integrated_wl", L["integrated_lines"]["wl"])
    meta = {"arrays": arrays,
            "header": {"NAXIS2": int(L["hdr_flux"]["NAXIS2"]), "pt_id_dtype": np.asarray(L["tab_PT"]["id"]).dtype.str,
                       "el_colnames": te.colnames, "el_id_dtype": np.asarray(te["id"]).dtype.str},
            "log": buf.getvalue().splitlines() + ["pt " + str(x) for x in L["tab_PT"]["id"]]
                   + ["el " + str(x) for x in te["id"]] + ["strong " + str(x) for x in L["tab_el_strong"]["id"]]
                   + ["cl " + x for x in ids_cl] + ["pm " + x for x in ids_pm]}
    json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
