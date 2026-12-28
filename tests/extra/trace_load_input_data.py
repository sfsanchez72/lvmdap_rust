"""Run the reference load_input_data (LVM-frame branch) and dump its outputs for replay comparison.

usage: trace_load_input_data.py REF FITS OUTDIR [--ny LO:HI] [--nx LO:HI] [--sky-hack 0|1] [--mask-to-val 0|1]
                                [--flux-scale X] [--sigma-gas X]
The functions are extracted from the pinned reference with ast and executed unchanged.
"""
import argparse, ast, contextlib, io, json, os, sys, warnings
import numpy as np
from astropy.io import fits
from astropy.table import Table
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


def main(argv):
    ref, fits_path, outdir = argv[:3]
    o = dict(ny=None, nx=None, sky_hack=False, mask_to_val=True, flux_scale=1e16, sigma_gas=1.0)
    it = iter(argv[3:])
    for k in it:
        v = next(it)
        if k in ("--ny", "--nx"):
            o[k[2:]] = [int(x) for x in v.split(":")]
        elif k == "--sky-hack": o["sky_hack"] = v == "1"
        elif k == "--mask-to-val": o["mask_to_val"] = v == "1"
        elif k == "--flux-scale": o["flux_scale"] = float(v)
        elif k == "--sigma-gas": o["sigma_gas"] = float(v)
        else: raise SystemExit(f"unknown option {k}")
    tools = extract(os.path.join(ref, "lvmdap", "dap_tools.py"),
                    ["load_LVM_rss", "sky_hack_f", "read_PT", "repair_masked_rss_spectra"])
    core = extract(os.path.join(ref, "lvmdap", "dap_core.py"), ["load_input_data", "str_to_bool"])
    scope = dict(np=np, fits=fits, Table=Table, WCS=WCS, os=os, warnings=warnings, argparse=argparse,
                 median_filter=median_filter)
    for name, src in list(tools.items()) + list(core.items()):
        exec(compile(src, f"ref:{name}", "exec"), scope)
    args = argparse.Namespace(lvm_file=fits_path, in_cube=False, lvmsim=False, in_rss=False, remask=False,
                              sigma_gas=o["sigma_gas"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = scope["load_input_data"](args, ny_range=o["ny"], nx_range=o["nx"], sky_hack=o["sky_hack"],
                                       mask_to_val=o["mask_to_val"], flux_scale=o["flux_scale"])
    wl, flux, eflux, hdr, hdr0, lsf, tab, lsf_mean, input_mask, bad = res
    os.makedirs(outdir, exist_ok=True)
    arrays = {}
    items = [("wl", wl), ("flux", flux), ("eflux", eflux), ("lsf", lsf), ("lsf_mean", lsf_mean),
             ("input_mask", input_mask), ("bad_pixels", np.asarray(bad).astype(np.uint8))]
    items += [("pt_" + k, np.asarray(tab[k]).astype(np.uint8) if k == "mask" else np.asarray(tab[k]))
              for k in ("ra", "dec", "mask", "fiberid", "exposure")]
    for name, a in items:
        a = np.asarray(a)
        le = a.astype(a.dtype.newbyteorder("<"), copy=False)
        open(os.path.join(outdir, f"{name}.bin"), "wb").write(le.tobytes(order="C"))
        arrays[name] = {"dtype": a.dtype.name, "shape": list(a.shape)}
    meta = {"arrays": arrays,
            "header": {"CRVAL1": float(hdr["CRVAL1"]), "CDELT1": float(hdr["CDELT1"]), "NAXIS1": int(hdr["NAXIS1"]),
                       "NAXIS2": int(hdr["NAXIS2"]), "bad_dtype": np.asarray(bad).dtype.name,
                       "pt_colnames": tab.colnames, "pt_id_dtype": np.asarray(tab["id"]).dtype.str,
                       "pt_mask_dtype": np.asarray(tab["mask"]).dtype.name},
            "log": buf.getvalue().splitlines() + ["id " + str(x) for x in tab["id"]]}
    json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
