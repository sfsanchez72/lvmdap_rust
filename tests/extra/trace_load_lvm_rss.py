"""Run the pinned Python `load_LVM_rss` on a FITS file and write the replay format used by lvmdap-trace.

usage: python -I trace_load_lvm_rss.py [--in-rss|--old] REF FITS OUTDIR [--m2a X] [--flux-scale X] [--ny LO:HI] [--nx LO:HI]
                                        [--sky-hack 0|1] [--get-lsf 0|1] [--get-mask 0|1]
The function source is taken unchanged from REF/lvmdap/dap_tools.py (load_LVM_rss and sky_hack_f) and
executed with the module's own imports for those names. Test tooling only.
"""
import ast
import contextlib
import io
import json
import os
import sys

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter


def extract(path, names):
    src = open(path).read()
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            out[node.name] = ast.get_source_segment(src, node)
    missing = set(names) - set(out)
    if missing:
        raise SystemExit(f"missing in reference: {missing}")
    return out


def main(argv):
    func = "load_LVM_rss"
    if argv[0] == "--in-rss":
        func, argv = "load_in_rss", argv[1:]
    elif argv[0] == "--old":
        func, argv = "load_LVM_rss_old", argv[1:]
    ref, fits_path, outdir = argv[:3]
    nhdu = 0
    opts = dict(m2a=1, flux_scale=1e16, ny_range=None, nx_range=None, sky_hack=True, get_lsf=False, get_mask=False)
    it = iter(argv[3:])
    for k in it:
        v = next(it)
        if k == "--m2a":
            opts["m2a"] = float(v)
        elif k == "--flux-scale":
            opts["flux_scale"] = float(v)
        elif k in ("--ny", "--nx"):
            lo, hi = v.split(":")
            opts["ny_range" if k == "--ny" else "nx_range"] = [int(lo), int(hi)]
        elif k == "--sky-hack":
            opts["sky_hack"] = v == "1"
        elif k == "--get-lsf":
            opts["get_lsf"] = v == "1"
        elif k == "--get-mask":
            opts["get_mask"] = v == "1"
        elif k == "--nhdu":
            nhdu = int(v)
        else:
            raise SystemExit(f"unknown option {k}")
    # The production call passes m2a=1 (int); keep an int when the value is integral, as Python would.
    if float(opts["m2a"]).is_integer():
        opts["m2a"] = int(opts["m2a"])
    srcs = extract(os.path.join(ref, "lvmdap", "dap_tools.py"), ["load_LVM_rss", "sky_hack_f", "load_in_rss", "load_LVM_rss_old"])
    scope = dict(np=np, fits=fits, median_filter=median_filter)
    for name in ("sky_hack_f", "load_LVM_rss", "load_in_rss", "load_LVM_rss_old"):
        exec(compile(srcs[name], f"dap_tools.py:{name}", "exec"), scope)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if func == "load_in_rss":
            opts.pop("sky_hack")
            res = scope["load_in_rss"](fits_path, nHDU=nhdu, **opts)
        elif func == "load_LVM_rss_old":
            opts.pop("get_lsf"), opts.pop("get_mask")
            res = scope["load_LVM_rss_old"](fits_path, **opts)
            opts.update(get_lsf=False, get_mask=False)
        else:
            res = scope["load_LVM_rss"](fits_path, **opts)
    wl, flux, eflux, hdr, hdr0 = res[:5]
    extra = list(res[5:])
    lsf = extra.pop(0) if opts["get_lsf"] else None
    mask = extra.pop(0) if opts["get_mask"] else None
    os.makedirs(outdir, exist_ok=True)
    arrays = {}
    for name, a in (("wl", wl), ("flux", flux), ("eflux", eflux), ("lsf", lsf), ("mask", mask)):
        if a is None:
            continue
        a = np.asarray(a)
        le = a.astype(a.dtype.newbyteorder("<"), copy=False)
        open(os.path.join(outdir, f"{name}.bin"), "wb").write(le.tobytes(order="C"))
        arrays[name] = {"dtype": a.dtype.name, "shape": list(a.shape)}
    meta = {"arrays": arrays,
            "header": {"CRVAL1": float(hdr["CRVAL1"]), "CDELT1": float(hdr["CDELT1"]), "NAXIS1": int(hdr["NAXIS1"]),
                       "NAXIS2": int(hdr["NAXIS2"]), "from_primary": "EXTNAME" not in hdr or hdr.get("EXTNAME") != "FLUX"},
            "log": buf.getvalue().splitlines(),
            "versions": {"numpy": np.__version__, "astropy": __import__("astropy").__version__}}
    json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
