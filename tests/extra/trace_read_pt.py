"""Run the pinned Python read_PT; write the replay format (ids go in the 'log' list). Test tooling only.
usage: trace_read_pt.py REF FITS OUTDIR [--agcam PATH] [--nobad 0|1] [--ny LO:HI]"""
import ast, json, os, sys
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

ref, path, out = sys.argv[1:4]
agcam, nobad, ny = "none", False, None
it = iter(sys.argv[4:])
for k in it:
    v = next(it)
    if k == "--agcam": agcam = v
    elif k == "--nobad": nobad = v == "1"
    elif k == "--ny": ny = [int(x) for x in v.split(":")]
src = open(os.path.join(ref, "lvmdap", "dap_tools.py")).read()
node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "read_PT")
scope = dict(np=np, fits=fits, Table=Table, WCS=WCS, os=os)
exec(compile(ast.get_source_segment(src, node), "dap_tools.py:read_PT", "exec"), scope)
t = scope["read_PT"](path, agcam, nobad=nobad, ny_range=ny)
os.makedirs(out, exist_ok=True)
arrays = {}
for k, conv in (("ra", None), ("dec", None), ("mask", np.uint8), ("fiberid", None), ("exposure", None)):
    a = np.asarray(t[k])
    if conv is not None:
        assert a.dtype == bool, a.dtype
        a = a.astype(conv)
    a = a.astype(a.dtype.newbyteorder("<"))
    a.tofile(os.path.join(out, k + ".bin"))
    arrays[k] = {"dtype": a.dtype.name, "shape": list(a.shape)}
json.dump({"arrays": arrays, "header": {"colnames": t.colnames, "id_dtype": np.asarray(t["id"]).dtype.str,
           "mask_dtype": np.asarray(t["mask"]).dtype.name}, "log": [str(x) for x in t["id"]]},
          open(os.path.join(out, "meta.json"), "w"), indent=1)
