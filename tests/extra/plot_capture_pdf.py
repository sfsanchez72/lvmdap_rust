"""Matplotlib side of check_plot_pdf.py (run with -I in a read-only environment that has matplotlib).

Extracts PDF_plot, PDF_plot_cl and get_den_levels from the pinned dap_tools.py (AST, no lvmdap import). It runs
every case on a float32 ImageHDU cube with real matplotlib Axes and records each call: imshow (image bits,
extent, cmap, origin, aspect), contour/contourf (Z and levels bits, colors, alpha, label), axis labels, and the final
state of every Axes (limits, lines, axis on/off). The original methods still run, so matplotlib's
own argument errors are kept. It prints JSON per case.
Usage: plot_capture_pdf.py REF CASES_NPZ
"""
import ast
import json
import struct
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
from astropy.io import fits
from astropy.table import Table


def bits(a):
    return [f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}" for v in np.asarray(a, float).ravel()]


def col(c):
    if isinstance(c, str):
        return ["name", c]
    return ["rgba", bits(c)]


def main():
    ref, npz = sys.argv[1], np.load(sys.argv[2], allow_pickle=True)
    tree = ast.parse((Path(ref) / "lvmdap/dap_tools.py").read_text())
    names = {"PDF_plot", "PDF_plot_cl", "get_den_levels"}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(body) == 3
    g = {"np": np, "mpl": mpl, "plt": plt, "make_axes_locatable": make_axes_locatable}
    exec(compile(ast.Module(body=body, type_ignores=[]), "dap_tools.py", "exec"), g)
    calls = []
    orig = {k: getattr(Axes, k) for k in ("imshow", "contour", "contourf", "set_xlabel", "set_ylabel")}

    def wrap(k):
        def f(self, *a, **kw):
            main_ax = getattr(self, "_rec_main", False)
            if k == "imshow":
                calls.append({"k": k, "img": bits(a[0]), "shape": list(np.shape(a[0])), "extent": bits(kw["extent"]), "cmap": kw["cmap"],
                              "origin": kw["origin"], "aspect": kw["aspect"]})
            elif k in ("contour", "contourf"):
                calls.append({"k": k, "z": bits(a[0]), "levels": bits(a[1]), "color": col(kw["colors"]), "origin": kw["origin"],
                              "extent": bits(kw["extent"]), "alpha": kw.get("alpha"), "label": kw.get("label")})
            elif k in ("set_xlabel", "set_ylabel"):
                calls.append({"k": k, "v": a[0], "main": main_ax})
            return orig[k](self, *a, **kw)
        return f
    for k in orig:
        setattr(Axes, k, wrap(k))
    res = []
    for c in json.loads(str(npz["cases"])):
        calls.clear()
        data = npz[c["data"]].astype(np.float32)
        hdu = fits.ImageHDU(data)
        for key in ("CRVAL1", "CDELT1", "CRVAL2", "CDELT2"):
            hdu.header[key] = c[key]
        fig, ax = plt.subplots()
        ax._rec_main = True
        try:
            with np.errstate(all="ignore"):
                if c["fn"] == "PDF_plot":
                    tab = Table({"id_fib": npz[c["id_fib"]], "COEFF": npz[c["coeff"]]})
                    r = g["PDF_plot"](ax=ax, hdu_now=hdu, xlabel=c["xlabel"], ylabel=c["ylabel"], n_fib=c["n_fib"], tab_coeffs=tab,
                                      color_PDF=c["color"], pXhist=c["px"], pYhist=c["py"])
                    out = {"ret": bits(r), "ret_dtype": str(np.asarray(r).dtype)}
                else:
                    r = g["PDF_plot_cl"](ax=ax, hdu_now=hdu, xlabel=c["xlabel"], ylabel=c["ylabel"], n_fibs=c["n_fibs"], cmap=c["cmap"], c_cut=c["c_cut"])
                    out = {"ret": None}
            out["calls"] = list(calls)
            # final state: limits of every Axes, the marginal panels' lines and axis switch
            out["axes"] = [{"main": a is ax, "xlim": bits(a.get_xlim()), "ylim": bits(a.get_ylim()), "on": a.axison,
                            "lines": [[bits(l.get_xdata()), bits(l.get_ydata()), l.get_color()] for l in a.get_lines()]} for a in fig.axes]
        except Exception as ex:
            out = {"err": f"{type(ex).__name__}: {ex}", "calls": list(calls)}
        plt.close("all")
        res.append(out)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
