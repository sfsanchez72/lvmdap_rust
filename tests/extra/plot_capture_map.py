"""Matplotlib side of check_plot_map_dap.py (run with -I in a read-only environment that has matplotlib).

Extracts map_plot_DAP, map_plot_DAP_rgb (cases with "rgb"), the scatter class and the _sky_map_aspect/_map_display_limits/_map_marker_diameter helpers
from the pinned dap_tools.py (AST, no lvmdap import), runs every case on a dict of masked columns, records the
scatter instance and savefig (nothing is written), and prints JSON per case: printed lines, and the figure (path,
size, aspect, offsets, array, face colours, size_data, norm vmin/vmax/gamma, cmap name, limits, labels, colorbar
label) or the error.
Usage: plot_capture_map.py REF CASES_JSON
"""
import ast
import contextlib
import io
import json
import struct
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import rcParams
import matplotlib.colors as mpl_colors
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np


def bits(a):
    return [f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}" for v in np.asarray(a, float).ravel()]


def main():
    ref, cases = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
    tree = ast.parse((Path(ref) / "lvmdap/dap_tools.py").read_text())
    names = {"map_plot_DAP", "map_plot_DAP_rgb", "scatter", "_sky_map_aspect", "_map_display_limits", "_map_marker_diameter"}
    body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    g = {"np": np, "plt": plt, "rc": rcParams, "mpl_colors": mpl_colors, "make_axes_locatable": make_axes_locatable}
    exec(compile(ast.Module(body=body, type_ignores=[]), "dap_tools.py", "exec"), g)
    made, saved = [], []
    base = g["scatter"]

    class Rec(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    g["scatter"] = Rec
    Figure.savefig = lambda self, fn, *a, **k: saved.append((self, str(fn)))
    res = []
    for c in cases:
        made.clear(); saved.clear()
        tab = {k: np.ma.masked_invalid(np.array([float.fromhex(v) for v in c["cols"][k]])) for k in c["cols"]}
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                kw = dict(c["kw"])
                for k in ("rgb_key", "rgb_scale", "titles"):
                    if k in kw: kw[k] = tuple(kw[k])
                g["map_plot_DAP_rgb" if c.get("rgb") else "map_plot_DAP"](tab, **kw)
        except Exception as ex:
            res.append({"err": f"{type(ex).__name__}: {ex}", "printed": out.getvalue().splitlines()}); plt.close("all"); continue
        r = {"printed": out.getvalue().splitlines()}
        if saved:
            fig, fn = saved[0]
            s = made[0]; sc = s.sc; ax = s.ax
            sc.update_scalarmappable()
            if c.get("rgb"):
                r["fig"] = {"path": fn, "nsaved": len(saved), "size": bits(fig.get_size_inches()), "aspect": str(ax.get_aspect()) if
                            ax.get_aspect() == "auto" else bits([ax.get_aspect()])[0], "offsets": bits(sc.get_offsets()),
                            "rgba": bits(sc.get_facecolors()), "size_data": bits([s.size_data])[0], "xlim": bits(ax.get_xlim()),
                            "ylim": bits(ax.get_ylim()), "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
                            "texts": [[bits(t.get_position()), t.get_text(), t.get_color(), bits([t.get_fontsize()])[0],
                                       t.get_transform() is ax.transAxes, t.get_va()] for t in ax.texts]}
                res.append(r); plt.close("all"); continue
            cax = [a for a in fig.axes if a is not ax][0]
            r["fig"] = {"path": fn, "nsaved": len(saved), "size": bits(fig.get_size_inches()), "aspect": bits([ax.get_aspect()])[0],
                        "offsets": bits(sc.get_offsets()), "array": bits(sc.get_array()), "rgba": bits(sc.get_facecolors()),
                        "size_data": bits([s.size_data])[0], "vmin": bits([sc.norm.vmin])[0], "vmax": bits([sc.norm.vmax])[0],
                        "gamma": bits([sc.norm.gamma])[0], "cmap": sc.get_cmap().name, "xlim": bits(ax.get_xlim()),
                        "ylim": bits(ax.get_ylim()), "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(), "cbar": cax.get_ylabel()}
        res.append(r)
        plt.close("all")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
