"""Matplotlib side of the kuva figure parity tests (run with -I in a read-only environment that has matplotlib and
seaborn; the pinned py312 environment has neither).

Loads the requested function from the pinned LVM-DAP 2.1.6 source by AST extraction (no lvmdap import), runs every
case on an Agg axes, and prints what the axes holds as JSON: title, every line (x/y float64 bits, RGBA colour, alpha,
linewidth, label), the legend (present, loc code, frameon) and the limits set explicitly by the routine.
Usage: plot_capture_mpl.py REF CASES_JSON
"""
import ast
import json
import struct
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


def load(ref, rel, names):
    src = (Path(ref) / rel).read_text()
    tree = ast.parse(src)
    body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    g = {"np": np, "plt": plt, "sys": sys}
    exec(compile(ast.Module(body=body, type_ignores=[]), rel, "exec"), g)
    return g


def bits(a):
    return [f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}" for v in np.asarray(a, float).ravel()]


def describe(ax, xlim_set, ylim_set):
    out = {"title": ax.get_title(), "lines": []}
    for ln in ax.get_lines():
        out["lines"].append({"x": bits(ln.get_xdata()), "y": bits(ln.get_ydata()),
                             "rgba": bits(mcolors.to_rgba(ln.get_color())),
                             "alpha": None if ln.get_alpha() is None else bits([ln.get_alpha()])[0],
                             "lw": bits([ln.get_linewidth()])[0], "label": ln.get_label()})
    leg = ax.get_legend()
    out["legend"] = None if leg is None else {"loc": leg._loc, "frameon": leg.get_frame_on()}
    out["xlim"] = bits(ax.get_xlim()) if xlim_set else None
    out["ylim"] = bits(ax.get_ylim()) if ylim_set else None
    return out


def main():
    ref, cases = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
    g = load(ref, "lvmdap/pyFIT3D/common/io.py", {"plot_spectra_ax"})
    import seaborn  # noqa: F401  (the routine looks it up in sys.modules)
    res = []
    for c in cases:
        fig, ax = plt.subplots()
        kw = {k: (tuple(v) if k in ("xlim", "ylim") and v is not None else v) for k, v in c["kw"].items()}
        try:
            g["plot_spectra_ax"](ax, [np.asarray(w) for w in c["waves"]], [np.asarray(f) for f in c["specs"]], **kw)
            res.append({"ok": describe(ax, kw.get("xlim") is not None, kw.get("ylim") is not None)})
        except Exception as ex:
            res.append({"err": f"{type(ex).__name__}: {ex}"})
        plt.close(fig)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
