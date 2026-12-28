"""Matplotlib side of check_plot_stellar_ccf.py (run with -I in a read-only environment that has matplotlib).

Runs the pinned dap_core._plot_stellar_ccf (AST extraction) for each case and prints, as JSON, what the figure holds:
size, width ratios, per axes the axvspan rectangles (x0 and width, as stored), every line (x/y float64 bits, RGBA, linewidth, linestyle,
marker, label), labels, title text and size, legend texts and size; and the savefig path/dpi (nothing is written).
Usage: plot_capture_ccf.py REF CASES_JSON
"""
import ast
import json
import os
import struct
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np


def bits(a):
    return [f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}" for v in np.asarray(a, float).ravel()]


def unbits(s):
    return [struct.unpack('=d', struct.pack('=Q', int(x, 16)))[0] for x in s.split(",")] if s else []


def ccf_dict(c):
    r = {k: unbits(c[k])[0] for k in ("ccf_vel", "e_ccf_vel", "ccf_disp", "e_ccf_disp", "ccf_peak")}
    cv = c["curve"]
    if cv == "nan":
        r["_curve"] = float("nan")
    elif cv != "absent":
        d = {"velocity": np.array(unbits(cv["velocity"])), "z_centre": unbits(cv["z_centre"])[0],
             "search_kms": tuple(unbits(cv["search_kms"])), "centre": unbits(cv["centre"])[0], "width": unbits(cv["width"])[0]}
        if cv["ccf"] is not None:
            d["ccf"] = np.array(unbits(cv["ccf"]))
        if cv["cal"] is not None:
            d["calibration_sigma"] = unbits(cv["cal"][0])
            d["calibration_width"] = unbits(cv["cal"][1])
        r["_curve"] = d
    return r


def main():
    ref, cases = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
    src = (Path(ref) / "lvmdap/dap_core.py").read_text()
    body = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_plot_stellar_ccf"]
    g = {"np": np, "os": os, "__c__": 299792.458}
    exec(compile(ast.Module(body=body, type_ignores=[]), "dap_core.py", "exec"), g)
    seen = {}
    orig_tl, orig_save = Figure.tight_layout, Figure.savefig
    Figure.tight_layout = lambda self, *a, **k: (seen.__setitem__("fig", self), orig_tl(self, *a, **k))[1]
    Figure.savefig = lambda self, path, **k: seen.__setitem__("save", (str(path), k.get("dpi")))
    plt.show = lambda *a, **k: None
    lw_default = float(matplotlib.rcParams["lines.linewidth"])
    res = []
    for c in cases:
        seen.clear()
        args = types.SimpleNamespace(label=c["label"], output_path=c["output_path"])
        try:
            g["_plot_stellar_ccf"](ccf_dict(c), unbits(c["fit3d_z"])[0], args, 3, kind=c["kind"], show=c["show"])
        except Exception as ex:
            res.append({"err": f"{type(ex).__name__}: {ex}"}); continue
        if "fig" not in seen:
            res.append({"none": True}); continue
        fig = seen["fig"]
        axes = []
        for ax in fig.axes:
            a = {"spans": [], "lines": [], "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(), "title": ax.get_title(),
                 "title_size": ax.title.get_fontsize()}
            for p in ax.patches:
                x0 = p.get_x(); a["spans"].append({"x": bits([x0, p.get_width()]), "rgba": bits(p.get_facecolor()),
                                                   "label": p.get_label()})
            for ln in ax.get_lines():
                a["lines"].append({"x": bits(ln.get_xdata()), "y": bits(ln.get_ydata()), "rgba": bits(mcolors.to_rgba(ln.get_color())),
                                   "lw": bits([ln.get_linewidth()])[0], "ls": ln.get_linestyle(), "marker": str(ln.get_marker()),
                                   "label": ln.get_label()})
            leg = ax.get_legend()
            a["legend"] = None if leg is None else {"texts": [t.get_text() for t in leg.get_texts()],
                                                     "size": leg.get_texts()[0].get_fontsize() if leg.get_texts() else None}
            axes.append(a)
        gs = fig.axes[0].get_subplotspec().get_gridspec()
        res.append({"fig": {"size": list(map(float, fig.get_size_inches())), "ratios": list(map(float, gs.get_width_ratios())),
                            "axes": axes, "save": seen.get("save"), "lw_default": lw_default}})
        plt.close("all")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
