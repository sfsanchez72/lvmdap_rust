"""Matplotlib side of check_plot_rss_diagnostics.py (run with -I in a read-only environment that has matplotlib).

Runs the pinned dap_core.plot_first_last_rss_diagnostics (AST extraction) per case on arrays saved as .npy, records
each figure at savefig (nothing is written) and prints JSON: per figure the path, size, every line (x/y float64
bits, RGBA, linewidth, alpha, label), axis labels, title, legend fontsize and ncol; plus the returned list, or the
error.
Usage: plot_capture_diag.py REF CASES_JSON
"""
import ast
import json
import os
import struct
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
import numpy as np


def bits(a):
    return [f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}" for v in np.asarray(a, float).ravel()]


def main():
    ref, cases = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
    src = (Path(ref) / "lvmdap/dap_core.py").read_text()
    body = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "plot_first_last_rss_diagnostics"]
    g = {"np": np, "os": os}
    exec(compile(ast.Module(body=body, type_ignores=[]), "dap_core.py", "exec"), g)
    figs = []

    def savefig(self, path, *a, **k):
        ax = self.axes[0]
        leg = ax.get_legend()
        figs.append({"path": str(path), "size": list(map(float, self.get_size_inches())),
                     "lines": [{"x": bits(l.get_xdata()), "y": bits(l.get_ydata()), "rgba": bits(mcolors.to_rgba(l.get_color())),
                                "lw": bits([l.get_linewidth()])[0], "alpha": None if l.get_alpha() is None else bits([l.get_alpha()])[0],
                                "label": l.get_label()} for l in ax.get_lines()],
                     "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(), "title": ax.get_title(),
                     "legend": None if leg is None else {"size": leg.get_texts()[0].get_fontsize(), "ncol": leg._ncols}})
    Figure.savefig = savefig
    res = []
    for c in cases:
        figs.clear()
        ld = lambda k: None if c.get(k) is None else np.load(c[k])
        try:
            saved = g["plot_first_last_rss_diagnostics"](ld("wl"), ld("flux"), ld("err"), ld("bad"), ld("planes"), ld("pek"),
                                                          c["output_path"], c["label"], fig_type=c["fig_type"], best_model=ld("best"))
            res.append({"saved": saved, "figs": list(figs)})
        except Exception as ex:
            res.append({"err": f"{type(ex).__name__}: {ex}"})
    print(json.dumps(res))


if __name__ == "__main__":
    main()
