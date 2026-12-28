"""Matplotlib side of check_plot_spec_simple.py (run with -I in a read-only environment that has matplotlib and astropy).

Extracts plot_spec_simple, plot_spectra_simple, read_rsp and header_columns_space from the pinned dap_tools.py and
loads cmaps_CLC.py (no lvmdap import). Axes.fill_between is wrapped to record its arguments. Prints JSON per case:
the figure (output, savefig kwargs, size, gridspec, panel slots, limits, ax0/ax1 lines, spans, fill_between call,
legend, texts, labels, x-axis visibility, ax2 axis state, y scale) or the error.
Usage: plot_capture_simple.py REF CASES_JSON
"""
import ast
import json
import re
import struct
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator
import numpy as np
from astropy.io import ascii, fits
from astropy.table import Table


def bits(a):
    return [f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}" for v in np.asarray(a, float).ravel()]


def lines_of(ax):
    return [{"x": bits(l.get_xdata()), "y": bits(l.get_ydata()), "rgba": bits(mcolors.to_rgba(l.get_color())),
             "lw": bits([l.get_linewidth()])[0], "alpha": None if l.get_alpha() is None else bits([l.get_alpha()])[0],
             "ls": l.get_linestyle(), "label": l.get_label()} for l in ax.get_lines()]


def texts_of(ax):
    return [[bits(t.get_position()), t.get_text(), bits([t.get_fontsize()])[0], bits(mcolors.to_rgba(t.get_color()))] for t in ax.texts]


def main():
    ref, cases = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
    g = {"np": np, "plt": plt, "fits": fits, "ascii": ascii, "Table": Table, "re": re, "Counter": Counter, "MultipleLocator": MultipleLocator}
    cm = {}
    exec(compile((Path(ref) / "lvmdap/cmaps_CLC.py").read_text(), "cmaps_CLC.py", "exec"), cm)
    g["vel_map_CLC"] = cm["vel_map_CLC"]
    tree = ast.parse((Path(ref) / "lvmdap/dap_tools.py").read_text())
    names = {"plot_spec_simple", "plot_spectra_simple", "read_rsp", "header_columns_space"}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[]),
                 "dap_tools.py", "exec"), g)
    saved, gspecs, fills = [], [], []
    Figure.savefig = lambda self, fn, *a, **k: saved.append((self, str(fn), k))
    orig_gs = Figure.add_gridspec
    def add_gridspec(self, *a, **k):
        gspecs.append(k); return orig_gs(self, *a, **k)
    Figure.add_gridspec = add_gridspec
    orig_fb = Axes.fill_between
    def fill_between(self, x, y1, y2=0, **k):
        fills.append([bits(x), bits(y1), bits(y2), bits(mcolors.to_rgba(k.get("color"))), bits([k.get("alpha")])[0], sorted(k)])
        return orig_fb(self, x, y1, y2, **k)
    Axes.fill_between = fill_between
    res = []
    for c in cases:
        saved.clear(); gspecs.clear(); fills.clear()
        try:
            g[c["fn"]](**c["kw"])
        except Exception as ex:
            res.append({"err": f"{type(ex).__name__}: {ex}"}); plt.close("all"); continue
        r = {}
        if saved:
            fig, fn, skw = saved[0]
            ax0, ax1, ax2 = fig.axes
            leg = ax0.get_legend()
            r["fig"] = {
                "path": fn, "skw": {k: str(v) for k, v in skw.items()}, "nsaved": len(saved), "size": bits(fig.get_size_inches()),
                "gridspec": {k: str(v) for k, v in gspecs[0].items()},
                "slots": [[a.get_subplotspec().rowspan.start, a.get_subplotspec().rowspan.stop, a.get_subplotspec().colspan.start,
                           a.get_subplotspec().colspan.stop] for a in (ax0, ax1, ax2)],
                "shared": ax1.get_shared_x_axes().joined(ax0, ax1), "ax2_on": ax2.axison,
                "xlim0": bits(ax0.get_xlim()), "xlim1": bits(ax1.get_xlim()), "ylim0": bits(ax0.get_ylim()), "ylim1": bits(ax1.get_ylim()),
                "lines0": lines_of(ax0), "lines1": lines_of(ax1),
                "spans0": [[bits([p.get_x(), p.get_x() + p.get_width()]), bits(p.get_facecolor()), p.get_zorder()] for p in ax0.patches],
                "fills": fills[:], "minor": bits([ax0.xaxis.get_minor_locator()._edge.step])[0] if isinstance(ax0.xaxis.get_minor_locator(), MultipleLocator) else None,
                "xvis0": ax0.xaxis.get_visible(),
                "legend": None if leg is None else {"texts": [t.get_text() for t in leg.get_texts()], "loc": list(leg._loc),
                                                    "frameon": leg.get_frame_on(), "handlelength": leg.handlelength, "ncols": leg._ncols,
                                                    "columnspacing": leg.columnspacing, "size": leg.get_texts()[0].get_fontsize()},
                "texts0": texts_of(ax0), "texts1": texts_of(ax1), "texts2": texts_of(ax2),
                "ylabel0": [ax0.get_ylabel(), ax0.yaxis.label.get_fontsize()], "ylabel1": [ax1.get_ylabel(), ax1.yaxis.label.get_fontsize()],
                "xlabel1": [ax1.get_xlabel(), ax1.xaxis.label.get_fontsize()], "yscale": ax0.get_yscale(),
                "lw_default": matplotlib.rcParams["lines.linewidth"], "fs_default": matplotlib.rcParams["font.size"]}
        res.append(r)
        plt.close("all")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
