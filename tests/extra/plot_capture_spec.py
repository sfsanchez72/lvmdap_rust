"""Matplotlib side of check_plot_spec.py (run with -I in a read-only environment that has matplotlib and astropy).

Extracts plot_spec, plot_spectra, plot_spec_no_sc (cases with "fn"), read_rsp, header_columns_space and read_tab_EL from the pinned dap_tools.py and loads
cmaps_CLC.py (AST / file exec, no lvmdap import). Per case it runs plot_spec, records add_gridspec arguments and
savefig (nothing is written) and prints JSON: the figure (output, savefig kwargs, size, gridspec, both panels' limits,
lines (x/y bits, RGBA, lw, alpha, linestyle, label), ax1 spans, the ax0 minor locator step, legend (texts, loc,
frameon, handlelength, ncols, columnspacing, size), insets (bounds, limits, ytick labels, lines, texts, zoom
indicator edge colour), texts, labels with font sizes, y scale, shared x) or the error.
Usage: plot_capture_spec.py REF CASES_JSON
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
    g = {"np": np, "plt": plt, "fits": fits, "ascii": ascii, "Table": Table, "re": re, "Counter": Counter,
         "MultipleLocator": MultipleLocator}
    cm = {}
    exec(compile((Path(ref) / "lvmdap/cmaps_CLC.py").read_text(), "cmaps_CLC.py", "exec"), cm)
    g["vel_map_CLC"] = cm["vel_map_CLC"]
    tree = ast.parse((Path(ref) / "lvmdap/dap_tools.py").read_text())
    names = {"plot_spec", "plot_spectra", "plot_spec_no_sc", "read_rsp", "header_columns_space", "read_tab_EL"}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[]),
                 "dap_tools.py", "exec"), g)
    saved, gspecs = [], []
    Figure.savefig = lambda self, fn, *a, **k: saved.append((self, str(fn), k))
    orig_gs = Figure.add_gridspec
    def add_gridspec(self, *a, **k):
        gspecs.append(k); return orig_gs(self, *a, **k)
    Figure.add_gridspec = add_gridspec
    res = []
    for c in cases:
        saved.clear(); gspecs.clear()
        kw = dict(c["kw"])
        if "insets" in kw and kw["insets"] is not None:
            kw["insets"] = tuple(tuple(i) for i in kw["insets"])
        if c.get("tab_el"):
            kw["tab_el"] = g["read_tab_EL"](c["tab_el"])
        try:
            g[c.get("fn", "plot_spec")](**kw)
        except Exception as ex:
            res.append({"err": f"{type(ex).__name__}: {ex}"}); plt.close("all"); continue
        fig, fn, skw = saved[0]
        ax0, ax1 = fig.axes[0], fig.axes[1]
        leg = ax0.get_legend()
        insets = []
        for ai in ax0.child_axes:
            insets.append({"bounds": bits(ai.get_axes_locator()._bounds), "xlim": bits(ai.get_xlim()), "ylim": bits(ai.get_ylim()),
                           "yticklabels": [t.get_text() for t in ai.get_yticklabels()], "lines": lines_of(ai), "texts": texts_of(ai)})
        zooms = [ch for ch in ax0.get_children() if type(ch).__name__ == "InsetIndicator"]
        res.append({"fig": {
            "path": fn, "skw": {k: str(v) for k, v in skw.items()}, "nsaved": len(saved), "size": bits(fig.get_size_inches()),
            "gridspec": {k: str(v) for k, v in gspecs[0].items()}, "ngs": len(gspecs),
            "geom0": [ax0.get_subplotspec().rowspan.start, ax0.get_subplotspec().rowspan.stop],
            "geom1": [ax1.get_subplotspec().rowspan.start, ax1.get_subplotspec().rowspan.stop],
            "shared": ax1.get_shared_x_axes().joined(ax0, ax1),
            "xlim0": bits(ax0.get_xlim()), "ylim0": bits(ax0.get_ylim()), "xlim1": bits(ax1.get_xlim()), "ylim1": bits(ax1.get_ylim()),
            "lines0": lines_of(ax0), "lines1": lines_of(ax1),
            "spans1": [[bits([p.get_x(), p.get_x() + p.get_width()]), bits(p.get_facecolor()), p.get_zorder()] for p in ax1.patches],
            "minor": bits([ax0.xaxis.get_minor_locator()._edge.step])[0] if isinstance(ax0.xaxis.get_minor_locator(), MultipleLocator) else None,
            "legend": None if leg is None else {"texts": [t.get_text() for t in leg.get_texts()], "loc": list(leg._loc),
                                                "frameon": leg.get_frame_on(), "handlelength": leg.handlelength, "ncols": leg._ncols,
                                                "columnspacing": leg.columnspacing, "size": leg.get_texts()[0].get_fontsize() if leg.get_texts() else None},
            "insets": insets, "zooms": [bits(z.rectangle.get_edgecolor()) for z in zooms],
            "texts0": texts_of(ax0), "ylabel": [ax0.get_ylabel(), ax0.yaxis.label.get_fontsize()],
            "xlabel": [ax1.get_xlabel(), ax1.xaxis.label.get_fontsize()], "yscale": ax0.get_yscale(),
            "lw_default": matplotlib.rcParams["lines.linewidth"]}})
        plt.close("all")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
