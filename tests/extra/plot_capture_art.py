"""Matplotlib side of check_plot_spec_art.py (run with -I in a read-only environment that has matplotlib and astropy).

Extracts plot_spec_art, plot_spec_art_hdu, plot_spec_art_working, gamma_scale, read_rsp, header_columns_space and read_tab_EL from the pinned dap_tools.py and loads
cmaps_CLC.py (no lvmdap import). `_hdu` cases build the HDUList in memory from a file with the requested dtype (the
dap.py average HDU is float32). Prints JSON per case: printed lines, return value, and the figure (output, savefig
kwargs, size, gridspec, ax2 ticks, limits, ax0 lines, spans, minor locator, legend, insets (bounds, limits, y label,
lines, texts with their box), texts, labels and font sizes, y scale) or the error.
Usage: plot_capture_art.py REF CASES_JSON
"""
import ast
import contextlib
import io
import json
import re
import struct
from collections import Counter
import sys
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
    out = []
    for t in ax.texts:
        b = t.get_bbox_patch()
        out.append([bits(t.get_position()), t.get_text(), bits([t.get_fontsize()])[0], bits(mcolors.to_rgba(t.get_color())),
                    None if b is None else [bits(b.get_facecolor()), bits(b.get_edgecolor())]])
    return out


def main():
    ref, cases = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
    g = {"np": np, "plt": plt, "fits": fits, "ascii": ascii, "Table": Table, "re": re, "Counter": Counter, "MultipleLocator": MultipleLocator}
    cm = {}
    exec(compile((Path(ref) / "lvmdap/cmaps_CLC.py").read_text(), "cmaps_CLC.py", "exec"), cm)
    g["vel_map_CLC"] = cm["vel_map_CLC"]
    tree = ast.parse((Path(ref) / "lvmdap/dap_tools.py").read_text())
    names = {"plot_spec_art", "plot_spec_art_hdu", "plot_spec_art_working", "gamma_scale", "read_rsp", "header_columns_space", "read_tab_EL"}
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
        if kw.get("insets") is not None:
            kw["insets"] = tuple(tuple(i) for i in kw["insets"])
        if c.get("tab_el"):
            kw["tab_el"] = g["read_tab_EL"](c["tab_el"])
        if c["fn"] == "plot_spec_art_hdu":
            if c.get("hdu_file"):
                with fits.open(c["hdu_file"]) as h:
                    kw["hdu"] = fits.HDUList([fits.PrimaryHDU(np.asarray(h[0].data, dtype=c["hdu_dtype"]), header=h[0].header.copy())])
            else:
                kw["hdu"] = None
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                ret = g[c["fn"]](**kw)
        except Exception as ex:
            res.append({"err": f"{type(ex).__name__}: {ex}", "printed": out.getvalue().splitlines()}); plt.close("all"); continue
        r = {"printed": out.getvalue().splitlines(), "ret": repr(ret)}
        if saved:
            fig, fn, skw = saved[0]
            ax2, ax0 = fig.axes[0], fig.axes[1]
            leg = ax0.get_legend()
            r["fig"] = {
                "path": fn, "skw": {k: str(v) for k, v in skw.items()}, "nsaved": len(saved), "size": bits(fig.get_size_inches()),
                "gridspec": {k: str(v) for k, v in gspecs[0].items()},
                "rows": [[a.get_subplotspec().rowspan.start, a.get_subplotspec().rowspan.stop] for a in (ax2, ax0)],
                "ax2ticks": [list(ax2.get_xticks()), list(ax2.get_yticks())],
                "xlim0": bits(ax0.get_xlim()), "ylim0": bits(ax0.get_ylim()), "ylim2": bits(ax2.get_ylim()),
                "lines0": lines_of(ax0),
                "spans0": [[bits([p.get_x(), p.get_x() + p.get_width()]), bits(p.get_facecolor()), p.get_zorder()] for p in ax0.patches],
                "minor": bits([ax0.xaxis.get_minor_locator()._edge.step])[0] if isinstance(ax0.xaxis.get_minor_locator(), MultipleLocator) else None,
                "legend": None if leg is None else {"texts": [t.get_text() for t in leg.get_texts()], "loc": list(leg._loc),
                                                    "frameon": leg.get_frame_on(), "handlelength": leg.handlelength, "ncols": leg._ncols,
                                                    "columnspacing": leg.columnspacing, "size": leg.get_texts()[0].get_fontsize()},
                "insets": [{"bounds": bits(ai.get_axes_locator()._bounds), "xlim": bits(ai.get_xlim()), "ylim": bits(ai.get_ylim()),
                            "ylabel": [ai.get_ylabel(), ai.yaxis.label.get_fontsize()], "yticklabels": [t.get_text() for t in ai.get_yticklabels()],
                            "lines": lines_of(ai), "texts": texts_of(ai)} for ai in ax0.child_axes],
                "zooms": sum(type(ch).__name__ == "InsetIndicator" for ch in ax0.get_children()),
                "texts0": texts_of(ax0), "ylabel": [ax0.get_ylabel(), ax0.yaxis.label.get_fontsize()],
                "xlabel": [ax2.get_xlabel(), ax2.xaxis.label.get_fontsize()], "yscale": ax0.get_yscale(),
                "lw_default": matplotlib.rcParams["lines.linewidth"]}
        res.append(r)
        plt.close("all")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
