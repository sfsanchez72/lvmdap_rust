"""Matplotlib side of check_plot_best.py (run with -I in a read-only environment that has matplotlib and seaborn).

Extracts StPopSynt.plot_best from the pinned stellar.py, calc_chi_sq from stats.py, plot_spectra_ax from io.py and
the plot constants from constants.py (AST, no lvmdap import), and runs the method on a stand-in `self` whose
get_best_model_from_coeffs returns the case model. Savefig is recorded, nothing is written. Per case it prints the
figure (path, dpi, size, title, lines as drawn: x/y bits with masked samples NaN, RGBA, alpha, lw, label; legend loc;
limits), "none", or the error.
Usage: plot_capture_best.py REF CASES_JSON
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
from matplotlib.figure import Figure
import numpy as np
import seaborn  # noqa: F401  (plot_spectra_ax looks it up in sys.modules)


def bits(a):
    return [f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}" for v in np.asarray(a, float).ravel()]


def extract(ref, rel, names, g, cls=None):
    tree = ast.parse((Path(ref) / rel).read_text())
    nodes = tree.body
    if cls:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls).body
    body = [n for n in nodes if (isinstance(n, ast.FunctionDef) and n.name in names) or
            (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets))]
    exec(compile(ast.Module(body=body, type_ignores=[]), rel, "exec"), g)


def main():
    ref, cases = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
    g = {"np": np, "sys": sys, "plt": plt}
    extract(ref, "lvmdap/pyFIT3D/common/constants.py",
            {"_plot_dpi", "_latex_ppi", "_latex_column_width_pt", "_latex_column_width", "_golden_mean", "_figsize_default"}, g)
    extract(ref, "lvmdap/pyFIT3D/common/stats.py", {"calc_chi_sq"}, g)
    extract(ref, "lvmdap/pyFIT3D/common/io.py", {"plot_spectra_ax"}, g)
    extract(ref, "lvmdap/pyFIT3D/modelling/stellar.py", {"plot_best", "plot_last"}, g, cls="StPopSynt")
    saved = []
    Figure.savefig = lambda self, fn, dpi=None, **k: saved.append((self, str(fn), dpi))
    res = []
    for c in cases:
        saved.clear()
        ld = lambda k: np.load(c[k])
        model = ld("model")
        self = type("S", (), {})()
        self.plot = c["plot"]
        self.spectra = {"raw_wave": ld("wave"), "raw_flux": ld("flux"), "raw_sigma_flux": ld("sigma")}
        self.best_AV, self.best_redshift, self.best_sigma = (float.fromhex(v) for v in c["best"][:3])
        self.max_flux, self.min_flux = (float.fromhex(v) for v in c["maxmin"])
        self.get_best_model_from_coeffs = lambda ssp, coeffs: model
        ssp = type("P", (), {"n_models": c["n_models"]})()
        try:
            if c.get("fn") == "last":
                g["plot_last"](self, model, ld("sel").astype(bool), *(float.fromhex(v) for v in c["best"]), filename=c["filename"])
            else:
                g["plot_best"](self, ssp, None, ld("sel").astype(bool), filename=c["filename"])
        except Exception as ex:
            res.append({"err": f"{type(ex).__name__}: {ex}"}); plt.close("all"); continue
        mm = bits([self.max_flux, self.min_flux])
        if not saved:
            res.append({"none": True, "mm": mm}); plt.close("all"); continue
        fig, fn, dpi = saved[0]
        ax = fig.axes[0]
        lines = [{"x": bits(l.get_xdata(orig=False)), "y": bits(l.get_ydata(orig=False)), "rgba": bits(mcolors.to_rgba(l.get_color())),
                  "alpha": bits([l.get_alpha()])[0], "lw": bits([l.get_linewidth()])[0], "label": l.get_label()} for l in ax.get_lines()]
        leg = ax.get_legend()
        res.append({"fig": {"path": fn, "dpi": dpi, "size": bits(fig.get_size_inches()), "title": ax.get_title(), "lines": lines,
                            "legend": None if leg is None else [leg._loc, leg.get_frame_on()],
                            "xlim": bits(ax.get_xlim()), "ylim": bits(ax.get_ylim()), "nsaved": len(saved)}, "mm": mm})
        plt.close("all")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
