"""Matplotlib side of check_plotty.py (run with -I in a read-only environment that has matplotlib).

Extracts plotty from the pinned dap_tools.py (no lvmdap import); savefig is recorded, not written. Prints JSON per
case: the figure (path, savefig kwargs, size, axes count, offsets, face colours after plt.draw, sizes, norm limits,
colormap, title, labels, limits, aspect, colorbar limits) or the error.
Usage: plot_capture_plotty.py REF CASES_JSON
"""
import ast
import json
import struct
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np


def bits(a):
    return [f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}" for v in np.asarray(a, float).ravel()]


def main():
    ref, cases = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
    g = {"np": np, "plt": plt}
    tree = ast.parse((Path(ref) / "lvmdap/dap_tools.py").read_text())
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "plotty"], type_ignores=[]),
                 "dap_tools.py", "exec"), g)
    saved = []
    Figure.savefig = lambda self, fn, *a, **k: saved.append((self, str(fn), k))
    res = []
    for c in cases:
        saved.clear()
        ld = {k: np.array(v, dtype=float) for k, v in c["line_dict"].items()}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["plotty"](ld, c["vmin"], c["vmax"], c["title"], c["filename"], **({"size": c["size"]} if "size" in c else {}))
        except Exception as ex:
            res.append({"err": f"{type(ex).__name__}: {ex}", "nsaved": len(saved)}); plt.close("all"); continue
        fig, fn, skw = saved[0]
        ax, cax = fig.axes[0], fig.axes[1]
        sc = ax.collections[0]
        res.append({"fig": {
            "path": fn, "skw": {k: str(v) for k, v in skw.items()}, "nsaved": len(saved), "size": bits(fig.get_size_inches()),
            "naxes": len(fig.axes), "ncoll": len(ax.collections), "offsets": bits(sc.get_offsets()), "fc": bits(sc.get_facecolor()),
            "sizes": bits(sc.get_sizes()), "norm": [type(sc.norm).__name__] + bits([sc.norm.vmin, sc.norm.vmax]), "cmap": sc.get_cmap().name,
            "array": bits(sc.get_array()), "title": ax.get_title(), "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
            "xlim": bits(ax.get_xlim()), "ylim": bits(ax.get_ylim()), "aspect": [str(ax.get_aspect()), ax.get_adjustable()],
            "cbar": cax.get_label() == "<colorbar>" and bits(cax.get_ylim())}})
        plt.close("all")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
