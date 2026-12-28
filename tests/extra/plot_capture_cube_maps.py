"""Matplotlib side of check_cube_maps.py (run with -I in a read-only environment that has matplotlib and astropy).

Imports pyFIT3D.common.tools from the pinned reference (sys.path[0] = REF), builds ReadDatacubes(name, input_dir) and
calls plot_maps(datacube) with Figure.savefig recorded (no file written). Prints JSON per case: the printed text of
the constructor, then per saved figure: path, size, axes count, title (text, size), image (dtype, origin, sha256 of
the float64 bits in C order with masked samples as NaN), norm limits, colour-bar label (text, size, labelpad), tick
label sizes; and the exception that stopped plot_maps, if any.
Usage: plot_capture_cube_maps.py REF CASES_JSON
"""
import contextlib
import hashlib
import io
import json
import struct
import sys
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
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools
    assert Path(tools.__file__).resolve().is_relative_to(Path(ref).resolve()), tools.__file__
    saved = []
    def savefig(self, fn, *a, **k):
        ax, cax = self.axes[0], self.axes[1]
        im = ax.images[0]
        A = im.get_array()
        arr = np.ma.filled(A.astype(float), np.nan) if np.ma.isMaskedArray(A) else np.asarray(A, float)
        saved.append({"path": str(fn), "kw": sorted(k), "size": bits(self.get_size_inches()), "naxes": len(self.axes),
                      "title": [ax.get_title(), ax.title.get_fontsize()], "dtype": str(A.dtype), "origin": im.origin,
                      "shape": list(arr.shape), "sha": hashlib.sha256(",".join(bits(arr)).encode()).hexdigest(),
                      "norm": bits([im.norm.vmin, im.norm.vmax]),
                      "cbar": [cax.get_ylabel(), cax.yaxis.label.get_fontsize(), cax.yaxis.labelpad],
                      "ticks": [a_.xaxis._major_tick_kw.get("labelsize") for a_ in self.axes] + [a_.yaxis._major_tick_kw.get("labelsize") for a_ in self.axes]})
    Figure.savefig = savefig
    res = []
    for c in cases:
        saved.clear()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = tools.ReadDatacubes(c["name"], input_dir=c["dir"])
        err = None
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                r.plot_maps(c["datacube"])
        except Exception as ex:
            err = f"{type(ex).__name__}: {ex}"
        plt.close("all")
        res.append({"figs": saved[:], "err": err})
    print(json.dumps(res))


if __name__ == "__main__":
    main()
