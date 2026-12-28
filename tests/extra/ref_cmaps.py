"""Reference side of check_cmaps.py: run with an interpreter that has matplotlib (python -I -B ref_cmaps.py REF).

Executes the pinned get_continuous_cmap / vel_cmap / vel_map / vel_map_CLC from REF/lvmdap/cmapCLC.py and
cmaps_CLC.py and prints, per case, the LUT and the colormap calls as IEEE-754 bit patterns (integers) (one line per item).
"""
import ast
import struct
import sys
from pathlib import Path

import numpy as np
from matplotlib import colors as mcolors

from cmaps_cases import CUSTOM, FLOATS, INTS


def load(ref, name):
    src = Path(ref, "lvmdap", name).read_text()
    nodes = [n for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.Assign))]
    g = {"np": np, "mcolors": mcolors}
    exec(compile(ast.Module(nodes, []), name, "exec"), g)
    return g


def emit(label, make):
    try:
        cmap = make()
        cmap._init()
        lut = cmap._lut
        print(f"{label}\tlut\t" + " ".join(str(struct.unpack("<Q", struct.pack("<d", float(v)))[0]) for v in lut.ravel()))
        for b in (False, True):
            f = cmap(np.array(FLOATS), bytes=b)
            i = cmap(np.array(INTS, dtype=np.int64), bytes=b)
            fmt = (lambda v: str(int(v))) if b else (lambda v: str(struct.unpack("<Q", struct.pack("<d", float(v)))[0]))
            print(f"{label}\tfloat{int(b)}\t" + " ".join(fmt(v) for v in f.ravel()))
            print(f"{label}\tint{int(b)}\t" + " ".join(fmt(v) for v in i.ravel()))
    except Exception as e:  # noqa: BLE001
        print(f"{label}\terror\t{type(e).__name__}: {e}")


def main():
    ref = sys.argv[1]
    a, b = load(ref, "cmapCLC.py"), load(ref, "cmaps_CLC.py")
    emit("cmapCLC.vel_cmap", a["vel_cmap"])
    emit("cmaps_CLC.vel_map", b["vel_map"])
    emit("cmaps_CLC.vel_map_CLC", b["vel_map_CLC"])
    for k, (hexes, fl) in enumerate(CUSTOM):
        emit(f"cmapCLC.custom{k}", lambda: a["get_continuous_cmap"](list(hexes), fl))
        emit(f"cmaps_CLC.custom{k}", lambda: b["get_continuous_cmap"](list(hexes), fl))


if __name__ == "__main__":
    main()
