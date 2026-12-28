"""Reference side of check_comparison_table.py (needs pandas): python -B -E -s ref_comparison_table.py REF DIR.

Reads the frames written by check_comparison_table.py (DIR/frame_*.tsv), runs the pinned build_comparison_table
for each line of DIR/cases.tsv and prints the canonical result (index, then name/dtype/value bits per column).
"""
import ast
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def read_frame(path):
    lines = Path(path).read_text().split("\n")[:-1]
    index = lines[0].split("\x1f") if lines[0] else []
    cols = {}
    for l in lines[1:]:
        name, dt, vals = l.split("\t")
        v = [int(x) for x in vals.split()] if vals else []
        cols[name] = (np.array(v, dtype=np.int64) if dt == "i" else
                      np.array([struct.unpack("<d", struct.pack("<Q", x))[0] for x in v], dtype=np.float64))
    return pd.DataFrame(cols, index=pd.Index(index, dtype=object))


def canon(df):
    out = ["\x1f".join(str(k) for k in df.index)]
    for i, name in enumerate(df.columns):
        s = df.iloc[:, i]
        if s.dtype == np.int64:
            out.append(f"{name}\ti\t" + " ".join(str(int(x)) for x in s))
        elif s.dtype == np.float64:
            out.append(f"{name}\tf\t" + " ".join(str(struct.unpack('<Q', struct.pack('<d', float(x)))[0]) for x in s))
        else:
            out.append(f"{name}\t?{s.dtype}")
    return "\x1e".join(out)


def main():
    ref, d = sys.argv[1], Path(sys.argv[2])
    src = Path(ref, "lvmdap/analysis/plotting.py").read_text()
    node, = [n for n in ast.parse(src).body if getattr(n, "name", "") == "build_comparison_table"]
    g = {"pd": pd}
    exec(compile(ast.Module([node], []), "plotting.py", "exec"), g)
    for line in (d / "cases.tsv").read_text().split("\n")[:-1]:
        fa, fb, la, lb, cols, prefix = line.split("\t")
        try:
            r = g["build_comparison_table"](read_frame(d / fa), read_frame(d / fb), la, lb, cols.split("\x1f") if cols else [], delta_prefix=prefix)
            print(canon(r))
        except Exception as e:  # noqa: BLE001
            print(f"ERR {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
