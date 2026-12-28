"""Reference side of check_read_iso.py (needs pandas): python -B -E -s ref_read_iso.py REF FILE...

Runs the pinned io.read_iso on each file and prints the canonical result: column names, then dtype and value
bits per column, or the exception text.
"""
import ast
import gzip
import struct
import sys
from pathlib import Path

import pandas as pd


def main():
    ref = sys.argv[1]
    src = Path(ref, "lvmdap/io.py").read_text()
    node, = [n for n in ast.parse(src).body if getattr(n, "name", "") == "read_iso"]
    g = {"pd": pd, "gzip": gzip}
    exec(compile(ast.Module([node], []), "io.py", "exec"), g)
    for f in sys.argv[2:]:
        try:
            df = g["read_iso"](f)
            out = ["\x1f".join(str(c) for c in df.columns)]
            for i in range(df.shape[1]):
                s = df.iloc[:, i]
                if str(s.dtype) == "int64":
                    out.append("i " + " ".join(str(int(x)) for x in s))
                elif str(s.dtype) == "float64":
                    out.append("f " + " ".join(str(struct.unpack("<Q", struct.pack("<d", float(x)))[0]) for x in s))
                else:
                    out.append(f"? {s.dtype}")
            r = "\x1e".join(out)
            if any(x.startswith("? ") for x in out[1:]):
                r = "Unsupported: " + r
        except Exception as e:  # noqa: BLE001
            r = f"{type(e).__name__}: {e}"
        print(r.replace("\n", "\\n"))


if __name__ == "__main__":
    main()
