"""Compare two replay directories (Python reference vs Rust) exactly.

Arrays must have the same dtype, shape and bytes (bit patterns, so NaN payload class and signs count).
Header subset and printed log lines must be identical. On failure, report the first divergent element
with its row and column. usage: compare_replay.py PYDIR RSDIR [--json OUT]
"""
import json
import os
import sys

import numpy as np


def load(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    arrs = {}
    for k, v in meta["arrays"].items():
        a = np.fromfile(os.path.join(d, f"{k}.bin"), dtype=np.dtype(v["dtype"]).newbyteorder("<"))
        arrs[k] = a.reshape(v["shape"])
    return meta, arrs


def compare(pydir, rsdir):
    pm, pa = load(pydir)
    rm, ra = load(rsdir)
    res = {"pass": True, "arrays": {}, "header": None, "log": None}
    for k in sorted(set(pa) | set(ra)):
        if k not in pa or k not in ra:
            res["arrays"][k] = {"pass": False, "reason": "present on one side only"}
            res["pass"] = False
            continue
        p, r = pa[k], ra[k]
        e = {"dtype": [p.dtype.name, r.dtype.name], "shape": [list(p.shape), list(r.shape)]}
        if p.dtype != r.dtype or p.shape != r.shape:
            e.update(passed=False, reason="dtype or shape")
        else:
            pb = p.view(np.uint8).reshape(p.size, -1) if p.size else p
            rb = r.view(np.uint8).reshape(r.size, -1) if r.size else r
            diff = np.flatnonzero((pb != rb).any(axis=1)) if p.size else np.array([], int)
            e["bit_equal"] = int(p.size - diff.size)
            e["n"] = int(p.size)
            e["passed"] = diff.size == 0
            if diff.size:
                i = int(diff[0])
                idx = np.unravel_index(i, p.shape)
                e["first_divergence"] = {"index": [int(x) for x in idx], "python": repr(p.flat[i]), "rust": repr(r.flat[i])}
                if p.dtype.kind == "f":
                    fin = np.isfinite(p) & np.isfinite(r)
                    d = np.abs(p.astype(np.float64) - r.astype(np.float64))[fin]
                    e["max_abs_diff_finite"] = float(d.max()) if d.size else 0.0
                    e["nan_positions_equal"] = bool((np.isnan(p) == np.isnan(r)).all())
        e["pass"] = e.pop("passed")
        res["arrays"][k] = e
        res["pass"] &= e["pass"]
    res["header"] = {"pass": pm["header"] == rm["header"], "python": pm["header"], "rust": rm["header"]}
    res["log"] = {"pass": pm["log"] == rm["log"], "python": pm["log"], "rust": rm["log"]}
    res["pass"] &= res["header"]["pass"] and res["log"]["pass"]
    return res


if __name__ == "__main__":
    out = compare(sys.argv[1], sys.argv[2])
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
    print(json.dumps({"pass": out["pass"], **{k: v["pass"] for k, v in out["arrays"].items()},
                      "header": out["header"]["pass"], "log": out["log"]["pass"]}))
    sys.exit(0 if out["pass"] else 1)
