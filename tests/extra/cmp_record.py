"""Python vs Rust comparison recorder for the replay tests (statistics JSON and kuva plots).

`record(quantity, python_values, rust_values, data="...")` collects one comparison. It does nothing unless the
environment variable LVMDAP_CMP_DIR is set, so a replay test with record() calls behaves exactly as before.
When set, at interpreter exit it writes for each quantity, under LVMDAP_CMP_DIR:

- cmp_<slug>_<quantity>_stats.json:
  - routine, data, date, quantity, dtype kind;
  - n (values compared), n_identical (bit-identical, or both NaN);
  - for floats: max_abs and max_rel over pairs that are both finite (max_rel skips python == 0); a ULP histogram
    of the finite pairs (buckets 0, 1, 2-4, 5-16, 17-256, >256; float32 pairs are counted in float32 ULPs);
    nan_mismatch and inf_mismatch;
  - calls: the number of record() calls.
- for floats, cmp_<slug>_<quantity>_scatter.svg and _residual.svg, drawn by target/release/lvmdap-compare-plot
  from at most 4000 pairs (uniform stride over the first 200,000 recorded pairs), with the caption sidecar
  cmp_<slug>_<quantity>_scatter.json = {routine, data, date, kind: "Python vs Rust comparison"}.

Inputs: array-likes of equal size (flattened in C order). Non-numeric values (str, bytes, object) are compared
with ==. The routine label is LVMDAP_CMP_ROUTINE (default: the script name). This is a validation tool, not a port.
"""
import atexit
import datetime
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

_ACC = {}
_PLOT_POINTS = 4000
_KEEP = 200_000
_BUCKETS = ("0", "1", "2-4", "5-16", "17-256", ">256")


def _enabled():
    return bool(os.environ.get("LVMDAP_CMP_DIR"))


def _ulps(p, r):
    """ULP-distance histogram of finite pairs: order-preserving unsigned keys, |key(p) - key(r)| without overflow."""
    if p.dtype == np.float32 and r.dtype == np.float32:
        ut, sign = np.uint32, np.uint32(1 << 31)
    else:
        p, r, ut, sign = p.astype(np.float64), r.astype(np.float64), np.uint64, np.uint64(1 << 63)
    def key(x):
        b = x.view(ut)
        return np.where(b & sign, ~b, b | sign)
    kp, kr = key(p), key(r)
    d = np.where(kp >= kr, kp - kr, kr - kp)
    out = [int(((d >= lo) & (d <= hi)).sum()) for lo, hi in ((0, 0), (1, 1), (2, 4), (5, 16), (17, 256))]
    out.append(int(d.size - sum(out)))
    return out


def record(quantity, python_values, rust_values, data=""):
    """Collect one Python vs Rust comparison of `quantity` (see the module docstring)."""
    if not _enabled():
        return
    p = np.asarray(python_values)
    r = np.asarray(rust_values)
    if p.size != r.size:
        raise ValueError(f"cmp_record: {quantity}: python has {p.size} values, rust {r.size}")
    p, r = p.reshape(-1), r.reshape(-1)
    a = _ACC.setdefault(str(quantity), dict(data=set(), calls=0, n=0, same=0, kind=None, max_abs=0.0, max_rel=0.0,
                                            ulp=[0] * len(_BUCKETS), nan_mismatch=0, inf_mismatch=0, pairs=[]))
    a["calls"] += 1
    if data:
        a["data"].add(str(data))
    numeric = p.dtype.kind in "fiub" and r.dtype.kind in "fiub"
    floats = numeric and (p.dtype.kind == "f" or r.dtype.kind == "f")
    kind = "float" if floats else ("int" if numeric else "other")
    a["kind"] = kind if a["kind"] in (None, kind) else "mixed"
    a["n"] += int(p.size)
    if not floats:
        a["same"] += int(sum(1 for x, y in zip(p.tolist(), r.tolist()) if x == y))
        return
    pf = p if p.dtype.kind == "f" else p.astype(np.float64)
    rf = r if r.dtype.kind == "f" else r.astype(np.float64)
    if pf.dtype != rf.dtype:
        pf, rf = pf.astype(np.float64), rf.astype(np.float64)
    bits = pf.view(np.uint32 if pf.dtype == np.float32 else np.uint64) == rf.view(np.uint32 if rf.dtype == np.float32 else np.uint64)
    a["same"] += int((bits | (np.isnan(pf) & np.isnan(rf))).sum())
    a["nan_mismatch"] += int((np.isnan(pf) != np.isnan(rf)).sum())
    a["inf_mismatch"] += int((np.isinf(pf) != np.isinf(rf)).sum())
    fin = np.isfinite(pf) & np.isfinite(rf)
    if fin.any():
        d = np.abs(rf[fin].astype(np.float64) - pf[fin].astype(np.float64))
        a["max_abs"] = max(a["max_abs"], float(d.max()))
        nz = pf[fin] != 0
        if nz.any():
            a["max_rel"] = max(a["max_rel"], float((d[nz] / np.abs(pf[fin][nz].astype(np.float64))).max()))
        a["ulp"] = [x + y for x, y in zip(a["ulp"], _ulps(pf[fin], rf[fin]))]
    room = _KEEP - sum(len(x) for x, _ in a["pairs"])
    if room > 0:
        a["pairs"].append((pf[:room].astype(np.float64), rf[:room].astype(np.float64)))


def _slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:80]


def _flush():
    if not _enabled() or not _ACC:
        return
    out = Path(os.environ["LVMDAP_CMP_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    routine = os.environ.get("LVMDAP_CMP_ROUTINE") or Path(os.sys.argv[0]).stem
    date = datetime.date.today().isoformat()
    plot_bin = Path(__file__).resolve().parents[2] / "target/release/lvmdap-compare-plot"
    for q, a in _ACC.items():
        stem = f"cmp_{_slug(routine)}_{_slug(q)}"
        data = "; ".join(sorted(a["data"])) or "replay inputs"
        stats = dict(routine=routine, quantity=q, data=data, date=date, kind=a["kind"], calls=a["calls"], n=a["n"],
                     n_identical=a["same"])
        if a["kind"] == "float":
            stats.update(max_abs=a["max_abs"], max_rel=a["max_rel"], ulp_hist=dict(zip(_BUCKETS, a["ulp"])),
                         nan_mismatch=a["nan_mismatch"], inf_mismatch=a["inf_mismatch"])
        (out / f"{stem}_stats.json").write_text(json.dumps(stats, indent=1))
        if a["kind"] != "float" or not a["pairs"] or not plot_bin.is_file():
            continue
        p = np.concatenate([x for x, _ in a["pairs"]])
        r = np.concatenate([y for _, y in a["pairs"]])
        step = max(1, -(-p.size // _PLOT_POINTS))
        tsv = out / f"{stem}.tsv"
        tsv.write_text("".join(f"{x!r}\t{y!r}\n" for x, y in zip(p[::step].tolist(), r[::step].tolist())))
        subprocess.run([str(plot_bin), str(tsv), str(out / stem), f"{routine} → {q}", data, date],
                       check=True, capture_output=True)
        tsv.unlink()
        (out / f"{stem}_scatter.json").write_text(json.dumps(dict(routine=f"{routine} → {q} (scatter)", data=data,
                                                                  date=date, kind="Python vs Rust comparison")))
        (out / f"{stem}_residual.json").write_text(json.dumps(dict(routine=f"{routine} → {q} (residual)", data=data,
                                                                   date=date, kind="Python vs Rust comparison")))


atexit.register(_flush)
