#!/usr/bin/env python3
"""Live Gaia DR4 TAP query: `lvm-dap-gaia-stars prefetch` (Rust, feature `tap`) against the pinned console entry point
(`lvmdap._cmdline.gaia_stars:main`), both contacting the real archive (owner request, 25 Dec 2026).

For each binned SFrame (and optional extra frames on the command line) both sides run `prefetch FRAME` into their own
empty cache directory, one after the other. Compared:
- exit status, stdout with the query seconds blanked, stderr;
- the manifest (`prefetch.csv`) with its seconds column blanked;
- the cache file names, and the cache ECSV text with the `DATE` and `CACHEID` metadata values blanked;
- the catalogue itself, read back with astropy: column names, dtypes and every value (bit-exact, NaN positions).
The manifest's query_date and seconds are blanked. The archive can reject a query when overloaded (HTTP 503): a
frame is retried (--attempts, --pause, alternating which side queries first) until both sides get a catalogue; a
case where a side still failed is reported with both outputs.

usage: python3 check_gaia_tap_live.py REF [FRAME ...] [--gmax G] [--radius R]
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from check_gaia_stars_prefetch import ROOT  # noqa: E402
from check_gaia_stars_cli import blank_seconds, build  # noqa: E402

PROG = "lvm-dap-gaia-stars"


def blank_ecsv(text):
    out = []
    for line in text.splitlines():
        if re.match(r"^# - \{(DATE|CACHEID): ", line):
            line = re.sub(r"^(# - \{\w+: ).*$", r"\1<blank>}", line)
        out.append(line)
    return "\n".join(out)


def blank_manifest(text):
    """The manifest with `query_date` (wall clock of each query) and `seconds` blanked."""
    out = []
    for i, line in enumerate(blank_seconds(text).split("\r\n")):
        f = line.split(",")
        if i > 0 and len(f) > 5:  # fields 0-5 precede the only quoted field (error)
            f[3] = "<date>"
        out.append(",".join(f))
    return "\r\n".join(out)


def table_diff(a, b):
    from astropy.table import Table
    ta, tb = Table.read(a, format="ascii.ecsv"), Table.read(b, format="ascii.ecsv")
    if ta.colnames != tb.colnames:
        return [f"columns {ta.colnames} vs {tb.colnames}"], len(ta)
    if len(ta) != len(tb):
        return [f"rows {len(ta)} vs {len(tb)}"], len(ta)
    bad = []
    for k in ta.colnames:
        x, y = np.asarray(ta[k]), np.asarray(tb[k])
        if x.dtype != y.dtype:
            bad.append(f"{k} dtype {x.dtype} vs {y.dtype}")
        elif x.dtype.kind == "f":
            if not np.array_equal(x.view(np.uint64 if x.itemsize == 8 else np.uint32), y.view(np.uint64 if y.itemsize == 8 else np.uint32)):
                bad.append(f"{k}: {int(np.sum(~((x == y) | (np.isnan(x) & np.isnan(y)))))} values differ")
        elif not np.array_equal(x, y):
            bad.append(f"{k}: {int(np.sum(x != y))} values differ")
    return bad, len(ta)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("frames", nargs="*")
    ap.add_argument("--gmax", default="16.0")
    ap.add_argument("--radius", default=None)
    ap.add_argument("--attempts", type=int, default=6)
    ap.add_argument("--pause", type=float, default=60.0)
    o = ap.parse_args()
    exe, ldpath = build()
    frames = [Path(f) for f in o.frames] or sorted(ROOT.glob("*/*/*/lvmSFrame-bin-*.fits"))
    tmp = Path(tempfile.mkdtemp(prefix="gaia_live_", dir=os.environ.get("TMPDIR")))
    bad = ok = failed = 0
    for f in frames:
        for attempt in range(o.attempts):
            res, dirs = {}, {}
            # the archive is a shared, sometimes overloaded service: alternate which side queries first
            for side in (("py", "rs") if attempt % 2 == 0 else ("rs", "py")):
                d = tmp / f"{f.stem}_{side}"
                shutil.rmtree(d, ignore_errors=True)
                dirs[side] = d
                a = ["prefetch", str(f), "--gaia-cache-dir", str(d), "--gaia-star-gmax", o.gmax] + (["--gaia-radius", o.radius] if o.radius else [])
                env = dict(os.environ, COLUMNS="80", OPENBLAS_NUM_THREADS="1", PYTHONPATH=o.ref, LD_LIBRARY_PATH=ldpath)
                cmd = ([sys.executable, "-W", "ignore::DeprecationWarning", "-c",
                        f"import sys; sys.argv[0] = {PROG!r}; from lvmdap._cmdline.gaia_stars import main; raise SystemExit(main())", *a]
                       if side == "py" else [str(exe), *a])
                p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=tmp)
                man = (d / "prefetch.csv").read_bytes().decode() if (d / "prefetch.csv").is_file() else ""
                out = re.sub(r"query \d+\.\d\d s", "query <s> s", p.stdout.replace(str(d), "<D>"))
                res[side] = (p.returncode, out, p.stderr.replace(str(d), "<D>"), blank_manifest(man.replace(str(d), "<D>")),
                             sorted(x.name for x in d.glob("*") if not x.name.endswith(".lock")))
            got = [any(n.endswith("_gaia.ecsv") for n in res[s][4]) for s in ("py", "rs")]
            errs = {sd: [ln.split(",")[6] for ln in res[sd][3].split("\r\n")[1:] if ln.count(",") > 6 and ",failed," in ln]
                    for sd in ("py", "rs")}
            print(f"{f.name}: attempt {attempt + 1}: catalogue py={got[0]} rs={got[1]} {errs if not all(got) else ''}", flush=True)
            if all(got):
                break
            if attempt + 1 < o.attempts:
                time.sleep(o.pause)
        py, rs = res["py"], res["rs"]
        notes = []
        if py[:4] != rs[:4]:
            notes.append(f"process/manifest differ\n  py {py[:4]!r:.1200}\n  rs {rs[:4]!r:.1200}")
        if py[4] != rs[4]:
            notes.append(f"files {py[4]} vs {rs[4]}")
        nrows = None
        cats = [n for n in py[4] if n.endswith("_gaia.ecsv")]
        for n in cats if py[4] == rs[4] else []:
            ta, tb = (dirs["py"] / n).read_text(), (dirs["rs"] / n).read_text()
            if blank_ecsv(ta) != blank_ecsv(tb):
                import difflib
                dl = [x for x in difflib.unified_diff(blank_ecsv(ta).splitlines(), blank_ecsv(tb).splitlines(), "py", "rs", n=0, lineterm="")]
                notes.append(f"{n}: ECSV text differs (DATE/CACHEID blanked):\n    " + "\n    ".join(x[:300] for x in dl[:24]))
            d, nrows = table_diff(dirs["py"] / n, dirs["rs"] / n)
            notes += [f"{n}: {x}" for x in d]
        if not cats:
            failed += 1
        if notes:
            bad += 1
            print(f"{f.name}: MISMATCH\n  " + "\n  ".join(notes))
        else:
            ok += 1
            what = f"{nrows} stars, catalogue and cache text identical" if cats else f"no catalogue on either side (status {py[0]}; identical output: {py[1].strip()[-200:]!r})"
            print(f"{f.name}: identical ({what})")
    shutil.rmtree(tmp)
    print(f"live Gaia TAP (Python urllib vs Rust ureq): {len(frames)} exposures, {ok} identical, {bad} mismatches, "
          f"{failed} without a catalogue")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
