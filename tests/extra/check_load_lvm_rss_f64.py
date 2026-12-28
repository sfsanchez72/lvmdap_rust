"""load_LVM_rss on rescaled-FLUX variants of the four binned SFrames (mean_flux reset/print and scaling paths).

The variants are written to a scratch directory and deleted afterwards. Each frame gets five variants:
- FLUX as float64 x 1e30: median >= 1e16, so str(np.float64) uses scientific notation;
- x 1e3: plain notation;
- x 1: no reset; flux_scale=1e16 is applied in float64;
- float32 x 1e12 and x 1e20: the float32 reset, whose f-string prints repr(float(np.float32)).
Every variant runs through the pinned Python trace (trace_load_lvm_rss.py) and the Rust lvmdap-trace with
production options, then compare_replay.py compares bit patterns, dtypes, header values and log lines.

usage: python3 check_load_lvm_rss_f64.py REF OUTDIR
"""
import glob
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path.home() / "sda2/code/python/lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
ARGS = ["--get-lsf", "1", "--get-mask", "1", "--sky-hack", "1"]


def main():
    ref, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows, bad = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for src in sorted(glob.glob(str(DATA / "*/*/*/lvmSFrame-bin-*.fits"))):
            ex = Path(src).stem.split("-")[-1]
            for tag, dt, k in (("e30", np.float64, 1e30), ("e3", np.float64, 1e3), ("x1", np.float64, 1.0),
                               ("f32e12", np.float32, 1e12), ("f32e20", np.float32, 1e20)):
                p = Path(tmp) / f"{ex}_{tag}.fits"
                with fits.open(src) as h:
                    h["FLUX"].data = h["FLUX"].data.astype(dt) * dt(k)
                    h.writeto(p)
                d = out / f"{ex}_{tag}"
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True)
                py = subprocess.run([sys.executable, "-I", "-W", "ignore", HERE / "trace_load_lvm_rss.py", ref, p,
                                     d / "py", *ARGS], capture_output=True, text=True)
                rs = subprocess.run([ROOT / "target/release/lvmdap-trace", "load-lvm-rss", p, d / "rs", *ARGS],
                                    capture_output=True, text=True)
                if py.returncode or rs.returncode:
                    st = f"py={py.returncode} rs={rs.returncode} {rs.stderr.strip()[-120:]}"
                    bad += 1
                else:
                    c = subprocess.run([sys.executable, "-I", HERE / "compare_replay.py", d / "py", d / "rs"],
                                       capture_output=True, text=True)
                    st = "PASS" if c.returncode == 0 else "FAIL " + c.stdout.strip()[-200:]
                    bad += c.returncode != 0
                meta = d / "py" / "meta.json"
                mf = [l for l in (json.loads(meta.read_text())["log"] if meta.exists() else []) if "mean_flux" in l]
                rows.append((ex, tag, st, mf[0] if mf else "(no reset line)"))
                p.unlink()
    for r in rows:
        print(*r, sep="\t")
    print(f"load_LVM_rss rescaled-FLUX variants: {len(rows)} cases on the 4 binned SFrames; "
          f"{len(rows) - bad} identical; mismatches {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
