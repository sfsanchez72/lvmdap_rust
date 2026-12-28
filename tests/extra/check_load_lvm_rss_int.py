"""load_LVM_rss and load_in_rss on unscaled integer variants of the four binned SFrames (NumPy integer promotion).

Variants of each real binned SFrame (FLUX = round(FLUX * 1e16 + 1000), clipped to the dtype; no scale cards):
- int16 / int32 / int64 / uint8 FLUX: the median of flux[:, 5000:6000] exceeds 1e-3, flux_scale becomes the
  Python int 1 and the integer dtype is kept;
- int16 FLUX <= 0 (no offset): no reset, int16 * 1e16 is float64;
- int16 and int32 FLUX without IVAR: the median_filter/nanstd fallback error (wrapping subtraction, float64
  accumulation over rows longer than one 8192-element buffer); load_in_rss always takes this branch;
- an int16 ERROR extension containing -32768 (np.abs wraps), and an int16 LSF;
- int16 IVAR: np.sqrt of an integer array is not replicated (listed refusal).
Every variant runs through the pinned Python trace (trace_load_lvm_rss.py) and lvmdap-trace with production options,
and compare_replay.py compares bit patterns, dtypes, header values and log lines.

usage: python3 check_load_lvm_rss_int.py REF OUTDIR [DATA_ROOT]
"""
import glob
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
REFUSED = {"i16_ivar": "Unsupported: integer IVAR"}


def as_int(x, dtype):
    info = np.iinfo(dtype)
    return np.clip(np.nan_to_num(np.round(x)), info.min, info.max).astype(dtype)


def variants(h):
    raw = np.asarray(h["FLUX"].data, np.float64) * 1e16
    fl = raw + 1000.0           # positive offset: the median of flux[:, 5000:6000] exceeds 1e-3, so the reset runs
    iv = np.asarray(h["IVAR"].data, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        er = 1.0 / np.sqrt(iv) * 1e16
    err16 = as_int(er, np.int16)
    err16.flat[::53] = -32768
    yield "i16", {"FLUX": as_int(fl, np.int16)}
    yield "i32", {"FLUX": as_int(fl * 1e3, np.int32)}
    yield "i64", {"FLUX": as_int(fl * 1e6, np.int64)}
    yield "u8", {"FLUX": as_int(fl, np.uint8)}
    yield "i16_neg", {"FLUX": -np.abs(as_int(raw, np.int16)).astype(np.int16)}
    yield "i16_noerr", {"FLUX": as_int(fl, np.int16), "IVAR": None}
    yield "i32_noerr", {"FLUX": as_int(fl * 1e3, np.int32), "IVAR": None}
    yield "i16_error", {"FLUX": as_int(fl, np.int16), "IVAR": None, "+ERROR": err16}
    yield "i16_lsf", {"FLUX": as_int(fl, np.int16), "LSF": as_int(np.asarray(h["LSF"].data, float) * 100, np.int16)}
    yield "i16_ivar", {"FLUX": as_int(fl, np.int16), "IVAR": as_int(iv * 1e-30, np.int16)}


def build(src, edits, path):
    with fits.open(src) as h:
        hdus = [hh.copy() for hh in h]
    out = []
    for hh in hdus:
        if hh.name in edits:
            if edits[hh.name] is None:
                continue
            new = fits.ImageHDU(data=edits[hh.name], header=hh.header.copy(), name=hh.name)
            for k in ("BSCALE", "BZERO", "BLANK"):
                new.header.remove(k, ignore_missing=True)
            hh = new
        out.append(hh)
    for k, v in edits.items():
        if k.startswith("+"):
            out.append(fits.ImageHDU(data=v, name=k[1:]))
    fits.HDUList(out).writeto(path)


def main():
    ref, out = sys.argv[1], Path(sys.argv[2])
    data = Path(sys.argv[3]) if len(sys.argv) > 3 else DATA
    srcs = sorted(glob.glob(str(data / "*/*/*/lvmSFrame-bin-*.fits")))
    if not srcs:
        raise SystemExit(f"FAIL: no lvmSFrame-bin-*.fits under {data}; an empty replay compares nothing")
    out.mkdir(parents=True, exist_ok=True)
    rows, bad, refused = [], 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for src in srcs:
            ex = Path(src).stem.split("-")[-1]
            with fits.open(src) as h0:
                cases = list(variants(h0))
            for tag, edits in cases:
                p = Path(tmp) / f"{ex}_{tag}.fits"
                build(src, edits, p)
                for mode in ("lvm", "in"):
                    d = out / f"{ex}_{tag}_{mode}"
                    shutil.rmtree(d, ignore_errors=True)
                    d.mkdir(parents=True)
                    pre = ["--in-rss"] if mode == "in" else []
                    extra = ["--nhdu", "1"] if mode == "in" else []
                    py = subprocess.run([sys.executable, "-I", "-W", "ignore", HERE / "trace_load_lvm_rss.py", *pre, ref,
                                         p, d / "py", *ARGS, *extra], capture_output=True, text=True)
                    rs = subprocess.run([ROOT / "target/release/lvmdap-trace",
                                         "load-in-rss" if mode == "in" else "load-lvm-rss", p, d / "rs", *ARGS, *extra],
                                        capture_output=True, text=True)
                    # load_in_rss never reads IVAR, so the integer-IVAR refusal applies to load_LVM_rss only.
                    if tag in REFUSED and mode == "lvm":
                        ok = py.returncode == 0 and rs.returncode != 0 and REFUSED[tag] in rs.stderr
                        st = "listed refusal (Python: OK)" if ok else f"UNEXPECTED py={py.returncode} rs={rs.returncode}"
                        refused += ok
                        bad += not ok
                    elif py.returncode or rs.returncode:
                        st = f"py={py.returncode} rs={rs.returncode} {rs.stderr.strip()[-160:]} {py.stderr.strip()[-200:]}"
                        bad += 1
                    else:
                        c = subprocess.run([sys.executable, "-I", HERE / "compare_replay.py", d / "py", d / "rs"],
                                           capture_output=True, text=True)
                        st = "PASS" if c.returncode == 0 else "FAIL " + c.stdout.strip()[-300:]
                        bad += c.returncode != 0
                    rows.append((ex, tag, mode, st))
                p.unlink()
    for r in rows:
        print(*r, sep="\t")
    n = len(rows)
    print(f"load_LVM_rss/load_in_rss integer-FLUX variants: {n} cases on {len(srcs)} binned SFrames; "
          f"{n - bad - refused} identical, {refused} listed refusals; mismatches {bad}")
    sys.exit(1 if bad or n == refused else 0)


if __name__ == "__main__":
    main()
