"""load_LVM_rss and load_in_rss on BSCALE/BZERO/BLANK variants of the four binned SFrames (astropy image scaling).

Each variant stores one extension of a real binned SFrame as raw values plus scale cards (astropy writes the
cards and the raw integers as given):
- FLUX int16 / int32 / uint8 with non-trivial BSCALE and BZERO (float32, float64 and float32 results);
- int16 with BLANK (NaN mapping; every 97th FLUX pixel is set to NaN first), with BLANK = 0 (falsy, so no NaN), and with BLANK alone (float conversion only);
- float32 and float64 FLUX with BSCALE/BZERO (scaled in their own dtype), and IVAR float32 with BSCALE;
- int16 with BZERO = 32768 (the uint16 convention): Python gives uint16 FLUX; Rust refuses (listed refusal).
Every variant runs through the pinned Python trace (trace_load_lvm_rss.py) and lvmdap-trace with production options,
and compare_replay.py compares bit patterns, dtypes, header values and log lines.

usage: python3 check_load_lvm_rss_scaled.py REF OUTDIR [DATA_ROOT]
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
REFUSED = {"pseudo_u16"}


def encode(x, dtype, bscale, bzero, blank=None):
    """Raw values whose scaled image approximates x; NaN -> blank (or 0)."""
    info = np.iinfo(dtype)
    with np.errstate(invalid="ignore"):
        r = np.round((x - bzero) / bscale)
    r = np.where(np.isfinite(r), np.clip(r, info.min, info.max), 0 if blank is None else blank)
    if blank is not None:
        r = np.where(r == blank, blank + 1, r)        # keep BLANK only where x was NaN
        r = np.where(np.isfinite(x), r, blank)
    return r.astype(dtype)


def variants(h):
    fl = np.array(h["FLUX"].data, np.float64)
    fl.flat[::97] = np.nan                      # the binned FLUX has no NaN; exercise BLANK -> NaN
    good = fl[np.isfinite(fl)]
    lo, hi = float(good.min()), float(good.max())
    mid = 0.5 * (lo + hi)
    s16, s32, s8 = (hi - lo) / 65000.0, (hi - lo) / 4.0e9, (hi - lo) / 250.0
    yield "i16", "FLUX", encode(fl, np.int16, s16, mid, -32768), dict(BSCALE=s16, BZERO=mid, BLANK=-32768)
    yield "i16_noblank", "FLUX", encode(fl, np.int16, s16, mid), dict(BSCALE=s16, BZERO=mid)
    yield "i16_blank0", "FLUX", encode(fl, np.int16, s16, mid, 0), dict(BSCALE=s16, BZERO=mid, BLANK=0)
    yield "i16_blank_only", "FLUX", encode(fl * 1e16, np.int16, 1.0, 0.0, -32768), dict(BLANK=-32768)
    yield "i32", "FLUX", encode(fl, np.int32, s32, mid, -2147483648), dict(BSCALE=s32, BZERO=mid, BLANK=-2147483648)
    yield "u8", "FLUX", encode(fl, np.uint8, s8, lo), dict(BSCALE=s8, BZERO=lo)
    yield "f32", "FLUX", (fl * 1e12).astype(np.float32), dict(BSCALE=1e-12, BZERO=3e-19)
    yield "f64", "FLUX", fl / 2.5e-17, dict(BSCALE=2.5e-17, BZERO=-1e-18)
    yield "ivar_f32", "IVAR", (np.asarray(h["IVAR"].data, np.float64) / 4.0).astype(np.float32), dict(BSCALE=4.0)
    yield "pseudo_u16", "FLUX", (np.clip(np.nan_to_num(fl * 1e16), 0, 65535).astype(np.uint16)
                                 - np.uint16(32768)).view(np.int16), dict(BSCALE=1, BZERO=32768)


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
            for tag, ext, raw, cards in cases:
                p = Path(tmp) / f"{ex}_{tag}.fits"
                with fits.open(src) as h:
                    hdus = [hh.copy() for hh in h]
                for i, hh in enumerate(hdus):
                    if hh.name == ext:
                        new = fits.ImageHDU(data=raw, header=hh.header.copy(), name=ext)
                        for k in ("BSCALE", "BZERO", "BLANK"):
                            new.header.remove(k, ignore_missing=True)
                        for k, v in cards.items():
                            new.header[k] = v
                        hdus[i] = new
                fits.HDUList(hdus).writeto(p)
                for mode in ("lvm", "in"):
                    d = out / f"{ex}_{tag}_{mode}"
                    shutil.rmtree(d, ignore_errors=True)
                    d.mkdir(parents=True)
                    pre = ["--in-rss"] if mode == "in" else []
                    # load_in_rss(nHDU=1): FLUX is the first extension of an SFrame.
                    extra = ["--nhdu", "1"] if mode == "in" else []
                    py = subprocess.run([sys.executable, "-I", "-W", "ignore", HERE / "trace_load_lvm_rss.py", *pre, ref,
                                         p, d / "py", *ARGS, *extra], capture_output=True, text=True)
                    rs = subprocess.run([ROOT / "target/release/lvmdap-trace",
                                         "load-in-rss" if mode == "in" else "load-lvm-rss", p, d / "rs", *ARGS, *extra],
                                        capture_output=True, text=True)
                    if tag in REFUSED:
                        ok = py.returncode == 0 and rs.returncode != 0 and "Unsupported: pseudo-integer" in rs.stderr
                        st = "listed refusal (Python: OK)" if ok else f"UNEXPECTED py={py.returncode} rs={rs.returncode}"
                        refused += ok
                        bad += not ok
                    elif py.returncode or rs.returncode:
                        st = f"py={py.returncode} rs={rs.returncode} {rs.stderr.strip()[-160:]} {py.stderr.strip()[-160:]}"
                        bad += 1
                    else:
                        c = subprocess.run([sys.executable, "-I", HERE / "compare_replay.py", d / "py", d / "rs"],
                                           capture_output=True, text=True)
                        st = "PASS" if c.returncode == 0 else "FAIL " + c.stdout.strip()[-200:]
                        bad += c.returncode != 0
                    rows.append((ex, tag, mode, st))
                p.unlink()
    for r in rows:
        print(*r, sep="\t")
    n = len(rows)
    print(f"load_LVM_rss/load_in_rss scaled-image variants: {n} cases on {len(srcs)} binned SFrames; "
          f"{n - bad - refused} identical, {refused} listed refusals; mismatches {bad}")
    sys.exit(1 if bad or n == refused else 0)


if __name__ == "__main__":
    main()
