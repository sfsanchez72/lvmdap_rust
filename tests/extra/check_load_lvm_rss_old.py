"""load_LVM_rss_old (src/readers.rs::load_lvm_rss_old) against the pinned Python on the four binned SFrames.

Per frame, variants written to a scratch directory (deleted afterwards):
- the frame as is: production options, and m2a 10 with nx 100:9000 and ny 5:80;
- IVAR replaced by an ERROR extension (the file ERROR path; no '# No ERR extension' line in either version);
- no IVAR and no ERROR (the 0.1 * nanstd(flux - median_filter) fallback), sky_hack off;
- FLUX float64 x 1e3 (the mean_flux reset);
- no MASK extension: astropy's KeyError (load_LVM_rss would use zeros).
Python runs trace_load_lvm_rss.py --old, Rust runs lvmdap-trace load-lvm-rss-old; compare_replay.py compares
bit patterns, dtypes, header values and log lines. Error cases compare the final exception line.

usage: python3 check_load_lvm_rss_old.py REF OUTDIR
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


def variant(src, p, tag):
    with fits.open(src) as h:
        hl = fits.HDUList([x.copy() for x in h])
    if tag == "error":
        e = fits.ImageHDU(1 / np.sqrt(hl["IVAR"].data), header=hl["IVAR"].header, name="ERROR")
        del hl["IVAR"]
        hl.append(e)
    elif tag == "noerr":
        del hl["IVAR"]
    elif tag == "f64e3":
        hl["FLUX"].data = hl["FLUX"].data.astype(np.float64) * 1e3
    elif tag == "nomask":
        del hl["MASK"]
    hl.writeto(p)


def main():
    ref, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    cases = [("asis", []), ("asis", ["--m2a", "10", "--nx", "100:9000", "--ny", "5:80"]), ("error", []),
             ("noerr", ["--sky-hack", "0"]), ("f64e3", []), ("nomask", [])]
    bad = n = 0
    with tempfile.TemporaryDirectory() as tmp:
        for src in sorted(glob.glob(str(DATA / "*/*/*/lvmSFrame-bin-*.fits"))):
            ex = Path(src).stem.split("-")[-1]
            for k, (tag, args) in enumerate(cases):
                p = Path(tmp) / f"{ex}_{tag}.fits"
                if not p.exists():
                    variant(src, p, tag)
                d = out / f"{ex}_{k}_{tag}"
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True)
                py = subprocess.run([sys.executable, "-I", "-W", "ignore", HERE / "trace_load_lvm_rss.py", "--old", ref, p,
                                     d / "py", *args], capture_output=True, text=True)
                rs = subprocess.run([ROOT / "target/release/lvmdap-trace", "load-lvm-rss-old", p, d / "rs", *args],
                                    capture_output=True, text=True)
                n += 1
                if py.returncode or rs.returncode:
                    pe = (py.stderr.strip().splitlines() or [""])[-1]
                    re_ = rs.stderr.strip()
                    re_ = re_[len("Error: "):] if re_.startswith("Error: ") else re_
                    re_ = re_[1:-1] if re_.startswith('"') and re_.endswith('"') else re_
                    re_ = re_.replace('\\"', '"')
                    ok = bool(py.returncode) and bool(rs.returncode) and pe == re_
                    st = f"error {'identical' if ok else 'MISMATCH'}: py {pe!r} rs {re_!r}"
                else:
                    c = subprocess.run([sys.executable, "-I", HERE / "compare_replay.py", d / "py", d / "rs"],
                                       capture_output=True, text=True)
                    ok = c.returncode == 0
                    st = "identical" if ok else "MISMATCH " + c.stdout.strip()[-300:]
                bad += not ok
                print(f"{ex} {tag} {' '.join(args) or '(defaults)'}: {st}", flush=True)
    print(f"load_LVM_rss_old: {n} runs on {n // len(cases)} binned SFrames, {bad} mismatches")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
