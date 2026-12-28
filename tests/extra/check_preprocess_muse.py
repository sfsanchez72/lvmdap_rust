"""Replay lvmdap._cmdline.preprocess_muse._main (src/preprocess_muse.rs) against the pinned reference.

Inputs: real spectra of the four binned SFrames (12 fibres, 1500-pixel slices), written as MUSE-style
CS.LMC*.RSS.fits.gz with e_ error files (1/sqrt(IVAR), so zero IVAR gives inf), and as LMC_*.cube.fits.gz cubes
(4 x 3 spaxels, flux HDU 0 and error HDU 1) with NaN-contaminated spaxels above and below the 10 % rule.
Float32 and float64 data are both covered, and so are an extra image extension, a pointing without its error
file (the stale error HDU list is reused), and a first pointing without one (UnboundLocalError).
Also covered: debug, a custom --sigma-inst, sigma below FWHM_MUSE (NaN width), sigma equal to it (stddev 0),
help, a bad choice, a bad float, and an empty input tree. The reference runs in the lvmdap-2.1.5 env
($MPL_PYTHON), with COLUMNS=80.
Compared: outcome, stdout, the argparse stderr, the excepthook state, and the sorted list of output files, each
decompressed and compared byte for byte.

usage: python3 check_preprocess_muse.py REF
"""
import glob
import re
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_wls import native_driver

ROOT = Path(__file__).resolve().parents[2]
FRAMES = sorted(glob.glob(str(ROOT.parent / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin/*/*/*/lvmSFrame-bin-*.fits")))
PY = os.environ.get("MPL_PYTHON", str(Path.home() / "miniconda3/envs/lvmdap-2.1.5/bin/python3"))

DRIVER = r'''
use lvmdap_rs::preprocess_muse::*;
use std::io::BufRead;
fn main() {
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut it = line.split('\t');
        let wd = it.next().unwrap().to_string();
        let cwd = it.next().unwrap().to_string();
        let argv: Vec<String> = it.map(|s| s.to_string()).collect();
        std::env::set_current_dir(&wd).unwrap();
        let r = preprocess_muse_main("preprocess_muse.py", &argv, &cwd, 80, 1766400000.0);
        let outcome = match &r.outcome { Outcome::Done => "Done".to_string(), Outcome::Exit(c) => format!("Exit({c})"),
                                          Outcome::Exception(e) => format!("Exception({e})") };
        let esc = |s: &str| s.replace('\\', "\\\\").replace('\n', "\\n");
        println!("{}\t{}\t{}\t{}", esc(&outcome), esc(&r.stdout), esc(&r.stderr), r.hooked);
    }
}
'''


def slice_rows(path, s0, n=1500, rows=12):
    with fits.open(path) as f:
        fl = np.asarray(f["FLUX"].data[:rows, s0:s0 + n])
        iv = np.asarray(f["IVAR"].data[:rows, s0:s0 + n])
        crval = f["FLUX"].header["CRVAL1"] + s0 * f["FLUX"].header["CDELT1"]
        cdelt = f["FLUX"].header["CDELT1"]
    with np.errstate(divide="ignore"):
        er = (1.0 / np.sqrt(iv)).astype(np.float32)
    return fl.astype(np.float32), er, crval, cdelt


def write_cs(path, flux, err, crval, cdelt, extra=False):
    h = fits.Header({"CRVAL1": crval, "CDELT1": cdelt, "CRPIX1": 1, "OBJECT": "muse replay"})
    hl = [fits.PrimaryHDU(flux, header=h)]
    if extra:
        hl.append(fits.ImageHDU(np.arange(6, dtype=np.int16).reshape(2, 3), name="EXTRA"))
    fits.HDUList(hl).writeto(path)
    if err is not None:
        fits.PrimaryHDU(err, header=h).writeto(path.parent / f"e_{path.name}")


def write_cube(path, flux, err, crval, cdelt, nx=4, ny=3):
    nw = flux.shape[1]
    cube = flux[:nx * ny].T.reshape(nw, ny, nx).copy()
    ecube = err[:nx * ny].T.reshape(nw, ny, nx).copy()
    cube[:, 0, 1] = np.nan                       # all NaN
    cube[: nw // 5, 1, 2] = np.nan               # 20 % NaN -> skipped
    cube[100:120, 2, 3] = np.nan                 # < 10 % NaN -> interpolated
    ecube[: nw // 4, 2, 0] = np.nan              # error above 10 % -> dummy
    ecube[300:310, 1, 1] = np.nan                # error below 10 %
    h = fits.Header({"CRVAL3": crval, "CDELT3": cdelt, "CRPIX3": 1.0, "OBJECT": "muse cube replay"})
    fits.HDUList([fits.PrimaryHDU(cube, header=h), fits.ImageHDU(ecube)]).writeto(path)


def main():
    ref = sys.argv[1]
    assert len(FRAMES) == 4, FRAMES
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        sl = [slice_rows(p, s0) for p, s0 in zip(FRAMES, (5400, 6200, 2000, 9000))]
        cs = tmp / "IN_cs"
        (cs / "sub").mkdir(parents=True)
        f0, e0, c0, d0 = sl[2]
        f0 = f0.copy()
        f0[3, 200:230] = np.nan
        write_cs(cs / "CS.LMC_a.RSS.fits.gz", f0, e0, c0, d0, extra=True)
        write_cs(cs / "CS.LMC_b.RSS.fits.gz", sl[0][0], None, sl[0][2], sl[0][3])
        write_cs(cs / "sub" / "CS.LMC_c.RSS.fits.gz", sl[3][0].astype(np.float64), sl[3][1], sl[3][2], sl[3][3])
        write_cs(cs / "CS.other.RSS.fits.gz", sl[1][0], sl[1][1], sl[1][2], sl[1][3])  # not CS.LMC*: ignored
        cs2 = tmp / "IN_cs2"
        cs2.mkdir()
        write_cs(cs2 / "CS.LMC_0.RSS.fits.gz", sl[1][0], None, sl[1][2], sl[1][3])
        write_cs(cs2 / "CS.LMC_1.RSS.fits.gz", sl[2][0], sl[2][1], sl[2][2], sl[2][3])
        cu = tmp / "IN_cube"
        cu.mkdir()
        write_cube(cu / "LMC_p1.cube.fits.gz", sl[1][0], sl[1][1], sl[1][2], sl[1][3])
        write_cube(cu / "LMC_p2.cube.fits.gz", sl[3][0].astype(np.float64), sl[3][1].astype(np.float64), sl[3][2], sl[3][3])
        (tmp / "IN_empty").mkdir()
        cases = [
            ["-i", "../../IN_cs", "-o", ".", "-v"],
            ["-i", "../../IN_cs2", "-o", ".", "-t", "CS"],
            ["-i", "../../IN_cube", "-o", ".", "-t", "cube"],
            ["-i", "../../IN_cube", "-o", ".", "-t", "cube", "--sigma-inst", "4.5", "-d"],
            ["-i", "../../IN_cs", "-o", ".", "--sigma-inst", "2.0"],
            ["-i", "../../IN_cs", "-o", ".", "--sigma-inst", "2.2", "-d"],
            ["-h"],
            ["-t", "rss"],
            ["--sigma-inst", "abc"],
            ["-i", "../../IN_empty", "-o", "."],
        ]
        work = []
        for side in ("py", "rs"):
            for i in range(len(cases)):
                (tmp / side / f"c{i}").mkdir(parents=True)
        pyc = [[str(tmp / "py" / f"c{i}"), str(tmp / "cwd"), c] for i, c in enumerate(cases)]
        (tmp / "cases.json").write_text(json.dumps(pyc))
        env = dict(os.environ, COLUMNS="80", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run([PY, "-B", "-E", "-s", str(Path(__file__).with_name("ref_preprocess_muse.py")), ref,
                        str(tmp / "cases.json"), str(tmp / "ref.json")], check=True, env=env)
        want = json.loads((tmp / "ref.json").read_text())
        with native_driver(None, DRIVER) as run:
            stdin = "".join("\t".join([str(tmp / "rs" / f"c{i}"), str(tmp / "cwd"), *c]) + "\n" for i, c in enumerate(cases))
            got_lines = run(stdin.encode()).decode().splitlines()
        unesc = lambda s: re.sub(r"\\(.)", lambda m: "\n" if m.group(1) == "n" else m.group(1), s)  # noqa: E731
        ok = 0
        for i, (w, line) in enumerate(zip(want, got_lines)):
            o, so, se, hk = line.split("\t")
            g = dict(outcome=unesc(o), stdout=unesc(so), stderr=unesc(se), hooked=hk == "true")
            bad = [k for k in ("outcome", "stdout", "stderr", "hooked") if g[k] != w[k]]
            pf = sorted(p.name for p in (tmp / "py" / f"c{i}").iterdir())
            rf = sorted(p.name for p in (tmp / "rs" / f"c{i}").iterdir())
            if pf != rf:
                bad.append(f"files {pf} != {rf}")
            nbytes = 0
            for name in pf if pf == rf else []:
                a, b = (tmp / s / f"c{i}" / name for s in ("py", "rs"))
                ra = gzip.decompress(a.read_bytes()) if name.endswith(".gz") else a.read_bytes()
                rb = gzip.decompress(b.read_bytes()) if name.endswith(".gz") else b.read_bytes()
                nbytes += len(ra)
                if ra != rb:
                    bad.append(f"{name} differs")
            print(f"case {i} {cases[i]}: {w['outcome'][:70]} files={len(pf)} bytes={nbytes}", "OK" if not bad else f"MISMATCH {bad}")
            if bad:
                for k in ("outcome", "stdout", "stderr"):
                    if g[k] != w[k]:
                        i0 = next((j for j, (x, y) in enumerate(zip(w[k], g[k])) if x != y), min(len(w[k]), len(g[k]))); print(f"  {k} @{i0} py={w[k][max(0, i0 - 150):i0 + 250]!r}\n  {k} @{i0} rs={g[k][max(0, i0 - 150):i0 + 250]!r}")
            ok += not bad
        print(f"{ok}/{len(cases)} identical")
        sys.exit(0 if ok == len(cases) and len(got_lines) == len(cases) else 1)


if __name__ == "__main__":
    main()
