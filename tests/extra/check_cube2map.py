"""`lvmdap._cmdline.cube2map._main` (lvm-dap-cube2map) vs the Rust `lvm-dap-cube2map` binary (src/cube2map.rs).

Inputs (owner decision for missing inputs: verified with synthetic data): MUSE-format cubes built from the LVM cubes
the pinned lvm-dap-3dcube-gen reconstructed from binned SFrames (6109, 9379): HDU 1 'DATA' holds the float32 flux
of a 5300-5700 A crop with a MUSE-style header (CD matrix, CD3_3, CTYPE3 AWAV, FK5/EQUINOX, DATE-OBS/MJD-OBS,
CSYER), HDU 2 'STAT' holds 1/sqrt(IVAR), the primary holds OBJECT. Variants: a PC/CDELT header with integer CRVAL3,
CD3_3 and CRPIX3, float64 data, a fully NaN spaxel row, a long input name (CONTINUE card), a name with '.fits' twice, and
CTYPE1/CTYPE2 pairs WCSLIB rejects (unmatched, inconsistent) or accepts in other orders.

Each case runs the pinned `_main` as a subprocess (matplotlib, imported but unused, is stubbed after astropy is imported, so astropy's
optional-dependency probe sees the real environment) and the Rust binary
with the same argv, working directory and COLUMNS=80. Compared: exit status, stdout, the warnings (category and
message; Python adds the source location), and the decompressed output file bytes.

usage: check_cube2map.py REF CUBE.fits [CUBE.fits ...]
"""
import gzip
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REF = sys.argv[1]
CUBES = sys.argv[2:]
sys.path.insert(0, REF)
from astropy.io import fits  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "target" / "release" / "lvm-dap-cube2map"
WORK = Path(os.environ.get("TMPDIR", "/tmp")) / "check_cube2map"
PY = (f"import sys, types, astropy.time, astropy.io.fits, astropy.wcs; m = types.ModuleType('matplotlib'); m.pyplot = types.ModuleType('matplotlib.pyplot'); "
      f"sys.modules['matplotlib'] = m; sys.modules['matplotlib.pyplot'] = m.pyplot; sys.path.insert(0, {REF!r}); "
      f"sys.argv[0] = 'lvm-dap-cube2map'; from lvmdap._cmdline.cube2map import _main; _main()")


def muse(src, dst, edit=None, f64=False, nan_row=False):
    with fits.open(src) as h:
        w = h["WAVE"].data
        sel = (w >= 5300) & (w <= 5700)
        i0 = int(np.argmax(sel))
        flux = np.array(h["FLUX"].data[sel], dtype=np.float64 if f64 else np.float32)
        iv = np.array(h["IVAR"].data[sel], dtype=np.float64)
        fh = h["FLUX"].header
        obj = h[0].header.get("OBJECT", "LVM field")
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.where(iv > 0, 1.0 / np.sqrt(iv), np.nan).astype(flux.dtype)
    if nan_row:
        flux[:, 7, :] = np.nan
    hd = fits.Header()
    for k, v in [("CRPIX1", fh["CRPIX1"]), ("CRPIX2", fh["CRPIX2"]), ("CD1_1", fh["CDELT1"]), ("CD1_2", 0.0),
                 ("CD2_1", 0.0), ("CD2_2", fh["CDELT2"]), ("CUNIT1", "deg"), ("CUNIT2", "deg"), ("CTYPE1", "RA---TAN"),
                 ("CTYPE2", "DEC--TAN"), ("CSYER1", 1.4e-05), ("CSYER2", 1.4e-05), ("CRVAL1", fh["CRVAL1"]),
                 ("CRVAL2", fh["CRVAL2"]), ("CTYPE3", "AWAV"), ("CUNIT3", "Angstrom"), ("CD3_3", fh["CDELT3"]),
                 ("CRPIX3", 1.0), ("CRVAL3", float(fh["CRVAL3"]) + i0 * float(fh["CDELT3"])), ("CRDER3", 0.026),
                 ("CD1_3", 0.0), ("CD2_3", 0.0), ("CD3_1", 0.0), ("CD3_2", 0.0), ("RADESYS", "FK5"),
                 ("EQUINOX", 2000.0), ("MJD-OBS", 60222.13456), ("DATE-OBS", "2023-09-21T03:13:45.984"),
                 ("SPECSYS", "BARYCENT"), ("BUNIT", "10**(-20)*erg/s/cm**2/Angstrom")]:
        hd[k] = v
    if edit:
        edit(hd)
    p = fits.PrimaryHDU()
    p.header["OBJECT"] = obj
    fits.HDUList([p, fits.ImageHDU(flux, header=hd, name="DATA"), fits.ImageHDU(err, name="STAT")]).writeto(dst, overwrite=True)


def pc_ints(h):
    for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2", "CD1_3", "CD2_3", "CD3_1", "CD3_2"):
        del h[k]
    h["CDELT1"], h["CDELT2"] = -0.0131749918815, 0.0131749918815
    h["PC1_1"], h["PC1_2"], h["PC2_1"], h["PC2_2"] = 0.8, -0.6, 0.6, 0.8
    h["CRVAL3"], h["CD3_3"], h["CRPIX3"] = 5300, 1, 1
    del h["MJD-OBS"]


def warn_lines(stderr):
    out = []
    for ln in stderr.splitlines():
        m = re.match(r"^\S.*?:\d+: (\w+Warning): (.*)$", ln) or re.match(r"^(\w+Warning): (.*)$", ln)
        if m:
            out.append(f"{m.group(1)}: {m.group(2)}")
    return out


def run(cmd, cwd, env):
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def main():
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    cubes = []
    for c in CUBES:
        tag = re.search(r"(\d{4})", Path(c).name).group(1)
        base = WORK / f"muse_{tag}.fits"
        muse(c, base)
        cubes.append(base)
    first = cubes[0]
    extra = {
        "pc_ints": WORK / "muse_pcint.fits", "f64": WORK / "muse_f64.fits", "nanrow": WORK / "muse_nanrow.fits",
        "long": WORK / ("muse_" + "long_name_" * 8 + "cube.fits"), "twice": WORK / "a.fits.b.fits",
        "nocd33": WORK / "muse_nocd33.fits", "noobject": WORK / "muse_noobject.fits",
    }
    muse(CUBES[0], extra["pc_ints"], pc_ints)
    muse(CUBES[0], extra["f64"], f64=True)
    muse(CUBES[0], extra["nanrow"], nan_row=True)
    muse(CUBES[0], extra["long"])
    muse(CUBES[0], extra["twice"])
    muse(CUBES[0], extra["nocd33"], lambda h: h.remove("CD3_3"))
    muse(CUBES[0], extra["noobject"])
    with fits.open(extra["noobject"], mode="update") as h:
        del h[0].header["OBJECT"]
    ctypes = {"lng_only": ("RA---TAN", None), "lat_only": (None, "DEC--TAN"), "glat": ("RA---TAN", "GLAT-TAN"),
              "proj": ("RA---TAN", "DEC--SIN"), "two_ra": ("RA---TAN", "RA---TAN"), "dec_first": ("DEC--TAN", "RA---ZEA"),
              "galactic": ("GLON-TAN", "DEC--TAN"), "swapped": ("DEC--TAN", "RA---TAN")}
    for k, (c1, c2) in ctypes.items():
        def edit(h, c1=c1, c2=c2):
            for key, v in (("CTYPE1", c1), ("CTYPE2", c2)):
                if v is None:
                    del h[key]
                else:
                    h[key] = v
        extra["ct_" + k] = WORK / f"muse_ct_{k}.fits"
        muse(CUBES[0], extra["ct_" + k], edit)
    (WORK / "outdir").mkdir()
    cases = []
    for c in cubes:
        cases += [[str(c)], [str(c), "-w", "5400.25", "5600.75"], [str(c), "-w", "1000", "1100"]]
    cases += [[str(first), "-w", "5650", "9000"], [str(extra["pc_ints"])], [str(extra["pc_ints"]), "-w", "5310", "5320.5"],
              [str(extra["f64"])], [str(extra["f64"]), "-w", "100", "200"], [str(extra["nanrow"])],
              [str(extra["long"]), "-o", str(WORK / "outdir")], [str(extra["twice"]), "--output-path", "outdir"],
              [str(first), "-v", "-w", "5455.9", "5544.1"], [str(first), "-d"], [str(first), "-d", "-w", "5400", "5500"],
              [str(WORK / "missing.fits")], [str(extra["nocd33"])], [str(extra["noobject"])],
              [str(first), "-w", "nan", "5550"], [str(first), "-w", "-inf", "5550"], [str(first), "-o", str(WORK / "nodir")],
              *[[str(extra["ct_" + k])] for k in ctypes],
              ["-h"], [], [str(first), "-w", "abc", "1"], [str(first), "-w", "1"], [str(first), "--bogus"],
              [str(first), "extra_positional"]]
    env = dict(os.environ, COLUMNS="80", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONWARNINGS", None)
    env["PATH"] = str(Path(sys.executable).parent) + ":" + env.get("PATH", "")
    n_ok = 0
    for i, argv in enumerate(cases):
        for f in list(WORK.glob("*.map.fits.gz")) + list((WORK / "outdir").glob("*.map.fits.gz")):
            f.unlink()
        py = run([sys.executable, "-c", PY, *argv], WORK, env)
        py_out = {f.name: gzip.decompress(f.read_bytes()) for f in WORK.glob("*.map.fits.gz")}
        py_out.update({"outdir/" + f.name: gzip.decompress(f.read_bytes()) for f in (WORK / "outdir").glob("*.map.fits.gz")})
        for f in list(WORK.glob("*.map.fits.gz")) + list((WORK / "outdir").glob("*.map.fits.gz")):
            f.unlink()
        rs = run([str(BIN), *argv], WORK, env)
        rs_out = {f.name: gzip.decompress(f.read_bytes()) for f in WORK.glob("*.map.fits.gz")}
        rs_out.update({"outdir/" + f.name: gzip.decompress(f.read_bytes()) for f in (WORK / "outdir").glob("*.map.fits.gz")})
        problems = []
        if py[0] != rs[0]:
            problems.append(f"exit {py[0]} vs {rs[0]}")
        if py[1] != rs[1]:
            problems.append(f"stdout {py[1]!r} vs {rs[1]!r}")
        pw, rw = warn_lines(py[2]), warn_lines(rs[2])
        if pw != rw:
            problems.append(f"warnings {pw} vs {rw}")
        if py[0] == 2 and py[2] != rs[2]:
            problems.append(f"stderr {py[2]!r} vs {rs[2]!r}")
        if sorted(py_out) != sorted(rs_out):
            problems.append(f"outputs {sorted(py_out)} vs {sorted(rs_out)}")
        else:
            for k in py_out:
                if py_out[k] != rs_out[k]:
                    problems.append(f"{k}: bytes differ")
        label = " ".join(a.replace(str(WORK) + "/", "") for a in argv) or "(no arguments)"
        if problems:
            print(f"FAIL  {label}: {'; '.join(problems)[:1500]}\n  py stderr: {py[2][-600:]!r}\n  rs stderr: {rs[2][-600:]!r}")
        else:
            n_ok += 1
            nbytes = sum(len(v) for v in py_out.values())
            print(f"same  {label}: exit {py[0]}, {len(py_out)} file(s), {nbytes} bytes, warnings {pw}")
    print(f"cube2map: {n_ok}/{len(cases)} identical")
    shutil.rmtree(WORK, ignore_errors=True)
    if n_ok != len(cases):
        raise SystemExit(1)


main()
