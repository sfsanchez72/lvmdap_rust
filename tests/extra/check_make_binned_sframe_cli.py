"""Replay the cmdline_tools/make_binned_sframe.py script (`from lvmdap._cmdline.bin_frame import main; main()`)
against the Rust lvm-dap-bin-frame binary run under the same name. argparse takes prog from basename(argv[0]),
so the binary is invoked through a symlink named make_binned_sframe.py.

Inputs:
- a reduced copy of the real unbinned frame 4297 (all HDUs and the full SLITMAP; 2-D images and WAVE cut to
  their first 200 wavelength columns; the owner frame is opened read-only and the copy is written to a scratch
  directory);
- the binned SFrame 6109, which the layout check refuses.
Both sides run as subprocesses with COLUMNS=80 and identical argument vectors.
Cases: default radius, --hex-radius 1 and 3 (abbreviated, '=' form), radius 0 (parser.error), an invalid value,
missing positionals, -h, the binned-frame refusal, and a missing input (traceback, status 1).
Compared: the status; stdout and stderr with the output directories normalised (tracebacks by their last
line); the written FITS files byte for byte.

usage: python3 check_make_binned_sframe_cli.py REF UNBINNED.fits BINNED.fits
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[2]
NAME = "make_binned_sframe.py"


def build():
    import scipy
    lib, = (Path(np.__file__).resolve().parents[1] / "numpy.libs").glob("libscipy_openblas64_*.so")
    slib, = (Path(scipy.__file__).resolve().parents[1] / "scipy.libs").glob("libscipy_openblas-*.so")
    links = ROOT / "target/openblas-links"
    links.mkdir(parents=True, exist_ok=True)
    for name, target in (("libscipy_openblas64_.so", lib), ("libscipy_openblas.so", slib)):
        (links / name).unlink(missing_ok=True)
        (links / name).symlink_to(target)
    subprocess.run(["cargo", "rustc", "--release", "--locked", "--offline", "--features", "openblas64", "--bin",
                    "lvm-dap-bin-frame", "--", "-L", f"native={links}"], cwd=ROOT, check=True)
    return ROOT / "target/release/lvm-dap-bin-frame", f"{lib.parent}:{slib.parent}"


def reduce(src, dst, ncol=200):
    with fits.open(src, memmap=True) as f:
        out = []
        for h in f:
            if isinstance(h, (fits.PrimaryHDU, fits.ImageHDU)) and h.data is not None and h.data.ndim in (1, 2):
                d = h.data[..., :ncol]
                out.append(type(h)(np.ascontiguousarray(d), header=h.header.copy()))
            else:
                out.append(h.copy())
        fits.HDUList(out).writeto(dst)


def main():
    ref, unbinned, binned = sys.argv[1:4]
    exe, ldpath = build()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        u = tmp / "in" / Path(unbinned).name
        u.parent.mkdir()
        reduce(unbinned, u)
        link = tmp / "bin" / NAME
        link.parent.mkdir()
        link.symlink_to(exe)
        cases = [["{U}", "{O}"], ["{U}", "{O}", "--hex", "1"], ["--hex-radius=3", "{U}", "{O}"],
                 ["{U}", "{O}", "--hex-radius", "0"], ["{U}", "{O}", "--hex-radius", "x"], ["{U}"], [], ["-h"],
                 ["{B}", "{O}"], [str(tmp / "missing.fits"), "{O}"]]
        env = dict(os.environ, COLUMNS="80", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        ok = 0
        for k, c in enumerate(cases):
            res = {}
            for side in ("py", "rs"):
                o = tmp / f"{side}{k}"
                argv = [a.replace("{U}", str(u)).replace("{B}", binned).replace("{O}", str(o)) for a in c]
                if side == "py":
                    cmd = [sys.executable, "-B", "-s", str(Path(ref) / "cmdline_tools" / NAME), *argv]
                    e = dict(env, PYTHONPATH=ref)
                else:
                    cmd = [str(link), *argv]
                    e = dict(env, LD_LIBRARY_PATH=ldpath)
                p = subprocess.run(cmd, env=e, capture_output=True, text=True, cwd=tmp)
                files = {x.name: x.read_bytes() for x in sorted(o.iterdir())} if o.is_dir() else None
                norm = lambda s: s.replace(str(o), "<OUT>")  # noqa: E731
                res[side] = (p.returncode, norm(p.stdout), norm(p.stderr), files)
            (pc, po, pe, pf), (rc, ro, re_, rf) = res["py"], res["rs"]
            bad = []
            if pc != rc:
                bad.append(f"status {pc} != {rc}")
            if po != ro:
                bad.append(f"stdout {po[-200:]!r} != {ro[-200:]!r}")
            if "Traceback" in pe:
                if pe.strip().splitlines()[-1].split(":")[0] != (re_.strip().splitlines() or [""])[-1].split(":")[0]:
                    bad.append(f"traceback {pe.strip().splitlines()[-1]!r} != {re_.strip()!r}")
            elif pe != re_:
                bad.append(f"stderr {pe[-300:]!r} != {re_[-300:]!r}")
            if pf != rf:
                bad.append(f"files {None if pf is None else sorted(pf)} vs {None if rf is None else sorted(rf)}")
            n = sum(len(v) for v in (pf or {}).values())
            print(f"case {k} {c}: status={pc} files={len(pf or {})} bytes={n}", "OK" if not bad else f"MISMATCH {bad}")
            ok += not bad
        print(f"{ok}/{len(cases)} identical")
        sys.exit(0 if ok == len(cases) else 1)


if __name__ == "__main__":
    main()
