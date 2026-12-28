"""Replay the lvm-dap-preprocess-muse console script (lvmdap._cmdline.preprocess_muse:_main) against the pinned
reference. The script runs the release binary (target/release/lvm-dap-preprocess-muse) and the reference console
wrapper (`sys.exit(_main())`, run in the lvmdap-2.1.5 env, $MPL_PYTHON) as subprocesses. They get the same
arguments, COLUMNS=80, prog 'lvm-dap-preprocess-muse', and working directories with identical contents.
Inputs are the CS/cube files of check_preprocess_muse.py (real spectra of the four binned SFrames).
Cases:
- a CS run and a cube run;
- a hooked exception (sigma below FWHM_MUSE, so str(value) goes to stdout, status 1);
- the same exception with --debug (traceback; its last line is compared);
- -h, a bad choice, and an unrecognized argument.
Compared: the exit status, stdout, and the written files decompressed byte for byte. stderr is compared in full
for argparse exits and by its last line for tracebacks; tqdm bars are excluded.

usage: python3 check_preprocess_muse_cli.py REF
"""
import gzip
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import check_preprocess_muse as base

ROOT = Path(__file__).resolve().parents[2]
PROG = "lvm-dap-preprocess-muse"


def main():
    ref = sys.argv[1]
    subprocess.run(["cargo", "build", "--release", "--locked", "--offline", "--bin", PROG], cwd=ROOT, check=True)
    exe = ROOT / "target/release" / PROG
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        sl = [base.slice_rows(p, s0) for p, s0 in zip(base.FRAMES, (5400, 6200, 2000, 9000))]
        cs = tmp / "IN_cs"
        cs.mkdir()
        base.write_cs(cs / "CS.LMC_a.RSS.fits.gz", sl[2][0], sl[2][1], sl[2][2], sl[2][3], extra=True)
        base.write_cs(cs / "CS.LMC_b.RSS.fits.gz", sl[0][0].astype(np.float64), sl[0][1], sl[0][2], sl[0][3])
        cu = tmp / "IN_cube"
        cu.mkdir()
        base.write_cube(cu / "LMC_q.cube.fits.gz", sl[1][0], sl[1][1], sl[1][2], sl[1][3])
        cases = [
            ["-i", "../../IN_cs", "-o", "."],
            ["--input-path=../../IN_cube", "-o", ".", "-t", "cube", "--sigma-inst", "5"],
            ["-i", "../../IN_cs", "-o", ".", "--sigma-inst", "1.5"],
            ["-i", "../../IN_cs", "-o", ".", "--sigma-inst", "1.5", "-d"],
            ["-h"],
            ["-t", "cubes"],
            ["--sigma", "6", "--extra"],
        ]
        env = dict(os.environ, COLUMNS="80", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", PYTHONPATH=ref)
        wrapper = (f"import sys; sys.argv[0] = {PROG!r}; from lvmdap._cmdline.preprocess_muse import _main; "
                   "sys.exit(_main())")
        ok = 0
        for i, argv in enumerate(cases):
            res = {}
            for side in ("py", "rs"):
                wd = tmp / side / f"c{i}"
                wd.mkdir(parents=True)
                if side == "py":
                    cmd = [base.PY, "-B", "-s", "-W", "ignore", "-c", wrapper, *argv]
                    e = env
                else:
                    cmd = [str(exe), *argv]
                    e = {k: v for k, v in env.items() if k != "PYTHONPATH"}
                # help text shows CWD: run -h in a shared directory name
                cwd = tmp / "common" if argv == ["-h"] else wd
                cwd.mkdir(exist_ok=True)
                p = subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True)
                files = sorted(x.name for x in wd.iterdir())
                data = {n: gzip.decompress((wd / n).read_bytes()) if n.endswith(".gz") else (wd / n).read_bytes() for n in files}
                res[side] = (p.returncode, p.stdout, p.stderr, data)
            (pc, po, pe, pd), (rc, ro, re_, rd) = res["py"], res["rs"]
            bad = []
            if pc != rc:
                bad.append(f"status {pc} != {rc}")
            if po != ro:
                bad.append(f"stdout {po[-300:]!r} != {ro[-300:]!r}")
            if pc == 2 or argv == ["-h"]:
                if pe != re_:
                    bad.append(f"stderr {pe!r} != {re_!r}")
            elif pc == 1 and "Traceback" in pe:
                if pe.strip().splitlines()[-1] != (re_.strip().splitlines() or [""])[-1]:
                    bad.append(f"traceback {pe.strip().splitlines()[-1]!r} != {re_.strip()!r}")
            if sorted(pd) != sorted(rd) or any(pd[k] != rd[k] for k in pd):
                bad.append(f"files {sorted(pd)} vs {sorted(rd)}")
            nbytes = sum(len(v) for v in pd.values())
            print(f"case {i} {argv}: status={pc} files={len(pd)} bytes={nbytes}", "OK" if not bad else f"MISMATCH {bad}")
            ok += not bad
        print(f"{ok}/{len(cases)} identical")
        sys.exit(0 if ok == len(cases) else 1)


if __name__ == "__main__":
    main()
