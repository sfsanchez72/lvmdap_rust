"""Console replay of the lvm-dap-outdate binary (src/bin/lvm-dap-outdate.rs) against the pinned
dap_v120._main executed in-process, for the cases that need no fit:
- -h at COLUMNS 80 and 100;
- the argparse errors (missing positionals, bad float64 positional, bad choice, bad int64, ambiguous prefix,
  unrecognized argument);
- --input-fmt cube, the NotImplementedError through `_no_traceback` (str(value) on stdout, status 1) and, with
  --debug, the traceback (status 1; its final line).
The process runs with the same working directory as `CWD`, so the help's "Defaults to '<cwd>'" matches.
Compared: exit status, stdout, and stderr (the final line for tracebacks).
The fitting paths are covered by tests/extra/check_dap_v120_main.py.
Usage: check_dap_v120_cli.py REF BINARY
"""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from check_dap_v120_main import v120_namespace


def main():
    ref, exe = sys.argv[1], os.path.abspath(sys.argv[2])
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.path.realpath(tmp)
        lg, _ = v120_namespace(ref, cwd=cwd)
        cases = [(["-h"], 80), (["-h"], 100), ([], 80), (["s.txt", "r.fits", "abc", "lab"], 80),
                 (["s.txt", "r.fits", "0.01", "lab", "--ext-curve", "XYZ"], 80), (["s.txt", "r.fits", "0.01", "lab", "--plot", "1.5"], 80),
                 (["s.txt", "r.fits", "0.01", "lab", "--s", "1"], 80), (["s.txt", "r.fits", "0.01", "lab", "--bogus"], 80),
                 (["s.txt", "r.fits", "0.01", "lab", "--input-fmt", "cube"], 80),
                 (["s.txt", "r.fits", "0.01", "lab", "--input-fmt", "cube", "-d"], 80)]
        home = os.getcwd()
        for argv, cols in cases:
            os.environ["COLUMNS"] = str(cols)
            sys.argv[0] = "lvm-dap-outdate"
            out, err = io.StringIO(), io.StringIO()
            hook0 = sys.excepthook
            os.chdir(cwd)
            status, tb_last = 0, None
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), np.errstate(all="ignore"):
                    lg["_main"](list(argv))
            except SystemExit as ex:
                status = ex.code
            except Exception as ex:
                status = 1
                if sys.excepthook is lg["_no_traceback"]:
                    out.write(f"{ex}\n")
                else:
                    tb_last = f"{type(ex).__name__}: {ex}"
            finally:
                os.chdir(home)
                sys.excepthook = hook0
            p = subprocess.run([exe, *argv], cwd=cwd, capture_output=True, text=True, env=dict(os.environ, COLUMNS=str(cols)))
            want_err = err.getvalue() if tb_last is None else tb_last + "\n"
            got_err = p.stderr if tb_last is None else (p.stderr.strip().splitlines() or [""])[-1] + "\n"
            msgs = []
            if p.returncode != status: msgs.append(f"status py {status} rs {p.returncode}")
            if p.stdout != out.getvalue(): msgs.append(f"stdout py {out.getvalue()[:300]!r} rs {p.stdout[:300]!r}")
            if got_err != want_err: msgs.append(f"stderr py {want_err[:300]!r} rs {got_err[:300]!r}")
            if msgs:
                bad += 1; print(f"{argv} COLUMNS={cols}: MISMATCH\n  " + "\n  ".join(msgs))
            else:
                print(f"{argv} COLUMNS={cols}: status {status}, identical")
    print(f"lvm-dap-outdate console: {len(cases)} cases, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
