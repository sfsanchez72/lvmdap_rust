#!/usr/bin/env python3
"""Console replay of the lvm-dap-gen-out-mod binary (src/bin/lvm-dap-gen-out-mod.rs) against the pinned
gen_output_model._main executed in-process.

Cases: -h at COLUMNS 80 and 100, argparse errors, a real run on the binned 6109 frame with a DAP table made by
dap_v120 (output FITS compared: data bit for bit, header cards except the clock-dependent ones), an AttributeError
through `_no_traceback` (str(value) on stdout, status 1) and the same with --debug (traceback, status 1; its last
line compared).
Compared: exit status, stdout, stderr (the final line for tracebacks) and the output file.

usage: python3 check_gen_output_model_cli.py REF
"""
import contextlib
import gzip
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mpl_stub  # noqa: E402
from check_dap_v120_yaml import FRAME, ROOT, yaml_text  # noqa: E402
from check_gen_output_model import make_dap  # noqa: E402
from check_rsp_single_main import LIB  # noqa: E402

PROG = "lvm-dap-gen-out-mod"
CLOCK_CARDS = {"UNIXTIME", "DATE"}


FEATURES = "openblas64"


def build():
    import scipy
    lib, = (Path(np.__file__).resolve().parents[1] / "numpy.libs").glob("libscipy_openblas64_*.so")
    slib, = (Path(scipy.__file__).resolve().parents[1] / "scipy.libs").glob("libscipy_openblas-*.so")
    links = ROOT / "target/openblas-links"
    links.mkdir(parents=True, exist_ok=True)
    for name, target in (("libscipy_openblas64_.so", lib), ("libscipy_openblas.so", slib)):
        (links / name).unlink(missing_ok=True)
        (links / name).symlink_to(target)
    subprocess.run(["cargo", "rustc", "--release", "--locked", "--offline", "--features", FEATURES, "--bin", PROG,
                    "--", "-L", f"native={links}"], cwd=ROOT, check=True)
    return ROOT / "target/release" / PROG, f"{lib.parent}:{slib.parent}"


def fits_summary(path):
    """(data bytes, header cards without the clock-dependent ones) of the output model."""
    from astropy.io import fits
    with fits.open(path) as h:
        cards = [(c.keyword, str(c.value), c.comment) for c in h[0].header.cards if c.keyword not in CLOCK_CARDS]
        return h[0].data.tobytes(), h[0].data.dtype.str, cards


def main():
    ref = sys.argv[1]
    exe, ldpath = build()
    mpl_stub.install()
    sys.path.insert(0, ref)
    import lvmdap.random_seed as rseed
    import lvmdap._cmdline.dap_v120 as v120
    import lvmdap._cmdline.gen_output_model as gom
    bad = 0
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        cfg = tmp / "auto_ssp_LVM.config"
        cfg.write_text((Path(ref) / "_legacy/auto_ssp_LVM.config").read_text().replace("../_legacy/", ref.rstrip("/") + "/_legacy/"))
        with contextlib.redirect_stdout(io.StringIO()):
            dap = str(make_dap(ref, tmp, v120, rseed, str(cfg), [8, 12], "a"))
        base = {"lvmdap_dir": ref, "rsp-file": LIB["36"], "sigma-inst": 1, "config-file": str(cfg),
                "flux-scale-org": [-1, 1], "ny_range": [8, 12]}
        F = str(FRAME)
        cases = [(["-h"], 80, None), (["-h"], 100, None), ([], 80, None), ([F, dap, "lab", "{Y}base", "--plot", "x"], 80, None),
                 ([F, dap, "run", "{Y}base"], 80, "base"), ([F, dap, "e", "{Y}noorg"], 80, "noorg"),
                 ([F, dap, "e", "{Y}noorg", "-d"], 80, "noorg")]
        home = os.getcwd()
        for ci, (argv, cols, cname) in enumerate(cases):
            dirs = {}
            for side in ("py", "rs"):
                d = tmp / side / str(ci)
                d.mkdir(parents=True)
                (d / "base.yaml").write_text(yaml_text(base))
                (d / "noorg.yaml").write_text(yaml_text({k: x for k, x in base.items() if k != "flux-scale-org"}))
                dirs[side] = d
            os.environ["COLUMNS"] = str(cols)
            sys.argv[0] = PROG
            out, err = io.StringIO(), io.StringIO()
            hook0 = sys.excepthook
            pargv = [a.replace("{Y}", str(dirs["py"]) + "/") + (".yaml" if a.startswith("{Y}") else "") for a in argv]
            os.chdir(dirs["py"])
            status, tb_last = 0, None
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), np.errstate(all="ignore"):
                    gom._main(pargv)
            except SystemExit as ex:
                status = 0 if ex.code is None else ex.code
            except Exception as ex:  # noqa: BLE001
                status = 1
                if sys.excepthook is gom._no_traceback:
                    out.write(f"{ex}\n")
                else:
                    tb_last = f"{type(ex).__name__}: {ex}"
            finally:
                os.chdir(home)
                sys.excepthook = hook0
            rargv = [a.replace("{Y}", str(dirs["rs"]) + "/") + (".yaml" if a.startswith("{Y}") else "") for a in argv]
            p = subprocess.run([str(exe), *rargv], cwd=dirs["rs"], capture_output=True, text=True,
                               env=dict(os.environ, COLUMNS=str(cols), LD_LIBRARY_PATH=ldpath, OPENBLAS_NUM_THREADS="1"))
            want_out = out.getvalue().replace(str(dirs["py"]), "<D>")
            got_out = p.stdout.replace(str(dirs["rs"]), "<D>")
            want_err = err.getvalue() if tb_last is None else tb_last + "\n"
            got_err = p.stderr if tb_last is None else (p.stderr.strip().splitlines() or [""])[-1] + "\n"
            want_err, got_err = want_err.replace(str(dirs["py"]), "<D>"), got_err.replace(str(dirs["rs"]), "<D>")
            msgs = []
            if p.returncode != status:
                msgs.append(f"status py {status} rs {p.returncode}")
            if got_out != want_out:
                msgs.append(f"stdout py {want_out[-300:]!r} rs {got_out[-300:]!r}")
            if got_err != want_err:
                msgs.append(f"stderr py {want_err[:300]!r} rs {got_err[:300]!r}")
            pf, rf = sorted(dirs["py"].glob("*.fits.gz")), sorted(dirs["rs"].glob("*.fits.gz"))
            if [f.name for f in pf] != [f.name for f in rf]:
                msgs.append(f"outputs py {[f.name for f in pf]} rs {[f.name for f in rf]}")
            for a, b in zip(pf, rf):
                sa, sb = fits_summary(a), fits_summary(b)
                if sa[:2] != sb[:2]:
                    msgs.append(f"{a.name}: data differ")
                ca = [(k, v.replace(str(dirs["py"]), "<D>"), c) for k, v, c in sa[2]]
                cb = [(k, v.replace(str(dirs["rs"]), "<D>"), c) for k, v, c in sb[2]]
                if ca != cb:
                    msgs.append(f"{a.name}: header differs {[x for x in zip(ca, cb) if x[0] != x[1]][:3]}")
            if msgs:
                bad += 1
                print(f"{argv[2:] if len(argv) > 2 else argv} COLUMNS={cols}: MISMATCH\n  " + "\n  ".join(msgs))
            else:
                print(f"case {ci} COLUMNS={cols}: status {status}, {len(pf)} output file(s), identical")
    print(f"{PROG} console: {len(cases)} cases, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
