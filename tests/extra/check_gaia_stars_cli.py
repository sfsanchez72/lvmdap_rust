#!/usr/bin/env python3
"""The `lvm-dap-gaia-stars` binary against the pinned console entry point (`lvmdap._cmdline.gaia_stars:main`).

Both run as processes with the real clock, sleep, uuid4 and datetime, so the Python side never goes online.
- Cache: a cache directory is seeded once for the four binned SFrames (the stubbed Python prefetch of
  check_gaia_stars_prefetch.py) and copied for each side.
- Runs: cache hits (`--jobs 1`, and the default `--jobs 2` with one frame), `--gaia-offline` misses (failed
  rows), argparse help at several `COLUMNS` and errors, and an uncaught exception (no frames).
- Compared: exit status, stdout, stderr (argparse text; for an exception, the final traceback line), the
  manifest with its `seconds` column (wall-clock timing) blanked, and the cache files (bytes).
- A query to a closed local port (no internet) runs on both sides: same retries, status, output, manifest
  (seconds blanked) and files. The live archive is compared by check_gaia_tap_live.py.

usage: python3 check_gaia_stars_cli.py REF
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from check_gaia_stars_prefetch import ROOT, RUNNER  # noqa: E402
from check_gen_output_model_cli import build as _build  # noqa: E402,F401
import check_gen_output_model_cli as gom_cli  # noqa: E402

PROG = "lvm-dap-gaia-stars"
# The Python side must never reach the archive: any connection attempt aborts the run (BaseException, so no
# `except Exception` turns it into a failed manifest row) and fails the test.
NO_NET = ("import socket\nclass NetworkBlocked(BaseException): pass\n"
          "def _blocked(*a, **k): raise NetworkBlocked('network access blocked by the test')\n"
          "socket.socket.connect = _blocked; socket.create_connection = _blocked; socket.getaddrinfo = _blocked\n")


def build():
    gom_cli.PROG = PROG
    gom_cli.FEATURES = "openblas64 tap"
    return gom_cli.build()


def blank_seconds(text):
    out = []
    for i, line in enumerate(text.split("\r\n")):
        f = line.split(",")
        if i > 0 and len(f) > 5:  # fields 0-5 precede the only quoted field (error)
            f[5] = "<s>"
        out.append(",".join(f))
    return "\r\n".join(out)


def main():
    ref = sys.argv[1]
    exe, ldpath = build()
    tmp = Path(tempfile.mkdtemp(prefix="gaia_cli_", dir=os.environ.get("TMPDIR")))
    frames = sorted(ROOT.glob("*/*/*/lvmSFrame-bin-*.fits"))
    fdir = tmp / "frames"; fdir.mkdir()
    for f in frames:
        os.symlink(f, fdir / f.name)
    (fdir / "lvmSFrame-junk.fits").write_bytes(b"not a FITS file\n")
    (tmp / "empty").mkdir()
    seed = tmp / "seed"
    (tmp / "runner.py").write_text(RUNNER)
    spec = dict(argv=["prefetch", str(fdir), "--jobs", "1", "--pause", "0", "--gaia-cache-dir", str(seed)], here=str(HERE), seed=1,
                answers=str(tmp / "answers.txt"), tapfail=False)
    (tmp / "spec.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, "-W", "ignore::DeprecationWarning", str(tmp / "runner.py"), ref, str(tmp / "spec.json")],
                       capture_output=True, text=True)
    assert "RC 1" in r.stdout, r.stdout + r.stderr
    # every real exposure must be cached, or the Python runs below would need the archive
    for f in frames:
        from astropy.io import fits
        e = fits.getheader(f)["EXPOSURE"]
        assert f"{e} query " in r.stdout and list(seed.glob(f"{e:08d}_g16.0_*_gaia.ecsv")), (e, r.stdout)
    (seed / "prefetch.csv").unlink()
    cases = [
        ("hits", ["prefetch", str(fdir), "--jobs", "1", "--pause", "0.2", "--gaia-cache-dir", "{C}"], 80),
        ("hits_again", ["prefetch", str(fdir), "--jobs", "1", "--pause", "0", "--gaia-cache-dir", "{C}", "--retry-failed"], 80),
        ("default_jobs_one_frame", ["prefetch", str(frames[2]), "--gaia-cache-dir", "{C}"], 80),
        ("subset", ["prefetch", str(frames[0]), str(frames[3]), "--jobs", "1", "--pause", "0", "--gaia-radius", "0.2",
                    "--gaia-star-gmax", "15", "--gaia-cache-dir", "{C}", "--manifest", "{C}/sub/m.csv"], 80),
        ("offline_miss", ["prefetch", str(fdir), "--jobs", "1", "--pause", "0", "--gaia-offline", "--gaia-star-gmax", "17",
                          "--gaia-cache-dir", "{C}"], 80),
        ("help", ["-h"], 80), ("help_60", ["--help"], 60), ("sub_help", ["prefetch", "--help"], 80), ("sub_help_100", ["prefetch", "-h"], 100),
        ("no_command", [], 80), ("bad_choice", ["report"], 80), ("bad_pause", ["prefetch", "x", "--pause", "-0.5"], 80),
        ("conflict", ["prefetch", "x", "--gaia-offline", "--gaia-refresh"], 80), ("unknown", ["prefetch", "x", "--nope"], 80),
        ("no_frames", ["prefetch", str(tmp / "empty"), "--gaia-cache-dir", "{C}"], 80),
    ]
    bad = 0
    dirs = {s: tmp / s for s in ("py", "rs")}
    for d in dirs.values():
        shutil.copytree(seed, d)
    for name, argv, cols in cases:
        res = {}
        for side, d in dirs.items():
            a = [x.replace("{C}", str(d)) for x in argv]
            env = dict(os.environ, COLUMNS=str(cols), OPENBLAS_NUM_THREADS="1", PYTHONPATH=ref, LD_LIBRARY_PATH=ldpath)
            if side == "py":
                cmd = [sys.executable, "-W", "ignore::DeprecationWarning", "-c", NO_NET +
                       f"import sys; sys.argv[0] = {PROG!r}; from lvmdap._cmdline.gaia_stars import main; raise SystemExit(main())", *a]
            else:
                cmd = [str(exe), *a]
            p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=tmp)
            err = p.stderr
            if "NetworkBlocked" in err:
                print(f"{name}: the Python reference tried to reach the network; the case is invalid"); sys.exit(1)
            if "Traceback" in err or (side == "rs" and p.returncode == 1 and err and not err.startswith("usage")):
                err = (err.strip().splitlines() or [""])[-1] + "\n"
            res[side] = (p.returncode, p.stdout.replace(str(d), "<D>"), err.replace(str(d), "<D>"))
        if res["py"] != res["rs"]:
            bad += 1
            print(f"{name}: MISMATCH\n  py {res['py']!r:.600}\n  rs {res['rs']!r:.600}")
        else:
            print(f"{name}: identical (status {res['py'][0]}, {len(res['py'][1].splitlines())} stdout lines)")
    nfiles = 0
    pf = sorted(p.relative_to(dirs["py"]) for p in dirs["py"].rglob("*") if p.is_file())
    rf = sorted(p.relative_to(dirs["rs"]) for p in dirs["rs"].rglob("*") if p.is_file())
    if pf != rf:
        bad += 1; print("file listing differs", pf, rf)
    for rel in pf if pf == rf else []:
        nfiles += 1
        a, b = (dirs["py"] / rel).read_bytes(), (dirs["rs"] / rel).read_bytes()
        if rel.suffix == ".csv":
            a, b = blank_seconds(a.decode()).encode(), blank_seconds(b.decode()).encode()
        if a != b:
            bad += 1; print(f"file {rel} differs"); [print("  py", x, "\n  rs", y) for x, y in zip(a.split(b"\r\n"), b.split(b"\r\n")) if x != y]
    # a query that cannot connect: a closed local port (no internet). Both sides retry (1 s and 2 s pauses) and record
    # the URLError in the manifest; Python runs without the socket guard for this case only.
    qres = {}
    for side in ("py", "rs"):
        q = tmp / f"q_{side}"
        a = ["prefetch", str(frames[1]), "--gaia-cache-dir", str(q), "--gaia-star-gmax", "12.5", "--gaia-tap-url",
             "http://127.0.0.1:9/tap", "--gaia-timeout", "5"]
        env = dict(os.environ, COLUMNS="80", OPENBLAS_NUM_THREADS="1", PYTHONPATH=ref, LD_LIBRARY_PATH=ldpath)
        cmd = ([sys.executable, "-W", "ignore::DeprecationWarning", "-c",
                f"import sys; sys.argv[0] = {PROG!r}; from lvmdap._cmdline.gaia_stars import main; raise SystemExit(main())", *a]
               if side == "py" else [str(exe), *a])
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=tmp)
        man = (q / "prefetch.csv").read_bytes().decode() if (q / "prefetch.csv").is_file() else None
        qres[side] = (p.returncode, p.stdout.replace(str(q), "<Q>"), p.stderr.replace(str(q), "<Q>"),
                      blank_seconds(man.replace(str(q), "<Q>")) if man else None, sorted(x.name for x in q.rglob("*")))
    refusal = qres["py"] == qres["rs"]
    if not refusal:
        bad += 1; print(f"connection-refused query: MISMATCH\n  py {qres['py']!r:.900}\n  rs {qres['rs']!r:.900}")
    shutil.rmtree(tmp)
    print(f"lvm-dap-gaia-stars binary: {len(cases)} runs identical to the console entry point ({nfiles} files compared, manifest "
          f"seconds blanked){'' if bad == 0 else ' -- DIFFER'}; refused-connection query {'identical' if refusal else 'DIFFERS'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
