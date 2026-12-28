#!/usr/bin/env python3
"""Replay of `lvmdap/_cmdline/gaia_stars.py` main/prefetch/prefetch_frame against gaia_stars_cmd::gaia_stars_main.

Python runs the pinned `main(['prefetch', ...])` in a subprocess with its real ProcessPoolExecutor (fork, --jobs 1),
so prefetch_frame and acquire run in the worker process exactly as shipped. Each process gets its own stubs, and
the Rust driver repeats them with the same formulas:
- the parent's `perf_counter` and `sleep` (the submission pause; the sleep arguments are logged);
- the worker's `perf_counter`, `datetime.now`, `uuid4` (one counter: CACHEID, then atomic_write's temporary
  name) and the Gaia TAP stub (seeded answers, recorded to a file and replayed in order by Rust).
The live Gaia TAP service is out of scope.

Frames: the four binned SFrames, reached through a directory of symlinks (one of them twice), a hard-linked copy
(same exposure, so skipped), a junk `lvmSFrame` file (failed rows), a non-matching file, and direct paths.
The scenarios cover:
- query, then cache hits;
- manifest failures skipped, `--retry-failed` and `--gaia-refresh`;
- an offline miss, TAP failures, and a TOP-n cap warning;
- an explicit nested manifest, `--pause 0`, a manifest with an unknown column, and no frames;
- main(argv): help at 24-130 columns, every argparse error path (required command and paths, invalid choice,
  int/float conversions, expected one argument, ambiguous and abbreviated options, unknown arguments before and
  after the command, `--`, repeated options) and main's own checks (jobs, pause, offline/refresh conflict).
Compared: stdout (progress and `# Gaia TAP` lines), the return code or exception, the pause sleeps, the
UserWarning messages, the manifest bytes, and the cache files (bytes).

usage: python3 check_gaia_stars_prefetch.py REF
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from check_wls import native_driver  # noqa: E402

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
HERE = Path(__file__).parent

RUNNER = r'''
import json, os, re, sys, types
from argparse import Namespace
ref, spec = sys.argv[1], json.load(open(sys.argv[2]))
sys.path.insert(0, ref); sys.path.insert(0, spec["here"])
import numpy as np
from astropy.table import MaskedColumn, Table
import lvmdap.gaia_live as gl
import lvmdap._cmdline.gaia_stars as cmd
from check_gaia_live_split_catalog import enc_col
PARENT = os.getpid()
C = {"pp": 0, "wp": 0, "date": 0, "uuid": 0}
sleeps = []
rng = np.random.default_rng(spec["seed"])
answers = open(spec["answers"], "a")

class TapError(Exception):
    pass

def perf_counter():
    if os.getpid() == PARENT:
        C["pp"] += 1; return 500.0 + 0.75 * C["pp"]
    C["wp"] += 1; return 1000.0 + 0.4321 * C["wp"] * C["wp"]

def sleep(s):
    if os.getpid() == PARENT: sleeps.append(float(s))

class _Now:
    def __init__(self, k): self.k = k
    def isoformat(self):
        k = self.k; return f"2026-12-24T23:{k // 60 % 60:02d}:{k % 60:02d}.{k * 7919 % 1000000:06d}+00:00"

def now(tz):
    C["date"] += 1; return _Now(C["date"])

def uuid4():
    C["uuid"] += 1; return types.SimpleNamespace(hex=f"{0xabc000 + C['uuid']:032x}")

def cone(n, ra, dec):
    ids = rng.choice(np.arange(10**17, 10**17 + 50 * max(n, 1), 7, dtype=np.int64), n, replace=False)
    cols = []
    for k in gl.CONE_COLUMNS:
        if k == "source_id": cols.append(MaskedColumn(ids, name=k))
        elif k == "phot_variable_flag":
            cols.append(MaskedColumn(rng.choice(["VARIABLE", "NOT_AVAILABLE", "CONSTANT"], n), name=k, mask=rng.random(n) < 0.2))
        elif k in ("ra", "dec"): cols.append(MaskedColumn((ra if k == "ra" else dec) + rng.normal(0, 0.1, n), name=k))
        else: cols.append(MaskedColumn(rng.normal(10, 3, n) * 10.0 ** rng.integers(-3, 4, n), name=k, mask=rng.random(n) < 0.1))
    return Table(cols)

def part(columns, ids):
    sel = ids[rng.random(len(ids)) < 0.6]; sel = sel[rng.permutation(len(sel))]
    cols = [MaskedColumn(sel, name="source_id")]
    for k in columns:
        if k == "flags_gspspec":
            cols.append(MaskedColumn(["".join(rng.choice(list("0123456789 "), 41)) for _ in sel], name=k, mask=rng.random(len(sel)) < 0.25))
        else: cols.append(MaskedColumn(rng.normal(0, 1, len(sel)), name=k, mask=rng.random(len(sel)) < 0.2))
    return Table(cols)

def tap(archive, adql, timeout):
    if spec["tapfail"]:
        answers.write("ERR x" + "TapError: HTTP Error 503".encode().hex() + "\n"); answers.flush()
        raise TapError("HTTP Error 503")
    if adql.startswith("SELECT TOP"):
        m = re.search(r"SELECT TOP (\d+) ", adql)
        t = cone(min(int(rng.integers(0, 40)), int(m.group(1))), 0.0, 0.0)
    else:
        m = re.match(r"SELECT (?:DISTINCT )?(.*?) FROM \w+\.(\w+) WHERE source_id IN \((.*)\)$", adql)
        t = part(gl.PARAMETERS[m.group(2)], np.array([int(x) for x in m.group(3).split(",")], dtype=np.int64))
    answers.write(f"TAB {len(t.colnames)}\n" + "".join(enc_col(c, t[c]) for c in t.colnames)); answers.flush()
    return t

gl.tap = tap; gl.sleep = sleep; gl.perf_counter = perf_counter; cmd.perf_counter = perf_counter; cmd.sleep = sleep
gl.datetime = types.SimpleNamespace(now=now); gl.uuid4 = uuid4
sys.argv[0] = "lvm-dap-gaia-stars"
try:
    rc = cmd.main(spec["argv"])
    print(f"RC {rc}", flush=True)
except SystemExit as e:
    print(f"EXIT {e.code}", flush=True)
except Exception as e:
    print(f"EXC {type(e).__name__}: {e}", flush=True)
print("SLEEPS " + ",".join(repr(x) for x in sleeps), flush=True)
'''

DRIVER = r"""
use lvmdap_rs::gaia_live::*; use lvmdap_rs::gaia_stars_cmd::*; use lvmdap_rs::pyfits::Column; use lvmdap_rs::pyyaml_dump::PyVal;
use std::io::Read; use std::collections::VecDeque; use std::cell::RefCell;
fn hexs(s: &str) -> Vec<u8> { (1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect() }
fn hstr(s: &str) -> String { String::from_utf8(hexs(s)).unwrap() }
fn answers(text: &str) -> VecDeque<Result<Vec<GCol>, String>> {
    let mut lines = text.lines(); let mut out = VecDeque::new();
    while let Some(h) = lines.next() {
        if let Some(e) = h.strip_prefix("ERR ") { out.push_back(Err(hstr(e))); continue; }
        let nc: usize = h.strip_prefix("TAB ").unwrap().parse().unwrap();
        let mut t = Vec::new();
        for _ in 0..nc {
            let c: Vec<&str> = lines.next().unwrap().split(' ').collect();
            let n: usize = c[3].parse().unwrap();
            let vl = lines.next().unwrap();
            let v: Vec<&str> = if n == 0 { vec![] } else { vl.split(' ').collect() };
            let m = lines.next().unwrap();
            let mask = if m == "M-" { None } else { Some(m[1..].bytes().map(|b| b == b'1').collect()) };
            let data = match c[2] {
                "bool" => GData::Num(Column::Bool(v.iter().map(|x| *x == "1").collect())),
                "i64" => GData::Num(Column::I64(v.iter().map(|x| x.parse().unwrap()).collect())),
                "f64" => GData::Num(Column::F64(v.iter().map(|x| f64::from_bits(u64::from_str_radix(x, 16).unwrap())).collect())),
                "bytes" => GData::Bytes(v.iter().map(|x| hexs(x)).collect()),
                "text" => GData::Text(v.iter().map(|x| hstr(x)).collect()),
                k => panic!("{k}"),
            };
            t.push(GCol { name: c[1].to_string(), data, mask, description: None });
        }
        out.push_back(Ok(t));
    }
    out
}
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    for spec in inp.lines() {
        // columns argv(hex,...) answers seed-less
        let p: Vec<&str> = spec.split(' ').collect();
        let columns: usize = p[0].parse().unwrap();
        let argv: Vec<String> = if p[1] == "-" { vec![] } else { p[1].split(',').map(hstr).collect() };
        let mut resp = answers(&std::fs::read_to_string(hstr(p[2])).unwrap_or_default());
        let sleeps = RefCell::new(Vec::<f64>::new());
        let (mut pp, mut wp, mut date, mut uuid) = (0u64, 0u64, 0u64, 0u64);
        let mut ppc = || { pp += 1; 500.0 + 0.75 * pp as f64 };
        let mut psleep = |s: f64| sleeps.borrow_mut().push(s);
        let mut parent = ParentIo { perf_counter: &mut ppc, sleep: &mut psleep };
        let mut tap = |_a: &str, _q: &str, _t: f64| -> Result<Vec<GCol>, String> { resp.pop_front().expect("TAP answer") };
        let mut wsleep = |_s: f64| {};
        let mut wpc = || { wp += 1; 1000.0 + 0.4321 * (wp * wp) as f64 };
        let mut now_iso = || { date += 1; let k = date; format!("2026-12-24T23:{:02}:{:02}.{:06}+00:00", k / 60 % 60, k % 60, k * 7919 % 1000000) };
        // CACHEID, then the temporary name of atomic_write (urandom on the Rust side): one value in two
        let mut uuid_hex = || { uuid += 2; format!("{:032x}", 0xabc000 + uuid - 1) };
        let mut io = QueryIo { tap: &mut tap, sleep: &mut wsleep, perf_counter: &mut wpc, now_iso: &mut now_iso,
                               uuid_hex: &mut uuid_hex, code_version: "2.1.6".into() };
        let r = gaia_stars_main("lvm-dap-gaia-stars", &argv, columns, None, &mut parent, &mut io);
        print!("{}", r.stdout);
        let parse_exit = !r.stdout.is_empty() || !r.stderr.is_empty();
        match r.outcome {
            Outcome::Exit(c) if parse_exit => println!("EXIT {c}"),
            Outcome::Exit(c) => println!("RC {c}"),
            Outcome::Exception(e) => println!("EXC {e}"),
        }
        println!("SLEEPS {}", sleeps.borrow().iter().map(|x| lvmdap_rs::npcompat::py_repr_f64(*x)).collect::<Vec<_>>().join(","));
        for x in r.warnings { println!("WARN {x}"); }
        if parse_exit { print!("@@ERR\n{}", r.stderr); }
        println!("@@END");
    }
}
"""


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import lvmdap.gaia_live as gl
    tmp = Path(tempfile.mkdtemp(prefix="gaia_prefetch_", dir=os.environ.get("TMPDIR")))
    frames = sorted(ROOT.glob("*/*/*/lvmSFrame-bin-*.fits"))
    fdir = tmp / "frames"; fdir.mkdir()
    for f in frames:
        os.symlink(f, fdir / f.name)
    os.symlink(frames[0], fdir / ("lvmSFrame-alias" + frames[0].name[9:]))
    try:
        os.link(frames[1], fdir / "lvmSFrame-hard.fits")
    except OSError:
        shutil.copy(frames[1], fdir / "lvmSFrame-hard.fits")
    (fdir / "lvmSFrame-junk.fits").write_bytes(b"not a FITS file\n")
    (fdir / "other.fits").write_bytes(b"x")
    (tmp / "empty").mkdir()
    bad_manifest = tmp / "badman.csv"
    bad_manifest.write_text("expnum,status,extra\r\n1,query,x\r\n")
    extra_manifest = tmp / "extraman.csv"
    extra_manifest.write_text("expnum,status,archive,query_date,stars,seconds,error,frame,gmax,radius,nmax,extra\r\n"
                              "7,query,a,d,3,0.1,,/x/y.fits,16.0,0.2,9,\"q,\"\"r\"\r\n")

    def sc(name, paths, extra=(), cache="c1", seed=1, tapfail=False):
        argv = ["prefetch", *[str(p) for p in paths], "--jobs", "1", "--gaia-cache-dir", "{C}", *extra]
        return dict(name=name, argv=argv, cache=cache, seed=seed, tapfail=tapfail, columns=80)

    def cli(name, argv, columns=80, cache="cx"):
        return dict(name=name, argv=list(argv), cache=cache, seed=9, tapfail=False, columns=columns)

    f3 = str(frames[3])
    scen = [
        sc("query", [fdir, frames[2]], ["--pause", "2.5"]),
        sc("cache", [fdir], ["--pause", "0.4"]),
        sc("retry", [fdir], ["--retry-failed"]),
        sc("refresh", [fdir, frames[3]], ["--gaia-refresh", "--pause", "0"], seed=2),
        sc("offline_miss", [fdir], ["--gaia-offline", "--gaia-star-gmax", "15.5"]),
        sc("tapfail", [frames[0], frames[1]], ["--gaia-radius", "0.3"], tapfail=True, seed=3),
        sc("capped", [fdir], ["--gaia-star-nmax", "5", "--gaia-star-gmax", "17"], cache="c2", seed=4),
        sc("nested_manifest", [frames[3]], ["--manifest", "{B}/m/n/o/prefetch.csv", "--gaia-star-gmax", "14.25"], cache="c3", seed=5),
        sc("bad_manifest", [frames[1]], ["--manifest", str(bad_manifest)], cache="c4", seed=6),
        sc("extra_manifest", [frames[2]], ["--manifest", str(extra_manifest)], cache="c6", seed=7),
        sc("failed_skip_only", [fdir / "lvmSFrame-junk.fits"], [], cache="c1"),
        sc("no_frames", [tmp / "empty"], [], cache="c5"),
        # main(argv): argparse
        cli("no_command", []),
        cli("help80", ["-h"]), cli("help50", ["--help"], 50), cli("help130", ["--he"], 130), cli("help_narrow", ["-h"], 24),
        cli("sub_help80", ["prefetch", "-h"]), cli("sub_help50", ["prefetch", "x", "--help"], 50),
        cli("sub_help130", ["prefetch", "--h"], 130), cli("sub_help_narrow", ["prefetch", "-h"], 30),
        cli("bad_choice", ["fetch", "x"]), cli("no_paths", ["prefetch"]), cli("no_paths_opts", ["prefetch", "--jobs", "1"]),
        cli("bad_int", ["prefetch", "a", "--jobs", "x"]), cli("bad_float", ["prefetch", "a", "--pause", "1,5"]),
        cli("bad_nmax", ["prefetch", "a", "--gaia-star-nmax", "2.0"]), cli("nan_pause", ["prefetch", "a", "--pause", "nan"]),
        cli("inf_pause", ["prefetch", "a", "--pause", "inf"]), cli("neg_pause", ["prefetch", "a", "--pause=-1"]),
        cli("zero_jobs", ["prefetch", "a", "--jobs", "0"]), cli("conflict", ["prefetch", "a", "--gaia-offline", "--gaia-refresh"]),
        cli("main_unknown", ["--foo", "prefetch", "a"]), cli("sub_unknown", ["prefetch", "a", "--bogus", "b"]),
        cli("expected_one", ["prefetch", "a", "--jobs"]), cli("ambiguous", ["prefetch", "a", "--gaia", "x"]),
        cli("late_positional", ["prefetch", "a", "--jobs", "1", "b"]), cli("main_h_eq", ["--help=x", "prefetch"]),
        cli("jobs_eq_flag", ["prefetch", "a", "--retry-failed=1"]), cli("short_cluster", ["prefetch", "a", "-hx"]),
        cli("dashdash", ["--", "prefetch", "--jobs", "1", "--gaia-cache-dir", "{C}", "--", str(tmp / "missing.fits"), "--pause"]),
        cli("underscores", ["prefetch", "--jobs=1", "--gaia-cache-dir={C}", "--gaia-star-nmax", " 1_0 ", "--pause=0",
                            "--gaia-star-gmax", "1_5.2_5", "--gaia-timeout", "+3e2", f3], cache="c7"),
        cli("abbrev", ["prefetch", f3, "--jo", "1", "--gaia-c", "{C}", "--retry", "--gaia-star-g", "16.5", "--gaia-o"], cache="c7"),
        cli("repeat_last_wins", ["prefetch", f3, "--jobs", "3", "--jobs", "1", "--gaia-cache-dir", "{B}/zz", "--gaia-cache-dir", "{C}",
                                 "--gaia-tap-url", "https://example.invalid/tap", "--gaia-star-gmax", "13"], cache="c8"),
        cli("empty_cache_dir_arg", ["prefetch", str(tmp / "missing.fits"), "--jobs", "1", "--gaia-cache-dir", "", "--manifest",
                                    "{C}/m.csv"], cache="c9"),
    ]
    stdin, want = [], []
    side_dirs = {}
    (tmp / "runner.py").write_text(RUNNER)
    hx = lambda t: "x" + t.encode().hex()  # noqa: E731
    for k, s in enumerate(scen):
        for side in ("py", "rs"):
            base = tmp / side
            base.mkdir(exist_ok=True)
            side_dirs[side] = base
            cache = base / s["cache"]
            argv = [x.replace("{C}", str(cache)).replace("{B}", str(base)) for x in s["argv"]]
            answers = base / f"answers_{k}.txt"
            if side == "py":
                spec = dict(argv=argv, here=str(HERE), seed=s["seed"], answers=str(answers), tapfail=s["tapfail"])
                (base / f"spec_{k}.json").write_text(json.dumps(spec))
                env = dict(os.environ, PYTHONUNBUFFERED="1", COLUMNS=str(s["columns"]))
                r = subprocess.run([sys.executable, "-W", "ignore::DeprecationWarning", str(tmp / "runner.py"), ref,
                                    str(base / f"spec_{k}.json")], capture_output=True, text=True, env=env, cwd=os.getcwd())  # the Rust driver runs in this cwd too
                if "Traceback" in r.stderr:
                    print(r.stderr[-2000:]); sys.exit(1)
                lines = r.stdout.splitlines(keepends=True)
                exited = any(x.startswith("EXIT ") for x in lines)
                warns = re.findall(r"UserWarning: (.*)", r.stderr)
                out = r.stdout + "".join(f"WARN {w}\n" for w in warns)
                if exited:
                    out += "@@ERR\n" + r.stderr
                want.append(out.replace(str(base), "<B>"))
            else:
                # the TAP answers recorded by the Python worker of this scenario
                src = tmp / "py" / f"answers_{k}.txt"
                shutil.copy(src, answers) if src.exists() else answers.write_text("")
                stdin.append(" ".join([str(s["columns"]), ",".join(hx(a) for a in argv) or "-", hx(str(answers))]))
        # Rust scenarios run after all Python ones (state carried in the cache directories)
    with native_driver(None, DRIVER) as run:
        raw = run(("\n".join(stdin) + "\n").encode()).decode()
    got = [g.replace(str(side_dirs["rs"]), "<B>") for g in raw.split("@@END\n")[:-1]]
    assert len(got) == len(want), (len(got), len(want))
    bad = 0
    for s, g, w in zip(scen, got, want):
        if g.startswith("EXC Unsupported") or "\nEXC Unsupported" in g:
            bad += 1; print(f"{s['name']}: refused by Rust: {g[:300]}"); continue
        if g != w:
            bad += 1
            gl_, wl = g.splitlines(), w.splitlines()
            i = next((i for i, (a, b) in enumerate(zip(wl, gl_)) if a != b), min(len(wl), len(gl_)))
            print(f"{s['name']}: MISMATCH at line {i}\n  py {wl[i] if i < len(wl) else None}\n  rs {gl_[i] if i < len(gl_) else None}")
        else:
            if os.environ.get("PREFETCH_SHOW"):
                print(w)
            print(f"{s['name']}: identical ({len(w.splitlines())} lines: {w.splitlines()[-2 if 'WARN' not in w else 0][:80]} ...)")
    nfiles = 0
    py_files = sorted(p.relative_to(tmp / "py") for p in (tmp / "py").rglob("*") if p.is_file() and not p.name.startswith(("answers_", "spec_")))
    rs_files = sorted(p.relative_to(tmp / "rs") for p in (tmp / "rs").rglob("*") if p.is_file() and not p.name.startswith(("answers_", "spec_")))
    if py_files != rs_files:
        bad += 1; print("file listing differs", [str(x) for x in py_files], [str(x) for x in rs_files])
    else:
        for rel in py_files:
            nfiles += 1
            a, b = (tmp / "py" / rel).read_bytes(), (tmp / "rs" / rel).read_bytes()
            if a != b:
                bad += 1; print(f"file {rel} differs\n  py {a[:600]!r}\n  rs {b[:600]!r}")
    shutil.rmtree(tmp)
    print(f"gaia_stars prefetch: {len(scen)} scenarios over {len(frames)} real exposures; stdout, return codes, sleeps, warnings and "
          f"{nfiles} files (manifests, caches, locks) {'identical' if bad == 0 else 'DIFFER'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
