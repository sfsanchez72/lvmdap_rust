"""Replay of set_dap_redshift._main (lvm-dap-yaml-set-z; src/set_dap_redshift.rs::set_z_main) against the pinned
Python, run in-process with stdout/stderr captured, on the real binned SFrames, the shipped Gaia velocity map
(_legacy/gaia_rv_map.fits), the shipped gas rules (_legacy/gas_regions.yaml) and example configs, plus derived inputs:
small FITS files carrying a real primary header (HVCOR missing / zero / text / int) and the real SLITMAP, map variants
(no prior_source), rule variants (missing keys, bad windows, None), config variants (random_seed, short redshift list,
missing keys, list / empty documents, hvcor_zero), previous outputs, missing files, and argparse vectors (help, usage
wrapping for short and long program names, abbreviations, ambiguities, value options, nargs=2, '--', negative
numbers, invalid types and choices, the uncaught np.int64 OverflowError, parser.error checks). Compared per case:
exit code or exception text, whether _no_traceback is installed, stdout, stderr (argparse / SystemExit) and the
output YAML bytes. time.strftime is fixed on both sides. NumPy RuntimeWarnings are recorded, not printed (stderr
warning lines name the source file and are not replicated)."""
import contextlib, io, os, shutil, sys, tempfile, types, warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
SEED = "2612231437"


def load(ref):
    import ast, types, importlib
    pkg = types.ModuleType("lvmdap"); pkg.__path__ = [str(ref / "lvmdap")]; sys.modules["lvmdap"] = pkg
    cmd = types.ModuleType("lvmdap._cmdline"); cmd.__path__ = [str(ref / "lvmdap" / "_cmdline")]; sys.modules["lvmdap._cmdline"] = cmd
    dt = types.ModuleType("lvmdap.dap_tools")
    src = (ref / "lvmdap" / "dap_tools.py").read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "read_PT")
    from astropy.wcs import WCS
    dt.__dict__.update(np=np, fits=fits, Table=Table, WCS=WCS, os=os)
    exec(compile(ast.get_source_segment(src, node), str(ref / "lvmdap" / "dap_tools.py"), "exec"), dt.__dict__)
    sys.modules["lvmdap.dap_tools"] = dt
    m = importlib.import_module("lvmdap._cmdline.set_dap_redshift")
    m.time = types.SimpleNamespace(strftime=lambda fmt: SEED)
    return m


def run_py(m, prog, argv):
    out, err = io.StringIO(), io.StringIO()
    sys.argv = [prog]; sys.excepthook = sys.__excepthook__
    outcome = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        try:
            outcome = ("exit", m._main(list(argv)))
        except SystemExit as e:
            if isinstance(e.code, str): err.write(e.code + "\n"); outcome = ("exit", 1)
            else: outcome = ("exit", e.code if e.code is not None else 0)
        except Exception as e:
            outcome = ("exc", f"{type(e).__name__}: {e}")
    hooked = sys.excepthook is m._no_traceback
    sys.excepthook = sys.__excepthook__
    return outcome, hooked, out.getvalue(), err.getvalue()


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver
    os.environ["COLUMNS"] = "80"
    m = load(ref)
    tmp = Path(tempfile.mkdtemp(prefix="setz_"))
    frames = sorted(str(p) for p in ROOT.glob("*/*/*/lvmSFrame-bin-*.fits"))
    vmap = str(ref / "_legacy/gaia_rv_map.fits"); rules = str(ref / "_legacy/gas_regions.yaml")
    cfgs = [str(ref / "_examples/lvm-dap_6109_end_to_end.yaml"), str(ref / "_examples/lvm-dap_SN5_general.yaml")]
    # derived FITS: real primary header (HVCOR variants) + real SLITMAP
    with fits.open(frames[2]) as h:
        h0 = h[0].header.copy(); slit = h["SLITMAP"].copy()
    def mini(name, mod):
        hh = h0.copy()
        if mod == "missing": del hh["HIERARCH WAVE HELIORV_SCI"]
        elif mod is not None: hh["HIERARCH WAVE HELIORV_SCI"] = mod
        p = tmp / f"{name}.fits"; fits.HDUList([fits.PrimaryHDU(header=hh), slit]).writeto(p); return str(p)
    f_miss, f_zero, f_text, f_int = mini("nohv", "missing"), mini("zero", 0.0), mini("text", "12.5"), mini("int", 7)
    nogood = tmp / "nogood.fits"
    s2 = slit.copy(); s2.data["fibstatus"][:] = 1
    fits.HDUList([fits.PrimaryHDU(header=h0), s2]).writeto(nogood); nogood = str(nogood)
    t = Table.read(vmap); t.remove_column("prior_source"); vmap_np = str(tmp / "noprior.fits"); t.write(vmap_np)
    def wr(name, text):
        p = tmp / name; p.write_text(text); return str(p)
    import yaml
    base_cfg = yaml.safe_load(open(cfgs[0]))
    c_seed = wr("c_seed.yaml", yaml.safe_dump({**base_cfg, "random_seed": 4242}, sort_keys=False))
    c_short = wr("c_short.yaml", "redshift: [0.0, 0.001]\nauto_z_min: -1\n")
    c_none = wr("c_none.yaml", "other: 1\n")
    c_list = wr("c_list.yaml", "- 1\n- 2\n")
    c_empty = wr("c_empty.yaml", "")
    c_hz = wr("c_hz.yaml", "redshift: [0, 0, 0, 0]\nhvcor_zero: true\nauto-redshift: false\nauto_z_min: 0\nauto_z_max: 0\nauto_z_del: 0\n")
    c_full = wr("c_full.yaml", "redshift: [0, 0, 0, 0]\nauto-redshift: false\nauto_z_min: 0\nauto_z_max: 0\nauto_z_del: 0\ngas_prior_redshift: 0\n"
                "gas_map_velocity_half_range_kms: 0\ngas_prior_source: x\ngas_prior_sigma_gaia_kms: 0\nnested: {a: [1, 2]}\n")
    prev_seed = "previous: 1\nrandom_seed: 777\n"
    r_text = open(rules).read()
    r_nodef = wr("r_nodef.yaml", "regions: []\n")
    r_badwin = wr("r_badwin.yaml", "default: {half_range_nsigma: 2, half_range_min_kms: 50, half_range_max_kms: 40, sigma_gaia_mixed_kms: 60}\nregions: []\n")
    r_badreg = wr("r_badreg.yaml", "default: {}\nregions:\n  - {name: Here, ra_deg: 97.6, dec_deg: 5.0, radius_deg: 30, center_kms: 10, half_range_kms: -1}\n")
    r_norad = wr("r_norad.yaml", "regions:\n  - {name: X, ra_deg: 1, dec_deg: 2}\n")
    r_none = wr("r_none.yaml", "")
    r_regnone = wr("r_regnone.yaml", "regions:\ndefault: {}\n")
    r_strs = wr("r_strs.yaml", "default: {half_range_nsigma: '2', half_range_min_kms: '40', half_range_max_kms: 100, sigma_gaia_mixed_kms: 60.0}\n"
                "regions:\n  - {name: 12, ra_deg: 97, dec_deg: 5, radius_deg: '30.5', center_kms: '+20', half_range_kms: 1e2}\n")
    r_mixed = wr("r_mixed.yaml", "default: {half_range_nsigma: 2.0, half_range_min_kms: 40.0, half_range_max_kms: 100.0, sigma_gaia_mixed_kms: 1.0}\nregions: []\n")
    out = str(tmp / "out.yaml")
    P = "lvm-dap-yaml-set-z"
    cases = []
    def case(argv, prog=P, files=((out, None),)):
        cases.append((prog, [str(a) for a in argv], list(files)))
    for fr in frames:
        for c in cfgs:
            case([fr, vmap, c, out])
        case([fr, vmap, cfgs[0], out, "--nsigma", "1", "--sigma-floor", "1000", "--gas-regions", rules])
        case([fr, vmap, cfgs[1], out, "--weighted", "--min-stars", "40", "--dry-run"])
        case([fr, vmap, cfgs[0], out, "--min-stars", "150", "--max-sep", "0.1", "--sigma-max", "5"])
        case([fr, vmap_np, cfgs[0], out, "--gas-velocity-scale", "1.0", "--gas-half-range-kms", "80"])
        case(["--ny-range", "0", "300", fr, vmap, cfgs[0], out, "--hvcor-sign", "1"])
    fr = frames[2]
    for ra, dec in ((81.28, -69.78), (13.19, -72.83), (45.0, -73.5), (70.0, -60.0), (266.4, -28.9), (0.0, 90.0), (180.0, -90.0), (93.25, -70.5)):
        case([fr, vmap, cfgs[0], out, "--ra", ra, "--dec", dec])
        case([fr, vmap, c_full, out, "--ra", ra, "--dec", dec, "--gas-regions", rules, "--min-stars", "100"])
        case([fr, vmap_np, cfgs[0], out, f"--ra={ra}", f"--dec={dec}", "--gas-regions", rules])
    nofile = str(tmp / "missing.fits")
    case([nofile, vmap, cfgs[0], out, "--hvcor", "0", "--ra", "10", "--dec", "-10"])
    case([nofile, vmap, cfgs[0], out, "--hvcor", "12.5", "--ra", "10"])
    case([nofile, vmap, cfgs[0], out])
    case([str(tmp), vmap, cfgs[0], out])
    for f in (f_miss, f_zero, f_text, f_int):
        case([f, vmap, cfgs[0], out]); case([f, vmap, c_hz, out, "--hvcor", "3"]); case([f, vmap, c_seed, out, "-d"])
    case([nogood, vmap, cfgs[0], out])
    case([fr, str(tmp / "nomap.fits"), cfgs[0], out])
    case([fr, vmap, str(tmp / "nocfg.yaml"), out])
    case([fr, vmap, cfgs[0], out, "--gas-regions", str(tmp / "norules.yaml")])
    for r in (r_nodef, r_badwin, r_badreg, r_norad, r_none, r_regnone, r_strs, r_mixed):
        case([fr, vmap_np, cfgs[0], out, "--gas-regions", r])
        case([fr, vmap_np, cfgs[0], out, "--gas-regions", r, "--sigma-floor", "nan"])
    for c in (c_seed, c_short, c_none, c_list, c_empty, c_hz, c_full):
        case([fr, vmap, c, out]); case([fr, vmap, c, out, "--create-missing"])
    case([fr, vmap, c_short, out], files=((out, prev_seed),))
    case([fr, vmap, c_short, out], files=((out, "- not a dict\n"),))
    case([fr, vmap, c_short, out], files=((out, "a: [unclosed\n"),))
    cfg_copy = str(tmp / "same.yaml")
    case([fr, vmap, cfg_copy, cfg_copy], files=((cfg_copy, open(cfgs[0]).read()),))
    case([fr, vmap, cfgs[0], str(tmp / "nodir/out.yaml")])
    for extra in (["--z-del", "1e-4"], ["--auto-z-del", "2e-4", "--n-steps", "7"], ["--n-steps", "0"], ["--n-steps", "-3"],
                  ["--nsigma", "0", "--n-steps", "0"], ["--sigma-floor", "nan"], ["--sigma-floor", "1e9", "--sigma-max", "inf"],
                  ["--nsigma", "2.5", "--hvcor-sign", "-1"], ["--hvcor", "-0.0"], ["--hvcor", "1e300", "--hvcor-sign", "1"],
                  ["--nsigma", "1_0"], ["--min-stars", " 12 "], ["--hvcor", "INF"], ["--ra", "97", "--hvcor", "nan"],
                  ["--hvcor-sign", "1.0", "--hvcor-sign=-1"], ["--hvcor-s", "+1"], ["--sigma-f", "5", "--sigma-m", "30"],
                  ["--gas-velocity-scale", "0.5", "--gas-half-range-kms", "1e-3"], ["--weighted", "--gas-velocity-scale", "2", "--gas-half-range-kms", "50", "--min-stars", "20"]):
        case([fr, vmap, cfgs[0], out, *extra])
    # argparse vectors
    for prog in (P, "sz", "x" * 60, "lvm-dap-set-z-with-a-much-longer-program-name"):
        case(["-h"], prog=prog); case([], prog=prog); case([fr, vmap], prog=prog); case(["--bogus"], prog=prog)
    for argv in (["--help"], ["-dh"], ["-hd"], ["-d=x"], ["--debug=x"], ["--d"], ["--de", "1"], ["--hv", "1"], ["--n", "3"], ["--gas", "1"],
                 [fr, vmap, cfgs[0], out, "--ra"], [fr, vmap, cfgs[0], out, "--ra", "x"], [fr, vmap, cfgs[0], out, "--ra", "-5", "--dec", "-.5"],
                 [fr, vmap, cfgs[0], out, "--ra", "-1e3"], [fr, vmap, cfgs[0], out, "--ra", "--", "1"], [fr, vmap, cfgs[0], "--", out],
                 ["--", fr, vmap, cfgs[0], out, "-d"], [fr, vmap, cfgs[0], out, "--ny-range", "5"], [fr, vmap, cfgs[0], out, "--ny-range=1", "2"],
                 [fr, vmap, cfgs[0], out, "--ny-range", "1", "99999999999999999999"], [fr, vmap, cfgs[0], out, "--ny-range", "1", "x"],
                 [fr, vmap, cfgs[0], out, "--hvcor-sign", "2"], [fr, vmap, cfgs[0], out, "--hvcor-sign", "nan"], [fr, vmap, cfgs[0], out, "--hvcor-sign", "1e16"],
                 [fr, vmap, cfgs[0], out, "--n-steps", "1.5"], [fr, vmap, cfgs[0], out, "--min-stars", ""], [fr, vmap, cfgs[0], out, "--gas-velocity-scale", "x"],
                 [fr, vmap, cfgs[0], out, "--gas-velocity-scale", "1"], [fr, vmap, cfgs[0], out, "--gas-velocity-scale", "-1", "--gas-half-range-kms", "3"],
                 [fr, vmap, cfgs[0], out, "--gas-velocity-scale", "nan", "--gas-half-range-kms", "3"], [fr, vmap, cfgs[0], out, "--gas-regions", rules, "--gas-half-range-kms", "3"],
                 [fr, vmap, cfgs[0], out, "--gas-half-range-kms", "3"], [fr, vmap, cfgs[0], out, "extra"], [fr, vmap, cfgs[0], out, "-x"],
                 ["--ra", "x", "-h"], ["-h", "--ra", "x"], ["--ra", "x"], [fr, vmap, cfgs[0], out, "-d", "--ra", "1", "--dec", "2", "--dry-run"]):
        case(argv)
    # Python reference
    want = []
    for prog, argv, files in cases:
        for p, content in files:
            if content is None:
                if os.path.exists(p): os.remove(p)
            else: Path(p).write_text(content)
        outcome, hooked, so, se = run_py(m, prog, argv)
        outs = [Path(p).read_bytes() if os.path.exists(p) else None for p, _ in files]
        want.append((outcome, hooked, so, se, outs))
    # Rust
    def enc(b): return str(len(b)).encode() + b"\n" + b
    stream = enc(SEED.encode()) + enc(str(len(cases)).encode())
    for prog, argv, files in cases:
        stream += enc(prog.encode()) + enc(str(len(argv)).encode()) + b"".join(enc(a.encode()) for a in argv) + enc(str(len(files)).encode())
        for p, content in files:
            stream += enc(p.encode()) + (enc(b"0") if content is None else enc(b"1") + enc(content.encode()))
    with native_driver(None, DRIVER) as run:
        got = run(stream)
    pos = 0
    def dec():
        nonlocal pos
        nl = got.index(b"\n", pos); n = int(got[pos:nl]); b = got[nl + 1:nl + 1 + n]; pos = nl + 1 + n; return b
    bad = 0; kinds = {}
    for i, (prog, argv, files) in enumerate(cases):
        oc_kind = dec().decode(); oc_val = dec().decode(); hooked = dec() == b"1"; so = dec().decode(); se = dec().decode()
        outs = []
        for _ in files:
            present = dec() == b"1"; payload = dec(); outs.append(payload if present else None)
        g = ((oc_kind, int(oc_val) if oc_kind == "exit" else oc_val), hooked, so, se, outs)
        w = want[i]
        kinds[w[0][0] + (":" + str(w[0][1]) if w[0][0] == "exit" else ":" + w[0][1].split(":")[0])] = kinds.get(w[0][0] + (":" + str(w[0][1]) if w[0][0] == "exit" else ":" + w[0][1].split(":")[0]), 0) + 1
        if g != w:
            bad += 1
            if bad <= 4:
                print("MISMATCH case", i, prog, argv)
                for name, a, b in zip(("outcome", "hooked", "stdout", "stderr", "files"), w, g):
                    if a != b:
                        if isinstance(a, str):
                            j = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
                            print(f"  {name}: first diff at {j}: want {a[max(0,j-80):j+80]!r}\n  {' '*len(name)}   got  {b[max(0,j-80):j+80]!r}")
                        else: print(f"  {name}: want {str(a)[:300]!r}\n  {' '*len(name)}   got  {str(b)[:300]!r}")
    nbin = binary_phase(ref, tmp, frames, vmap, rules, cfgs, c_seed, c_short, f_miss)
    shutil.rmtree(tmp)
    if bad:
        print(f"{bad}/{len(cases)} cases differ"); sys.exit(1)
    print(f"lvm-dap-yaml-set-z binary: {nbin} console runs identical to the pinned entry point (exit status, stdout, stderr, output YAML)")
    print(f"set_dap_redshift._main: {len(cases)} cases identical (stdout, stderr, exit/exception, excepthook, output YAML); outcomes {dict(sorted(kinds.items()))}")


WRAPPER = r"""
import sys
sys.path.insert(0, sys.argv.pop(1))
from check_set_z_main import load
from pathlib import Path
m = load(Path(sys.argv.pop(1)))
import time
m.time = time
sys.argv[0] = "lvm-dap-yaml-set-z"
sys.exit(m._main())
"""


def binary_phase(ref, tmp, frames, vmap, rules, cfgs, c_seed, c_short, f_miss):
    """The release binary against the pinned entry point as a console script (real sys.excepthook / SystemExit)."""
    import subprocess
    repo = Path(__file__).resolve().parents[2]
    env = dict(os.environ, CARGO_BUILD_JOBS="2")
    subprocess.run(["cargo", "build", "--release", "--quiet", "--bin", "lvm-dap-yaml-set-z"], cwd=repo, check=True, env=env)
    exe = str(repo / "target/release/lvm-dap-yaml-set-z")
    wrap = tmp / "wrap.py"; wrap.write_text(WRAPPER)
    out = str(tmp / "bin_out.yaml")
    runs = [[frames[0], vmap, c_seed, out, "--gas-regions", rules], [frames[3], vmap, c_seed, out, "--dry-run"],
            [frames[1], vmap, c_short, out], [frames[2], vmap, str(tmp / "nocfg.yaml"), out], [frames[2], vmap, str(tmp / "nocfg.yaml"), out, "-d"],
            [f_miss, vmap, cfgs[0], out], [frames[2], vmap, cfgs[0], out, "--hvcor-sign", "3"], ["-h"],
            [frames[2], vmap, cfgs[0], out, "--ny-range", "1", "99999999999999999999"], [frames[2], vmap, cfgs[0], out]]
    n = 0
    for argv in runs:
        for attempt in range(3):
            res = []
            for cmd in ([sys.executable, "-W", "ignore", str(wrap), str(Path(__file__).resolve().parent), str(ref), *argv], [exe, *argv]):
                if os.path.exists(out): os.remove(out)
                r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, COLUMNS="80"))
                err = r.stderr
                if "Traceback (most recent call last)" in err:  # keep only the final exception line of a traceback
                    err = err[:err.index("Traceback (most recent call last)")] + err.rstrip("\n").split("\n")[-1] + "\n"
                res.append((r.returncode, r.stdout, err, Path(out).read_bytes() if os.path.exists(out) else None))
            if res[0] == res[1]: break
            if attempt == 2 or "random_seed" not in res[0][1]:
                print("BINARY MISMATCH", argv); print(" want", res[0]); print(" got ", res[1]); sys.exit(1)
        n += 1
    return n


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::info_yaml::Outcome;
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let mut pos = 0usize;
    let mut dec = || -> Vec<u8> { let nl = pos + b[pos..].iter().position(|&c| c == b'\n').unwrap(); let n: usize = std::str::from_utf8(&b[pos..nl]).unwrap().parse().unwrap(); let r = b[nl + 1..nl + 1 + n].to_vec(); pos = nl + 1 + n; r };
    let s = |v: Vec<u8>| String::from_utf8(v).unwrap();
    let seed = s(dec()); let n: usize = s(dec()).parse().unwrap();
    let mut o: Vec<u8> = Vec::new();
    let mut enc = |o: &mut Vec<u8>, x: &[u8]| { o.extend(x.len().to_string().as_bytes()); o.push(b'\n'); o.extend(x); };
    for _ in 0..n {
        let prog = s(dec()); let na: usize = s(dec()).parse().unwrap();
        let argv: Vec<String> = (0..na).map(|_| s(dec())).collect();
        let nf: usize = s(dec()).parse().unwrap();
        let mut files = vec![];
        for _ in 0..nf {
            let p = s(dec()); let has = dec() == b"1";
            if has { std::fs::write(&p, dec()).unwrap(); } else { let _ = std::fs::remove_file(&p); }
            files.push(p);
        }
        let seed2 = seed.clone();
        let r = lvmdap_rs::set_dap_redshift::set_z_main(&prog, &argv, &move || seed2.clone());
        match &r.outcome { Outcome::Exit(c) => { enc(&mut o, b"exit"); enc(&mut o, c.to_string().as_bytes()); }
                           Outcome::Exception(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); enc(&mut o, b"exc"); enc(&mut o, e.as_bytes()); } }
        enc(&mut o, if r.hooked { b"1" } else { b"0" }); enc(&mut o, r.stdout.as_bytes()); enc(&mut o, r.stderr.as_bytes());
        for p in &files { match std::fs::read(p) { Ok(x) => { enc(&mut o, b"1"); enc(&mut o, &x); } Err(_) => { enc(&mut o, b"0"); enc(&mut o, b""); } } }
    }
    std::io::stdout().lock().write_all(&o).unwrap();
}
"""

if __name__ == "__main__":
    main()
