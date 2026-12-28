"""Replay of gaia_live.query / parameters_query / cache_directory / cache_provenance (src/gaia_live.rs) against the
pinned Python: cone queries at the real pointing centres of every SFrame (header RA/DEC keywords and SLITMAP fibre
coordinates) with int/float/bool gmax and nmax, radii including RADIUS_DEG, NaN/inf/-0.0 and long-repr floats;
parameters queries for every PARAMETERS table with real-looking Gaia ids (None, empty, many); cache_directory for
str/None/falsy/truthy-non-str values and HOME variants (trailing slashes, '/', '', relative, '~x'); cache_provenance
(name, SHA-256, size) of the real SFrame and shipped YAML files plus missing paths, directories and odd spellings."""
import glob, math, os, random, sys, types
from argparse import Namespace
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text
from check_pyyaml_dump import enc

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver, reference
    from check_local_batch12 import consts
    g = {"np": np, "Path": Path, "sha256": __import__("hashlib").sha256}
    gsn = {}; consts(str(ref), "lvmdap/gaia_stars.py", {"SOURCE_COLUMNS", "PHYSICAL", "AP_COLUMNS", "RADIUS_DEG"}, gsn)
    g["gs"] = types.SimpleNamespace(**{k: gsn[k] for k in ("SOURCE_COLUMNS", "AP_COLUMNS", "RADIUS_DEG")})
    consts(str(ref), "lvmdap/gaia_live.py", {"RELEASE", "CONE_COLUMNS", "PARAMETERS"}, g)
    reference(str(ref), "lvmdap/gaia_live.py", {"query", "parameters_query", "cache_directory", "cache_provenance"}, g)
    rng = random.Random(3712)
    paths = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    centres = []
    for p in paths:
        with fits.open(p) as h:
            hd = h[0].header
            for k in ("TESCIRA", "TESCIDE", "RA", "DEC", "POSCIRA", "POSCIDE"):
                if k in hd and isinstance(hd[k], (int, float)): centres.append(float(hd[k]))
            sm = h["SLITMAP"].data
            centres += [float(x) for x in np.asarray(sm["ra"])[:: 97]] + [float(x) for x in np.asarray(sm["dec"])[:: 97]]
    want, stream, counts = [], [], {"query": 0, "parameters_query": 0, "cache_directory": 0, "cache_provenance": 0}
    def num(v, out):
        if isinstance(v, bool): out += [2, float(v)]
        elif isinstance(v, int): out += [0, float(v)]
        else: out += [1, v]
    specials = [float("nan"), float("inf"), -float("inf"), -0.0, 0.1 + 0.2, 1e-7, 123456789.123456789, 1e17, g["gs"].RADIUS_DEG]
    for k in range(400):
        ra = rng.choice(centres) if k % 5 else rng.choice(specials); dec = rng.choice(centres) if k % 7 else rng.choice(specials)
        gm = rng.choice([16.0, 16, 17.5, 20, True, 1e16, 1e-5, 0.1 + 0.2, float("nan"), -0.0, 12.000000000000002])
        nm = rng.choice([20000, 0, 1, 5000, -3, True, 10**15])
        rad = rng.choice([g["gs"].RADIUS_DEG, 0.25, 1e-11, 3.0] + specials)
        want += text(g["query"](ra, dec, gm, nm, rad)); stream += [0, ra, dec]; num(gm, stream); num(nm, stream); stream += [rad]; counts["query"] += 1
    ids_pool = [4295806720, 38655544960, 1728378596221956864, 5853498713190525696, 6917528997577384320, 1, 2]
    for k in range(120):
        table, cols = rng.choice(list(g["PARAMETERS"].items()) + [("nss_multiplicity", ("x",)), ("other", ())])
        ids = None if k % 4 == 0 else [rng.choice(ids_pool) for _ in range(rng.randrange(0, 1200 if k % 9 == 1 else 12))]
        want += text(g["parameters_query"](table, cols, ids))
        stream += [1] + text(table) + [len(cols)] + [x for c in cols for x in text(c)] + ([-1] if ids is None else [len(ids)] + list(np.asarray(ids, np.int64).view(np.float64)))
        counts["parameters_query"] += 1
    real_home = os.environ.get("HOME")
    for k, (val, home) in enumerate([(v, h) for v in [None, "", False, 0, 0.0, [], "~/c", "~", "~/", "/abs//x/./y/", "rel/./z", "//net/x", "///a", "~/.cache//x/", "./x~", "~x/y", 1, True, [1], 3.5]
                                     for h in ["/home/u", "/home/u/", "/", "", "rel/h", "//h", "~h"]]):
        if isinstance(val, str) and val.startswith("~") and not val.startswith(("~/",)) and val != "~": continue  # ~user: refused by contract
        os.environ["HOME"] = home
        try: r = [1] + text(g["cache_directory"](Namespace(gaia_cache_dir=val)) .__str__())
        except Exception as e: r = [2] + text(f"{type(e).__name__}: {e}")
        want += r; stream += [2]; enc(val, stream); stream += text(home); counts["cache_directory"] += 1
    if real_home is None: os.environ.pop("HOME", None)
    else: os.environ["HOME"] = real_home
    files = paths + sorted(str(p) for p in ref.glob("_examples/*.yaml")) + [str(ref / "_examples"), str(ref / "missing.ecsv"), str(ROOT) + "//", paths[0].replace("/LVM/", "//LVM/"), paths[0].replace("/lvmSFrame", "/./lvmSFrame"), str(ref / "_examples/nope/x")]
    for f in files:
        try:
            n, h, s = g["cache_provenance"](Path(f)).values(); r = [1] + text(n) + text(h) + [s]
        except Exception as e: r = [2] + text(f"{type(e).__name__}: {e}")
        want += r; stream += [3] + text(f); counts["cache_provenance"] += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if got.size != want.size or not np.array_equal(got, want):
        n = min(got.size, want.size); bad = np.flatnonzero(got[:n] != want[:n]); print("MISMATCH", got.size, want.size, bad[:5])
        if os.environ.get("GAIA_DEBUG"):
            dec = lambda a: "".join(chr(int(x)) if 9 <= x < 0x110000 and float(x).is_integer() else f"[{x}]" for x in a)
            j = int(bad[0]); print("PY:", dec(want[j - 120:j + 200].view(np.float64))); print("RS:", dec(got[j - 120:j + 200].view(np.float64)))
        sys.exit(1)
    print("gaia_live helpers: " + ", ".join(f"{k}={v}" for k, v in counts.items()) + f" identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::gaia_live::{query, parameters_query, cache_directory, cache_provenance, PyNum};
use lvmdap_rs::pyyaml_dump::PyVal;
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn rd(v: &[f64], i: &mut usize) -> String { let n = v[*i] as usize; let s = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect()).unwrap(); *i += 1 + n; s }
fn num(v: &[f64], i: &mut usize) -> PyNum { let t = v[*i] as i64; let x = v[*i + 1]; *i += 2; match t { 0 => PyNum::Int(x as i64), 1 => PyNum::Float(x), _ => PyNum::Bool(x != 0.0) } }
fn dec(v: &[f64], i: &mut usize) -> PyVal {
    let t = v[*i] as i64; *i += 1;
    match t {
        0 => PyVal::None, 1 => { *i += 1; PyVal::Bool(v[*i - 1] != 0.0) } 2 => { *i += 1; PyVal::Int(v[*i - 1] as i64) }
        3 => { *i += 1; PyVal::Float(v[*i - 1]) } 4 => PyVal::Str(rd(v, i)),
        5 | 6 => { let n = v[*i] as usize; *i += 1; let l: Vec<PyVal> = (0..n).map(|_| dec(v, i)).collect(); if t == 5 { PyVal::List(l) } else { PyVal::Tuple(l) } }
        _ => panic!(),
    }
}
fn res(o: &mut Vec<f64>, r: Result<String, String>) { match r { Ok(s) => { o.push(1.0); txt(o, &s) } Err(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(o, &e) } } }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let op = v[i] as i64; i += 1;
        match op {
            0 => { let (ra, de) = (v[i], v[i + 1]); i += 2; let g = num(&v, &mut i); let n = num(&v, &mut i); let r = v[i]; i += 1; txt(&mut o, &query(ra, de, g, n, r)); }
            1 => {
                let t = rd(&v, &mut i); let nc = v[i] as usize; i += 1; let cols: Vec<String> = (0..nc).map(|_| rd(&v, &mut i)).collect();
                let c: Vec<&str> = cols.iter().map(|s| s.as_str()).collect(); let ni = v[i] as i64; i += 1;
                let ids: Option<Vec<i64>> = if ni < 0 { None } else { let x = v[i..i + ni as usize].iter().map(|f| f.to_bits() as i64).collect(); i += ni as usize; Some(x) };
                txt(&mut o, &parameters_query(&t, &c, ids.as_deref()));
            }
            2 => { let val = dec(&v, &mut i); let home = rd(&v, &mut i); res(&mut o, cache_directory(&val, Some(&home))); }
            _ => {
                let f = rd(&v, &mut i);
                match cache_provenance(&f) { Ok((n, h, s)) => { o.push(1.0); txt(&mut o, &n); txt(&mut o, &h); o.push(s as f64); } Err(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(&mut o, &e) } }
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
