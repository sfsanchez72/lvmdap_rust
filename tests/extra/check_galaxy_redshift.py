"""Replay of Claude's port of dap_clean_st_mw.galaxy_redshift (src/clean_st_mw_redshift.rs).

The pinned function runs with deterministic SIMBAD (`simbad_redshift_query`) and NED (`astroquery.ipac.ned.Ned`)
stubs, so nothing reaches the network. Masked values are astropy MaskedColumn entries. Python and Rust work in
separate copies of each scenario directory. Compared after every call: the result or the exception text, the
service calls in order, and the cache file bytes.

Scenarios:
- the real Local Volume seed catalogue (813 rows), matched by target and by name, with case changes;
- uncached names: MW/Orion/LMC tokens; NGC and non-NGC rewrites; SIMBAD None / empty / masked / found; NED found /
  masked / empty;
- repeated lookups of the appended rows (is_lv false and true);
- hand-made caches: no target column, short row, bad / empty / nan redshift, empty file, extra fields
  (the DictWriter ValueError leaves the cache unchanged), quoted fields, CRLF line ends.
"""
import shutil
import sys
import tempfile
import types
from pathlib import Path
import numpy as np
from astropy.table import MaskedColumn, Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference

SIMBAD = {
    "NGC300": [("NGC   300", 0.000480)],
    "NGC9999": [],
    "NGC55": [("NGC    55", None)],
    "Fornax": [("Fornax Dwarf Spheroidal", None)],
    "UGC1234": None,
    "Sextans B": [("NAME Sextans B", 0.001)],
    "KKH 98": [("KKH  98", None)],
    "DDO 210": [("NAME Aquarius Dwarf", -0.000467)],
    "NGC4": [("NGC 4", float("nan"))],
}
NED = {
    "NGC    55": [0.000430],
    "Fornax Dwarf Spheroidal": [None],
    "UGC1234": [],
    "KKH  98": [None, 0.5],
    "NGC 4": [0.0123, 0.2],
}

DRIVER = r"""
use std::io::{Read, Write};
use std::collections::HashMap;
fn opt(s: &str) -> Option<f64> { if s == "M" { None } else { Some(s.parse().unwrap()) } }
fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let mut simbad: HashMap<String, Option<Vec<(String, Option<f64>)>>> = HashMap::new();
    let mut ned: HashMap<String, Vec<Option<f64>>> = HashMap::new();
    let mut out = std::io::stdout().lock();
    for line in s.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "S" => { let v = if f[2] == "NONE" { None } else { Some(f[2..].chunks(2).filter(|c| c.len() == 2).map(|c| (c[0].to_string(), opt(c[1]))).collect()) };
                     simbad.insert(f[1].to_string(), v); }
            "N" => { ned.insert(f[1].to_string(), f[2..].iter().filter(|x| !x.is_empty()).map(|x| opt(x)).collect()); }
            _ => {
                let log = std::cell::RefCell::new(Vec::<String>::new());
                let mut sb = |n: &str, c: Option<&str>| { log.borrow_mut().push(format!("simbad:{n}:{}", c.unwrap_or("None")));
                    simbad.get(n).cloned().ok_or_else(|| format!("KeyError: 'no stub {n}'")) };
                let mut nd = |n: &str| { log.borrow_mut().push(format!("ned:{n}")); ned.get(n).cloned().ok_or_else(|| format!("KeyError: 'no stub {n}'")) };
                let r = lvmdap_rs::clean_st_mw_redshift::galaxy_redshift(f[1], std::path::Path::new(f[2]), std::path::Path::new(f[3]), &mut sb, &mut nd);
                let res = match r { Ok(None) => "None".to_string(), Ok(Some(z)) => format!("{:016x}", z.to_bits()), Err(e) => format!("ERR {e}") };
                writeln!(out, "{}\t{}", res, log.borrow().join("|")).unwrap();
            }
        }
    }
}
"""


def masked(values):
    return MaskedColumn([np.nan if v is None else v for v in values], mask=[v is None for v in values])


def make_g(ref, log):
    from uuid import uuid4
    g = {"uuid4": uuid4}
    reference(ref, "lvmdap/gaia_live.py", {"atomic_write"}, g)
    gaia = types.SimpleNamespace(atomic_write=g["atomic_write"])

    def simbad(method, name, criteria=None):
        assert method == "query_object"
        log.append(f"simbad:{name}:{criteria}")
        if name not in SIMBAD:
            raise KeyError(f"no stub {name}")
        rows = SIMBAD[name]
        if rows is None:
            return None
        return Table({"main_id": [r[0] for r in rows] or np.array([], str),
                      "rvz_redshift": masked([r[1] for r in rows]) if rows else MaskedColumn([], dtype=float)})

    class Ned:
        @staticmethod
        def query_object(name):
            log.append(f"ned:{name}")
            if name not in NED:
                raise KeyError(f"no stub {name}")
            return Table({"Redshift": masked(NED[name]) if NED[name] else MaskedColumn([], dtype=float)})

    mod = types.ModuleType("astroquery.ipac.ned")
    mod.Ned = Ned
    for m in ("astroquery", "astroquery.ipac"):
        sys.modules.setdefault(m, types.ModuleType(m))
    sys.modules["astroquery.ipac.ned"] = mod
    import csv
    from fcntl import LOCK_EX, flock
    g2 = {"csv": csv, "flock": flock, "LOCK_EX": LOCK_EX, "np": np, "gaia_live": gaia, "simbad_redshift_query": simbad}
    reference(ref, "lvmdap/_cmdline/dap_clean_st_mw.py", {"galaxy_redshift"}, g2)
    return g2["galaxy_redshift"]


def stub_lines():
    out = []
    for k, rows in SIMBAD.items():
        out.append("S\t" + k + "\t" + ("NONE" if rows is None else "\t".join(f"{a}\t{'M' if b is None else repr(b)}" for a, b in rows)))
    for k, vals in NED.items():
        out.append("N\t" + k + "\t" + "\t".join("M" if v is None else repr(v) for v in vals))
    return out


HDR = "tileid,mjd,expnum,exptime,dpos,target,ra,dec,pa,redshift,e_redshift,name"


def scenarios(seed):
    real = ["SV_NGC6822_dither", "ngc6822", "NGC6822", "MW_disk", "orion_A", "LMC_bar", "thornton",
            "NGC300low", "NGC300low", "NGC300", "SV_NGC9999up", "NGC9999", "NGC55_dither", "Fornax1", "Fornax2up",
            "UGC1234", "Sextans B", "sextans b", "KKH 98", "DDO 210", "NGC4", "NGC4"]
    rows = [r for r in seed.read_text().splitlines()[1:6]]
    yield "seed", None, real
    yield "seed-again", None, [t for t in real if t not in ("UGC1234", "Fornax1", "Fornax2up", "KKH 98")]
    yield "notarget", "name,redshift\nX,0.1\n", ["X"]
    yield "shortrow", HDR + "\n1,2,3\n", ["X"]
    yield "badz", HDR + "\n1,2,3,4,5,Foo,1,2,3,abc,,FooName\n", ["foo", "FooName", "bar"]
    yield "emptyz", HDR + ",is_lv\n1,2,3,4,5,Foo,1,2,3,,,FooName,true\n", ["FOO"]
    yield "nanz", HDR + "\n1,2,3,4,5,Foo,1,2,3, nan ,,FooName\n", ["Foo"]
    yield "falsez", HDR + ",is_lv\n1,2,3,4,5,Foo,1,2,3,xyz,,FooName,false\n", ["Foo"]
    yield "spacez", HDR + "\n1,2,3,4,5,Foo,1,2,3, 1_0e-3 ,,FooName\n", ["Foo"]
    yield "empty", "", ["Foo"]
    yield "extra", HDR + "\n" + rows[0] + ",extra\n", ["Sextans B"]
    yield "quoted", HDR + ',is_lv\r\n1,2,3,4,5,"A, b",1,2,3,0.25,,"Quote ""Q""",true\r\n', ["a, B", 'quote "q"', "Sextans B"]
    yield "crlf", HDR + "\r\n" + "\r\n".join(rows) + "\r\n", ["DDO 210", rows[2].split(",")[5]]


def main():
    ref = sys.argv[1]
    log = []
    fn = make_g(ref, log)
    seed = Path(ref) / "_legacy" / "lvm_LV_galaxies.csv"
    base = Path(tempfile.mkdtemp(prefix="galz-"))
    driver_lines = stub_lines()
    cases, exp, got = [], [], []
    with native_driver(None, DRIVER) as run:
        for label, content, targets in scenarios(seed):
            for side in ("py", "rs"):
                d = base / side / label
                d.mkdir(parents=True, exist_ok=True)
                if label == "seed-again":
                    shutil.copy(base / side / "seed" / "cache" / "lv.csv", d / "lv.csv")
                elif content is not None:
                    (d / "lv.csv").write_bytes(content.encode())
            sub = "cache" if label == "seed" else ""
            cp, cr = base / "py" / label / sub / "lv.csv", base / "rs" / label / sub / "lv.csv"
            for t in targets:
                cases.append((label, t, cp, cr))
                log.clear()
                try:
                    z = fn(t, cp, seed)
                    res = "None" if z is None else f"{np.float64(z).view(np.uint64):016x}"
                except Exception as e:  # noqa: BLE001
                    res = f"ERR {type(e).__name__}: {e}"
                exp.append((res, "|".join(log), cp.read_bytes() if cp.is_file() else None))
                line = "\n".join(driver_lines + [f"C\t{t}\t{cr}\t{seed}"])
                r = run(line.encode()).decode().rstrip("\n").split("\t")
                got.append((r[0], r[1] if len(r) > 1 else "", cr.read_bytes() if cr.is_file() else None))
    bad = refused = 0
    for (label, t, _, _), e, r in zip(cases, exp, got):
        if r[0].startswith("ERR Unsupported"):
            refused += 1
            print(f"{label} {t!r}: refused {r[0]}; Python {e[0]}")
            continue
        same = e == r
        bad += not same
        print(f"{label} {t!r}: {'same' if same else 'MISMATCH'} {e[0][:90]} calls={e[1]}")
        if not same:
            print(f"    Python {e[0]!r} {e[1]!r} cache {None if e[2] is None else len(e[2])}")
            print(f"    Rust   {r[0]!r} {r[1]!r} cache {None if r[2] is None else len(r[2])}")
            if e[2] and r[2] and e[2] != r[2]:
                a, b = e[2].splitlines(), r[2].splitlines()
                i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                print(f"    first differing line {i}: {a[i:i+1]} vs {b[i:i+1]}")
    print(f"dap_clean_st_mw.galaxy_redshift: {len(cases)} calls, {len(cases) - bad - refused} identical "
          f"(result, service calls, cache bytes), {refused} refusals; mismatches {bad}")
    print("PASS" if bad == 0 and refused == 0 else "FAIL")
    sys.exit(bad != 0 or refused != 0)


if __name__ == "__main__":
    main()
