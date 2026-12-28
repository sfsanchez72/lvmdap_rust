"""dap_tools.DAP_extract_coeffs (LVM-DAP 2.1.6, "not called within lvmdap") vs src/dap_extract_coeffs.rs, and the
CPython 3.12 `set` iteration order of str (src/py_set_order.rs) that the routine depends on.

Run it under several PYTHONHASHSEED values: Python's order of `list(set(rsp_ids))`, and with it the tie order of the
unstable `sort('rsp')`, follows the process hash seed; the Rust side receives the same seed.
Cases: set order of template ids, random ASCII/Latin-1/BMP/astral strings and duplicates; DAP_extract_coeffs on
`read_DAP_file(product)` (all templates; the first 10; one template; no W_rsp columns -> KeyError; ids without '.'
-> IndexError). Tables are compared column by column (name, dtype, mask, unit, description, values; float bits).

Usage: PYTHONHASHSEED=N check_dap_extract_coeffs.py REF DAP [DAP ...]
"""
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_wls import native_driver  # noqa: E402
import mpl_stub  # noqa: E402

REF = sys.argv[1]
sys.path.insert(0, REF)
mpl_stub.install()
from lvmdap.dap_tools import read_DAP_file, DAP_extract_coeffs  # noqa: E402

SEED = os.environ.get("PYTHONHASHSEED")
if SEED is None or not SEED.isdigit():
    raise SystemExit("set PYTHONHASHSEED to an integer")

DRIVER = r'''
use std::io::{BufRead, Write};
use lvmdap_rs::pt_tables::GCol;
use lvmdap_rs::read_dap::{ACol, ATable};
fn dump(t: &ATable) -> String {
    let mut s = String::new();
    for (name, c) in t {
        let m = c.mask.as_ref();
        let masked = |i: usize| m.is_some_and(|m| m[i]);
        let vals: Vec<String> = match &c.data {
            GCol::Int(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { x.to_string() }).collect(),
            GCol::Bool(v) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { (*x as u8).to_string() }).collect(),
            GCol::F32(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { format!("{:08x}", x.to_bits()) }).collect(),
            GCol::F64(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { format!("{:016x}", x.to_bits()) }).collect(),
            GCol::Str(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { x.clone() }).collect(),
        };
        let ms = match m { None => "None".to_string(), Some(m) => m.iter().map(|&b| if b { '1' } else { '0' }).collect() };
        s.push_str(&format!("{name}\t{}\t{ms}\t{}\t{}\t{}\n", c.data.dtype(), c.unit.clone().unwrap_or("None".into()),
                            c.description.clone().unwrap_or("None".into()), vals.join("\x1f")));
    }
    s
}
fn variant(mut t: ATable, v: &str) -> ATable {
    let n_of = |name: &str| name.rsplit('_').next().and_then(|x| x.parse::<i64>().ok());
    let is_rsp = |name: &str| name.contains("_rsp_");
    match v {
        "first10" => t.retain(|c| !is_rsp(&c.0) || n_of(&c.0).is_some_and(|n| n <= 10)),
        "one" => t.retain(|c| !is_rsp(&c.0) || n_of(&c.0) == Some(5)),
        "noW" => t.retain(|c| !c.0.starts_with("W_rsp_")),
        "badid" => { let c = t.iter_mut().find(|c| c.0 == "id").unwrap();
                     if let GCol::Str(v, w) = &c.1.data { let nv: Vec<String> = v.iter().map(|s| s.replace('.', "-")).collect(); c.1 = ACol { data: GCol::Str(nv, *w), ..c.1.clone() }; } }
        _ => {}
    }
    t
}
fn main() {
    let mut cache: Option<(String, ATable)> = None;
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<&str> = l.split('\t').collect();
        let seed: u32 = a[1].parse().unwrap();
        let out = if a[0] == "SET" {
            let items: Vec<String> = a[2].split('\x1f').map(|s| s.to_string()).collect();
            let o = lvmdap_rs::py_set_order::set_order(&items, seed);
            o.iter().map(|&k| items[k].clone()).collect::<Vec<_>>().join("\x1f")
        } else {
            if cache.as_ref().is_none_or(|c| c.0 != a[2]) {
                let r = lvmdap_rs::read_dap::read_dap_file(std::path::Path::new(a[2]), false).unwrap();
                cache = Some((a[2].to_string(), r.table));
            }
            let t = variant(cache.as_ref().unwrap().1.clone(), a[3]);
            match lvmdap_rs::dap_extract_coeffs::dap_extract_coeffs(&t, seed) {
                Ok(r) => { std::fs::write(a[4], dump(&r)).unwrap(); "OK".to_string() }
                Err(e) => format!("ERR {e}"),
            }
        };
        println!("{}", out.replace('\n', "\\n"));
        std::io::stdout().flush().unwrap();
    }
}
'''


def canon(tab):
    lines = []
    for name in tab.colnames:
        c = tab[name]
        a = np.asarray(c.data if hasattr(c, "mask") else c)
        m = np.asarray(c.mask) if hasattr(c, "mask") else None
        if a.dtype.kind == "f":
            v = a.astype(a.dtype.newbyteorder("="))
            raw = [f"{x:08x}" if v.dtype.itemsize == 4 else f"{x:016x}" for x in v.view(np.uint32 if v.dtype.itemsize == 4 else np.uint64)]
        elif a.dtype.kind in "iub":
            raw = [str(int(x)) for x in a]
        else:
            raw = [str(x) for x in a]
        vals = ["*" if (m is not None and m[i]) else raw[i] for i in range(len(raw))]
        ms = "None" if m is None else "".join("1" if x else "0" for x in m)
        unit = "None" if c.unit is None else str(c.unit)
        desc = "None" if c.description is None else str(c.description)
        lines.append(f"{name}\t{a.dtype}\t{ms}\t{unit}\t{desc}\t{chr(31).join(vals)}\n")
    return "".join(lines)


def variant(t, v):
    t = t.copy()
    def n_of(name):
        try:
            return int(name.rsplit("_", 1)[1])
        except ValueError:
            return None
    if v == "first10":
        t.remove_columns([c for c in t.colnames if "_rsp_" in c and not (n_of(c) is not None and n_of(c) <= 10)])
    elif v == "one":
        t.remove_columns([c for c in t.colnames if "_rsp_" in c and n_of(c) != 5])
    elif v == "noW":
        t.remove_columns([c for c in t.colnames if c.startswith("W_rsp_")])
    elif v == "badid":
        t["id"] = np.char.replace(np.asarray(t["id"]).astype(str), ".", "-")
    return t


def main():
    import tempfile
    n = ok = 0
    rng = random.Random(int(SEED))
    alphabet = [chr(c) for c in list(range(48, 123)) + [0xe9, 0xf1, 0x3b1, 0x4e2d, 0x1f600]]
    sets = [[str(k) for k in range(1, 343)], [str(k) for k in range(1, 11)], ["5"], [],
            [str(k) for k in range(1, 343)] + [str(k) for k in range(1, 50)]]
    for _ in range(20):
        sets.append(["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12))) for _ in range(rng.randint(1, 3000))])
    with native_driver(None, DRIVER) as run, tempfile.TemporaryDirectory() as tmp:
        def call(line):
            return run((line + "\n").encode()).decode().rstrip("\n")
        sn = sok = 0
        for items in sets:
            if any("\t" in s or "\x1f" in s or "\n" in s for s in items):
                continue
            want = "\x1f".join(list(set(items)))
            got = call("\t".join(["SET", SEED, "\x1f".join(items)]))
            sn += 1
            sok += got == want
            if got != want:
                print(f"set order MISMATCH ({len(items)} items)")
        print(f"set order: {sok}/{sn}")
        n += sn; ok += sok
        for path in sys.argv[2:]:
            name = Path(path).name.split(".")[0]
            base = read_DAP_file(path, verbose=False)
            for v in ("all", "first10", "one", "noW", "badid"):
                try:
                    want = canon(DAP_extract_coeffs(variant(base, v)))
                except Exception as e:  # noqa: BLE001
                    want = f"ERR {type(e).__name__}: {e}"
                out = Path(tmp) / f"{name}.{v}.txt"
                r = call("\t".join(["DAP", SEED, path, v, str(out)]))
                got = out.read_text() if r == "OK" else r
                n += 1
                if got == want:
                    ok += 1
                else:
                    gl, wl = got.splitlines(), want.splitlines()
                    bad = [(a, b) for a, b in zip(wl, gl) if a != b]
                    print(f"{name}:{v}: MISMATCH lines {len(wl)}/{len(gl)}, {len(bad)} columns differ")
                    for a, b in bad[:3]:
                        fa, fb = a.split("\t"), b.split("\t")
                        if len(fa) < 6 or len(fb) < 6:
                            print(f"   {a[:200]!r} | {b[:200]!r}")
                            continue
                        head = [(k, x, y) for k, (x, y) in enumerate(zip(fa[:5], fb[:5])) if x != y]
                        va, vb = fa[5].split("\x1f"), fb[5].split("\x1f")
                        d = [(k, x, y) for k, (x, y) in enumerate(zip(va, vb)) if x != y]
                        print(f"   {fa[0]}: header diffs {[(k, x[:40], y[:40]) for k, x, y in head]}; {len(d)} values differ {d[:3]}")
            print(f"{name}: {ok}/{n}")
    print(f"DAP_extract_coeffs + set order (PYTHONHASHSEED={SEED}): {ok}/{n} identical")
    sys.exit(0 if ok == n else 1)


main()
