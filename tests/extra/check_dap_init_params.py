"""Replay of src/dap_core_params.rs against the pinned `dap_core.initialize_dap_parameters` on argparse Namespaces
built from every shipped DAP configuration (_examples/*.yaml, _legacy/*.yaml, loaded with yaml.safe_load), with
random subsets of keys removed, re-ordered and flux_scale/flux_scale_org perturbed (the [-1, 1] sentinel with
int/float/bool spellings, short lists, strings, dicts, None, missing attributes). The final ordered __dict__ (types
and float bits), the printed text and the exception type/message are compared."""
import argparse, contextlib, io, random, sys
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text
from check_pyyaml_dump import enc


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver, reference
    g = {"np": np}
    reference(str(ref), "lvmdap/dap_core.py", {"initialize_dap_parameters"}, g)
    f = g["initialize_dap_parameters"]
    rng = random.Random(2585)
    configs = sorted(ref.glob("_examples/*.yaml")) + sorted(ref.glob("_legacy/*.yaml"))
    bases = [c for c in (yaml.safe_load(p.read_text()) for p in configs) if isinstance(c, dict)]
    fs_variants = [[-1, 1], [-1.0, 1.0], [-1, True], [-1], [], [0, 1], [-1, 2], (-1, 1), "-1", "ab", {0: -1, 1: 1}, {1: 1}, None, 5, [-1, "1"],
                   [float("nan"), 1], [-1, 1, 3], [True, 1], ["-1", 1]]
    org_variants = [[1.0, 2.0], (3, 4), "xy", {"a": 1, "b": 2}, [], None, 7, [[1, 2]], "MISSING"]
    want, stream, ncase = [], [], 0
    for k in range(900):
        cfg = dict(bases[k % len(bases)])
        items = list(cfg.items())
        if k % 3 == 1: rng.shuffle(items)
        items = [it for it in items if rng.random() > (0.0 if k % 4 == 0 else 0.25)]
        d = dict(items)
        if k % 2:
            d["flux_scale"] = fs_variants[(k // 2) % len(fs_variants)]
            o = org_variants[(k // 7) % len(org_variants)]
            if o == "MISSING": d.pop("flux_scale_org", None)
            else: d["flux_scale_org"] = o
        if k % 11 == 5: d.pop("flux_scale", None)
        ns = argparse.Namespace(**d)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                f(ns)
            res = [1] + text(buf.getvalue())
        except Exception as e:
            res = [2] + text(f"{type(e).__name__}: {e}")
        out = list(vars(ns).items())
        want += res + [len(out)]
        for key, v in out: want += text(key); enc(v, want)
        stream += [len(d)]
        for key, v in d.items(): stream += text(key); enc(v, stream)
        ncase += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if got.size != want.size or not np.array_equal(got, want):
        n = min(got.size, want.size); bad = np.flatnonzero(got[:n] != want[:n]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"initialize_dap_parameters: {ncase} namespaces ({len(bases)} shipped configurations) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::pyyaml_dump::PyVal;
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn rd_s(v: &[f64], i: &mut usize) -> String { let n = v[*i] as usize; let b: Vec<u8> = v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect(); *i += 1 + n; String::from_utf8(b).unwrap() }
fn dec(v: &[f64], i: &mut usize) -> PyVal {
    let t = v[*i] as i64; *i += 1;
    match t {
        0 => PyVal::None, 1 => { *i += 1; PyVal::Bool(v[*i - 1] != 0.0) } 2 => { *i += 1; PyVal::Int(v[*i - 1] as i64) }
        3 => { *i += 1; PyVal::Float(v[*i - 1]) } 4 => PyVal::Str(rd_s(v, i)),
        5 | 6 => { let n = v[*i] as usize; *i += 1; let l: Vec<PyVal> = (0..n).map(|_| dec(v, i)).collect(); if t == 5 { PyVal::List(l) } else { PyVal::Tuple(l) } }
        7 => { let n = v[*i] as usize; *i += 1; PyVal::Dict((0..n).map(|_| { let k = dec(v, i); let x = dec(v, i); (k, x) }).collect()) }
        _ => panic!("unexpected tag {t}"),
    }
}
fn enc(x: &PyVal, o: &mut Vec<f64>) {
    match x {
        PyVal::None => o.push(0.0), PyVal::Bool(b) => o.extend([1.0, *b as i64 as f64]), PyVal::Int(n) => o.extend([2.0, *n as f64]),
        PyVal::Float(f) => o.extend([3.0, *f]), PyVal::Str(s) => { o.push(4.0); txt(o, s) }
        PyVal::List(l) | PyVal::Tuple(l) => { o.push(if matches!(x, PyVal::List(_)) { 5.0 } else { 6.0 }); o.push(l.len() as f64); for y in l { enc(y, o) } }
        PyVal::Dict(d) => { o.push(7.0); o.push(d.len() as f64); for (k, y) in d { enc(k, o); enc(y, o) } }
        _ => panic!("unexpected value"),
    }
}
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let n = v[i] as usize; i += 1;
        let mut ns: Vec<(String, PyVal)> = (0..n).map(|_| { let k = rd_s(&v, &mut i); (k, dec(&v, &mut i)) }).collect();
        match lvmdap_rs::dap_core_params::initialize_dap_parameters(&mut ns) {
            Ok(s) => { o.push(1.0); txt(&mut o, &s) }
            Err(e) => { assert!(!e.starts_with("Unsupported")); o.push(2.0); txt(&mut o, &e) }
        }
        o.push(ns.len() as f64);
        for (k, x) in &ns { txt(&mut o, k); enc(x, &mut o) }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
