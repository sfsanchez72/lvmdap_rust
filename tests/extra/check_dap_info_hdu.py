"""Replay of dap_core_params::create_dap_info_hdu against the pinned dap_core.create_dap_info_hdu: argparse
Namespaces built from every shipped DAP configuration (_examples/*.yaml, _legacy/*.yaml via yaml.safe_load), with
key subsets/re-orders and `extra` dicts that override existing keys (including 1 == 1.0 == True key equality) and
append new ones (str, int, float, None, lists, nested dicts, tuples), plus non-ASCII values (astropy's
UnicodeEncodeError). Compared: the written INFO extension bytes (header + data, as HDUList.writeto writes them) or the
exception type and message."""
import argparse, io, random, sys
from pathlib import Path
import numpy as np
import yaml
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text
from check_pyyaml_dump import enc


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver, reference
    g = {"np": np, "fits": fits, "yaml": yaml}
    reference(str(ref), "lvmdap/dap_core.py", {"create_dap_info_hdu", "dap_info_table", "_info_yaml_value"}, g)
    from astropy.table import Table
    g["Table"] = Table
    rng = random.Random(1409)
    configs = sorted(ref.glob("_examples/*.yaml")) + sorted(ref.glob("_legacy/*.yaml"))
    bases = [c for c in (yaml.safe_load(p.read_text()) for p in configs) if isinstance(c, dict)]
    extras = [None, {}, {"rsp_file": "override.fits.gz"}, {"dap_version": "2.1.6", "n_fib": 1944}, {"flux_scale": [-1.0, 1.0], "x": None},
              {"nested": {"a": [1, 2.5, "s"], "b": {"c": True}}}, {"t": (1, 2)}, {"auto_z": False, "new": 3.25}, {"comment": "Ångström"},
              {"label": "x\u2013y"}, {"f": float("nan"), "g": float("-inf"), "h": 1e300}, {"empty": "", "sp": "  a b  "}]
    want, stream, ncase = [], [], 0
    for k in range(600):
        items = list(bases[k % len(bases)].items())
        if k % 3 == 1: rng.shuffle(items)
        items = [it for it in items if rng.random() > (0.0 if k % 4 == 0 else 0.3)]
        if k % 37 == 9: items = []
        d = dict(items)
        ex = extras[k % len(extras)]
        if ex is not None and k % 5 == 2 and d:
            ex = dict(ex); ex[list(d)[0]] = rng.choice([1, 2.0, "s", None, [1, 2]])
        ns = argparse.Namespace(**d)
        try:
            hdu = g["create_dap_info_hdu"](ns, extra=ex)
            b = io.BytesIO(); fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(b); raw = b.getvalue()[2880:]
            want += [1, len(raw), *raw]
        except Exception as e:
            want += [2] + text(f"{type(e).__name__}: {e}")
        stream += [len(d)]
        for key, v in d.items(): stream += text(key); enc(v, stream)
        if ex is None: stream += [0]
        else:
            stream += [1, len(ex)]
            for key, v in ex.items(): enc(key, stream); enc(v, stream)
        ncase += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if got.size != want.size or not np.array_equal(got, want):
        n = min(got.size, want.size); bad = np.flatnonzero(got[:n] != want[:n]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"create_dap_info_hdu: {ncase} namespaces ({len(bases)} shipped configurations, extra overrides) identical ({want.size} values)")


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
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let n = v[i] as usize; i += 1;
        let ns: Vec<(String, PyVal)> = (0..n).map(|_| { let k = rd_s(&v, &mut i); (k, dec(&v, &mut i)) }).collect();
        let has = v[i] != 0.0; i += 1;
        let ex: Option<Vec<(PyVal, PyVal)>> = if has { let m = v[i] as usize; i += 1; Some((0..m).map(|_| { let k = dec(&v, &mut i); (k, dec(&v, &mut i)) }).collect()) } else { None };
        match lvmdap_rs::dap_core_params::create_dap_info_hdu(&ns, ex.as_deref()) {
            Ok((h, d)) => { let raw = lvmdap_rs::fits_table::hdu_bytes(&h, &d).unwrap(); o.push(1.0); o.push(raw.len() as f64); o.extend(raw.iter().map(|&x| x as f64)); }
            Err(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(&mut o, &e) }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
