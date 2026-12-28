"""Replay of Claude's ports of _cmdline/pointing_type.number, lv_result and other_result.

number: values as the pinned seed catalogue (_legacy/lvm_LV_galaxies.csv) provides them (every cell as str, and
the numeric columns as float/int), masked values, None, and float() edge strings (whitespace, underscores, signs,
inf/nan spellings, exponents, invalid forms). lv_result/other_result: the records for every catalogue row."""
import csv
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    import math
    g = {"np": np, "math": math}
    reference(ref, "lvmdap/_cmdline/pointing_type.py", {"number", "lv_result", "other_result"}, g)
    rows = list(csv.reader(open(Path(ref) / "_legacy/lvm_LV_galaxies.csv")))
    strs = [c for r in rows for c in r][:3000]
    strs += [" 1.5 ", "1_000", "1__0", "_1", "1_", "+inf", "-Infinity", "nAn", "--1", "1e", "1e-3", ".5", "5.", "1_0.2_5", "0x10", "", " ",
             "\x1f2\x1f", "\u00a03", "1.5e+3_0", "1d3", "١", "++1", "+-1", "-nan", "infinit", "1e5_", "٣.٥", "1_٢", "\u2003-2\u2003", "1\u00a02"]
    stream, want = [], []
    for s in strs:
        b = s.encode(); stream += [1, len(b), *b]; want.append(g["number"](s))
    for v in [np.ma.masked, None, 3.25, -0.0, 7, np.nan]:
        kind = 2 if v is np.ma.masked else 3 if v is None else 4 if isinstance(v, float) else 5
        stream += [kind, float(v) if kind >= 4 else 0.0]; want.append(g["number"](v))
    recs = []
    for r in rows[1:200]:
        name = r[0]; z = g["number"](r[1]) if len(r) > 1 else math.nan
        a = g["lv_result"](name, z, "catalog"); b_ = g["other_result"](name)
        recs.append(a); recs.append(b_)
        bn = name.encode(); stream += [6, len(bn), *bn, z]
    with native_driver(None, DRIVER) as run:
        raw = run(np.array(stream, float).tobytes())
    n = len(want)
    got = np.frombuffer(raw[:8 * n], dtype=float)
    txt = raw[8 * n:].decode().split("\n")[:-1]
    exp = [f"{d['type']}|{d['name']}|{d['redshift']!r}|{d['source']}" for d in recs]
    want = np.array(want, float)
    if (got.view("u8") != want.view("u8")).any() and not np.array_equal(got, want, equal_nan=True) or txt != exp:
        bad = [strs[i] for i in np.flatnonzero(~((got == want) | (np.isnan(got) & np.isnan(want))))[:5] if i < len(strs)]
        print("mismatch", bad, [(a, b) for a, b in zip(txt, exp) if a != b][:3]); sys.exit(1)
    print(f"pointing_type.number ({n} values from the pinned seed catalogue and edge strings) and lv_result/other_result "
          f"({len(recs)} records) matched exactly")


DRIVER = r"""
use lvmdap_rs::recipe_ports::{pointing_number, NumberArg, lv_result, other_result}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o, mut t) = (0usize, Vec::<f64>::new(), String::new());
    let pyr = |x: Option<f64>| match x { None => "None".to_string(), Some(z) if z.is_nan() => "nan".into(),
        Some(z) => { let s = format!("{z:?}"); s } };
    while i < v.len() {
        let kind = v[i] as i32; i += 1;
        match kind {
            1 => { let n = v[i] as usize; i += 1; let s = String::from_utf8(v[i..i + n].iter().map(|x| *x as u8).collect()).unwrap(); i += n; o.push(pointing_number(NumberArg::Str(&s))); }
            2 => { i += 1; o.push(pointing_number(NumberArg::Masked)); }
            3 => { i += 1; o.push(pointing_number(NumberArg::None)); }
            4 => { o.push(pointing_number(NumberArg::Float(v[i]))); i += 1; }
            5 => { o.push(pointing_number(NumberArg::Int(v[i] as i64))); i += 1; }
            _ => {
                let n = v[i] as usize; i += 1; let s = String::from_utf8(v[i..i + n].iter().map(|x| *x as u8).collect()).unwrap(); i += n;
                let z = v[i]; i += 1;
                for r in [lv_result(&s, z, "catalog"), other_result(&s)] {
                    t.push_str(&format!("{}|{}|{}|{}\n", r.kind, r.name.unwrap_or("None".into()), pyr(r.redshift), r.source));
                }
            }
        }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
    out.write_all(t.as_bytes()).unwrap();
}
"""

if __name__ == "__main__":
    main()
