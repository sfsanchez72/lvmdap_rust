"""Replay of Claude's PyYAML 6.0.3 safe_dump port (src/pyyaml_dump.rs) and dap_core._info_yaml_value / dap_info_table.

Inputs:
  * every top-level key/value of the shipped DAP configurations (_examples/*.yaml, _legacy/*.yaml) as the
    vars(args)-like dict create_dap_info_hdu receives, plus each whole configuration as the replay_config dump;
  * adversarial scalars for every resolver (bool/int/float/null/timestamp/merge/value/yaml, trailing-newline `$`),
    plain/single/double-quoted choice, 80-column folding, long (>122 char) complex keys, unicode escapes,
    line breaks, empty collections, nested lists/tuples/dicts, NumPy scalars, unrepresentable objects.
The text of every dump, the three dap_info_table columns and every error are compared exactly."""
import random, sys
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


class Opaque:
    def __repr__(self):
        return "<Opaque object>"


def enc(v, out):
    if v is None: out.append(0)
    elif isinstance(v, np.bool_): out += [8, float(bool(v))]
    elif isinstance(v, np.int64): out += [9, float(v)]
    elif isinstance(v, np.float64): out += [10, float(v)]
    elif isinstance(v, bool): out += [1, float(v)]
    elif isinstance(v, int): out += [2, float(v)]
    elif isinstance(v, float): out += [3, v]
    elif isinstance(v, str): out += [4] + text(v)
    elif isinstance(v, (list, tuple)):
        out += [5 if isinstance(v, list) else 6, len(v)]
        for x in v: enc(x, out)
    elif isinstance(v, dict):
        out += [7, len(v)]
        for k, x in v.items(): enc(k, out); enc(x, out)
    else: out += [11] + text(repr(v))


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver, reference
    g = {"np": np, "yaml": yaml, "Table": lambda d: d}
    reference(str(ref), "lvmdap/dap_core.py", {"_info_yaml_value", "dap_info_table"}, g)
    rng = random.Random(4321)
    cases = []  # (kind, value): kind 0 = safe_dump(_info_yaml_value(v)), 1 = dap_info_table(dict v)
    configs = sorted(ref.glob("_examples/*.yaml")) + sorted(ref.glob("_legacy/*.yaml"))
    for p in configs:
        cfg = yaml.safe_load(p.read_text())
        if isinstance(cfg, dict):
            cases.append((1, cfg)); cases.append((0, cfg))
    tricky = ["", " ", "a", "-", "- a", "-a", "?", "? x", ":", "a: b", "a:b", "a #c", "a#c", "#c", "---", "--- x", "...", "...x",
              "yes", "No", "ON", "off", "true\n", "TRUE", "y", "n", "~", "null", "NULL", "Null", "nul", "<<", "=", "!", "&", "*", "!x",
              "0", "-0", "+12", "012", "08", "0b101", "0x1F", "0xg", "1_000", "1:30", "190:20:30", "1:30.5", "1.", ".5", "-.5e+3",
              "1e5", "1.0e5", "1.0e+5", "1e+5", ".inf", "-.Inf", ".NaN", ".nan\n", "2001-12-14", "2001-12-14t21:59:43.10-05:00",
              "2001-12-14 21:59:43.10 -5", "2002-12-14 1:2:3Z", "2001-1-1", "a\nb", "a\n\nb", "\nlead", "trail\n", "a \nb", "a\n b",
              " lead", "trail ", "it's", 'say "hi"', "back\\slash", "tab\tin", "nul\0x", "bell\x07", "é", "Hα flux", "λ5007",
              "\u2028", "\x85", "\ufeff", "😀", "@at", "`tick", "%pct", "|pipe", ">gt", "[x]", "{x}", "a,b", "a[0]", "a{b}", "a?b",
              "word " * 30, "x" * 90 + " " + "y" * 10, ("ab cd " * 25).strip(), "z" * 130, "q'" * 50 + " " + "w" * 40,
              ("é " * 60).strip(), "a" * 78 + "\\" + " b" * 10, "\x01" * 30 + " " + "\x02" * 40, " " + "x " * 50]
    floats = [0.0, -0.0, 1.0, 0.1, 1e16, 1e-5, 1.5e300, 5e-324, 123456789.123, float("nan"), float("inf"), -float("inf"), 2.0 ** 53, 1e22]
    ints = [0, 1, -1, 2 ** 31, -2 ** 40, 4294967295]
    scal = tricky + floats + ints + [None, True, False, np.float64(2.5), np.int64(-7), np.bool_(True)]
    for v in scal:
        cases.append((0, v))
    cases.append((1, {f"k{i}": v for i, v in enumerate(scal)}))
    cases.append((1, {v: i for i, v in enumerate(tricky)}))
    nested = [[], {}, [[]], [{}], {"a": []}, {"a": {}}, [1, [2, [3, []]]], {"a": {"b": {"c": [1, "x: y"]}}}, (1, 2), (1,), ("a", (2.5, None)),
              {"t": (1, 2)}, [np.float64(1.0), np.int64(3), np.bool_(False)], {(1, 2): "tuplekey"}, {1: "int key", 2.5: "f", None: "n", True: "b"},
              {"x" * 125: 1}, {"y" * 122: 2}, {"y" * 123: 3}, {"": "empty key"}, {"a\nb": "multiline key"}, [Opaque()], {"o": Opaque()},
              {"long": ["word " * 25, "it's " * 20]}, [["deep", ["er", {"k": "v\nw"}]]], {1: 1, 1.0: 2}]
    for v in nested:
        cases.append((0, v))
    cases.append((1, {f"n{i}": v for i, v in enumerate(nested)}))
    for _ in range(300):
        alphabet = "ab :#-'\"\\\n\t?,[]{}é0123456789.e+_x~!&*|>%@`\x00\x07"
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 100)))
        cases.append((0, s)); cases.append((0, {s: [s, {s: s}]}))
    want, stream = [], []
    for kind, v in cases:
        try:
            if kind == 0:
                want += [1] + text(yaml.safe_dump(g["_info_yaml_value"](v), sort_keys=False))
            else:
                t = g["dap_info_table"](v)
                want += [1, len(t["param"])]
                for col in ("param", "value", "value_yaml"):
                    for s in t[col]: want += text(str(s))
        except Exception as e:
            name = type(e).__name__
            want += [2] + text(f"{name}: {e}")
        stream.append(kind)
        enc(v if kind == 0 else dict(v), stream)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or not np.array_equal(got, want):
        # decode the first differing case
        gi = wi = 0
        for k, (kind, v) in enumerate(cases):
            def take(a, i):
                j = i + 1
                if a[i] == 2 or kind == 0:
                    n = int(a[j]); return a[i:j + 1 + n], j + 1 + n
                rows = int(a[j]); j += 1
                for _ in range(3 * rows): j += 1 + int(a[j])
                return a[i:j], j
            gseg, gi = take(got, gi); wseg, wi = take(want, wi)
            if gseg.size != wseg.size or not np.array_equal(gseg, wseg):
                print("first mismatch case", k, kind, repr(v)[:200])
                print(" got ", bytes(np.clip(gseg[2:], 0, 255).astype(np.uint8))[:400])
                print(" want", bytes(np.clip(wseg[2:], 0, 255).astype(np.uint8))[:400])
                break
        sys.exit(1)
    nerr = sum(1 for _ in range(0))
    print(f"pyyaml safe_dump: {len(cases)} cases ({len(configs)} shipped DAP configurations) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::pyyaml_dump::{PyVal, safe_dump, info_yaml_value, dap_info_table};
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn rd_s(v: &[f64], i: &mut usize) -> String { let n = v[*i] as usize; let b: Vec<u8> = v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect(); *i += 1 + n; String::from_utf8(b).unwrap() }
fn dec(v: &[f64], i: &mut usize) -> PyVal {
    let t = v[*i] as i64; *i += 1;
    match t {
        0 => PyVal::None,
        1 => { *i += 1; PyVal::Bool(v[*i - 1] != 0.0) }
        2 => { *i += 1; PyVal::Int(v[*i - 1] as i64) }
        3 => { *i += 1; PyVal::Float(v[*i - 1]) }
        4 => PyVal::Str(rd_s(v, i)),
        5 | 6 => { let n = v[*i] as usize; *i += 1; let l: Vec<PyVal> = (0..n).map(|_| dec(v, i)).collect(); if t == 5 { PyVal::List(l) } else { PyVal::Tuple(l) } }
        7 => { let n = v[*i] as usize; *i += 1; PyVal::Dict((0..n).map(|_| { let k = dec(v, i); let x = dec(v, i); (k, x) }).collect()) }
        8 => { *i += 1; PyVal::NpBool(v[*i - 1] != 0.0) }
        9 => { *i += 1; PyVal::NpInt64(v[*i - 1] as i64) }
        10 => { *i += 1; PyVal::NpFloat64(v[*i - 1]) }
        _ => PyVal::Other(rd_s(v, i)),
    }
}
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let kind = v[i]; i += 1;
        let val = dec(&v, &mut i);
        if kind == 0.0 {
            match info_yaml_value(&val).and_then(|x| safe_dump(&x)) { Ok(t) => { o.push(1.0); txt(&mut o, &t); } Err(e) => { o.push(2.0); txt(&mut o, &e); } }
        } else {
            let PyVal::Dict(d) = val else { panic!() };
            match dap_info_table(&d) {
                Ok(rows) => {
                    o.push(1.0); o.push(rows.len() as f64);
                    for r in &rows { txt(&mut o, &r.0); } for r in &rows { txt(&mut o, &r.1); } for r in &rows { txt(&mut o, &r.2); }
                }
                Err(e) => { o.push(2.0); txt(&mut o, &e); }
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
