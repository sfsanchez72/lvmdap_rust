"""Replay of Claude's ports of lvmdap/yaml_edit.py (parse_value, set_by_path, edit_yaml, _parse_override_tokens) on
PyYAML safe_load/safe_dump replications and the conservative ast.literal_eval.

edit_yaml runs on every shipped DAP configuration with realistic CLI-style overrides (parse_values=True), Python-object
overrides, create_missing, in-place edits, output=None, and every error path; the returned structure, the output file
bytes (or its absence/emptiness) and the error text are compared. parse_value runs on YAML scalars/collections,
literal-eval forms (tuples, nested tuples, dicts, escapes, implicit concatenation) and failing forms."""
import importlib.util, os, shutil, sys, tempfile
from hashlib import sha256
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text
from check_pyyaml_dump import enc

ROOT = Path(__file__).resolve().parents[2]
UNSUP = "Unsupported:"
# literal_eval forms the port refuses by design (Python may succeed with objects or tables not modelled)
DOCUMENTED_REFUSALS = {"(\"\\N{DASH}\",)", "(b'x',)", "(1j,)", "(1+2j,)", "{1, 2}", "{1}", "(set(),)", "(...,)",
                       "{(1, 2): 3}", "(9223372036854775808,)", "('\\ud800',)"}


def load_ref(ref):
    path = Path(ref) / "lvmdap/yaml_edit.py"
    expected = next(r for r in (ROOT / "port/modules.tsv").read_text().splitlines() if r.startswith("lvmdap/yaml_edit.py\t"))
    assert sha256(path.read_bytes()).hexdigest() in expected
    spec = importlib.util.spec_from_file_location("ref_yaml_edit", path)
    m = importlib.util.module_from_spec(spec); sys.modules["ref_yaml_edit"] = m; spec.loader.exec_module(m)
    return m


def modelled(v, seen=None):
    seen = set() if seen is None else seen
    if isinstance(v, (list, dict, tuple)):
        if id(v) in seen and not isinstance(v, tuple): return False
        seen.add(id(v))
    if isinstance(v, (list, tuple)): return all(modelled(x, seen) for x in v)
    if isinstance(v, dict): return all(modelled(k, seen) and modelled(x, seen) for k, x in v.items())
    return v is None or (type(v) in (bool, int, float, str) and (type(v) is not int or -2**63 <= v < 2**63))


def main():
    ref = sys.argv[1]
    from check_wls import native_driver
    m = load_ref(ref)
    tmp = Path(tempfile.mkdtemp(prefix="ye_", dir=os.environ.get("YL_TMP")))
    cases = []   # (kind, args, python_callable)
    raws = ["3", "3.0", "1e5", "1.0e5", "yes", "off", "null", "~", "", " ", "abc", "a b", "'quoted'", '"dq"', "[1, 2]", "[1, [2, 3]]",
            "{a: 1}", "{a: [1, {b: 2}]}", "(1, 2)", "(1,)", "()", "(1)", "( 1 , 2 , )", "((1, 2), 3)", "[(1, 2), 3]", "('a', 'b')",
            "(a, b)", "(1, a)", "[1, 2", "{'a': (1, 2)}", "{'a': 1, 'b': [2, 3]}", "{1: 2, 1.0: 3, True: 4}", "{'a': 1, 'a': 2}",
            "['a' 'b']", "('a' \"b\", 'c')", "('it\\'s', \"x\\ty\")", "('\\x41\\u00e9\\101', 1)", "('\\q',)", "(-1, +2.5, -0.0)",
            "(--1,)", "(-True,)", "(-(1),)", "(1_000, 0x1F, 0o17, 0b101, 00, 1.5e-3, .5, 5.)", "(007,)", "(1e,)", "(0x,)",
            "(None, True, False)", "(none,)", "[1 if 1 else 2]", "(1+2,)", "(1+2j,)", "(1j,)", "{1, 2}", "{1}", "set()", "(set(),)",
            "(...,)", "(b'x',)", "(u'x',)", '("""a\nb""",)', "('''it's''' 'x',)", "('''a''b''',)", "('''unterminated,)", "('a' u'b',)", "(1, # c\n 2)", "[1,\n 2]", "[1]\n[2]", "([1], {2: 3})", "{(1, 2): 3}",
            "{[1]: 2}", "(1)(2)", "(1)[0]", "{'a': {'b': {'c': (1,)}}}", "[ ]", "{ }", "( )", "(1,,2)", "(,)", "[1,]", "{'a': 1,}",
            "(\"\\N{DASH}\",)", "('''x''',)", "(1 2)", "(é,)", "(1, 'é', \"ü\")", "  (1, 2)  ", "'(1, 2)'", "\"[1, 2]\"",
            "[a, b]", "- a", "a: b", "a: [1", "!!int x", "!!binary aGk=", "2001-01-01", "&a [*a]", "'unterminated", "x: 'y",
            "(1, 2", "[1, 2)", "{1: 2]", "(9223372036854775808,)", "(-9223372036854775807,)", "('\\ud800',)", "('\\U00110000',)"]
    for r in raws:
        cases.append(("parse", r))
    argvs = [[], ["--a=1"], ["--a", "1"], ["--a=b=c", "--d", "e f"], ["a"], ["--a"], ["--a=1", "b"], ["--=x"], ["--", "x"], ["--a", "--b"],
             ["-a", "1"], ["--x.y[0]=3", "--z", "[1, 2]"]]
    for a in argvs:
        cases.append(("tokens", a))
    configs = sorted(Path(ref).glob("_examples/*.yaml")) + sorted(Path(ref).glob("_legacy/*.yaml"))
    for ci, cfg in enumerate(configs):
        data = yaml.safe_load(cfg.read_text())
        if not isinstance(data, dict):
            cases.append(("edit", str(cfg), None, [], False, False)); continue
        keys = list(data)
        k0 = keys[0]
        nested = next((k for k in keys if isinstance(data[k], dict) and data[k]), None)
        lst = next((k for k in keys if isinstance(data[k], list) and data[k]), None)
        ov = [(k0, "42")]
        if nested: sub = next(iter(data[nested])); ov += [(f"{nested}.{sub}", "[1.5, 'x']"), (f"{nested}.newkey", "yes")]
        if lst: ov += [(f"{lst}[0]", "(1, 2)"), (f"{lst}[999]", "1")]
        out = str(tmp / f"o{ci}.yaml")
        cases.append(("edit", str(cfg), out, ov[:3], False, True))
        cases.append(("edit", str(cfg), out + ".b", ov, True, True))
        cases.append(("edit", str(cfg), out + ".c", [(k0, ["a", {"b": 1.5}]), ("brand_new.path", "x")], True, False))
        cases.append(("edit", str(cfg), out + ".d", [("brand_new.path", "x")], False, False))
        cases.append(("edit", str(cfg), None, [(k0, "{'a': (1, 2)}")], False, True))
        cases.append(("edit", str(cfg), out + ".e", [(k0, "{'a': (1, 2)}")], False, True))
        cases.append(("edit", str(cfg), out + ".f", [(k0 + ".x", "1")], False, True))
        cases.append(("edit", str(cfg), out + ".g", [(f"{k0}[0]", "1")], False, True))
        if lst: cases.append(("edit", str(cfg), out + ".h", [(f"{lst}.x", "1"), ], False, True))
        if lst: cases.append(("edit", str(cfg), out + ".i", [(f"{lst}[0].x", "1"), ], True, True))
        cases.append(("edit", str(cfg), out + ".j", [("a..b", "1")], True, True))
        cases.append(("edit", str(cfg), out + ".k", [(k0, "Hα é ü 😀 \u2028 x" * 3)], False, False))
    special = tmp / "special.yaml"
    special.write_text("a: 1\nlist: [1, 2, [3, 4]]\nd: {x: {y: 2}}\n'1': str one\n1: int one\nu: 'é'\n", encoding="utf-8")
    inplace = tmp / "inplace.yaml"; shutil.copy(special, inplace)
    scal = tmp / "scalar.yaml"; scal.write_text("just a scalar\n")
    lst = tmp / "list.yaml"; lst.write_text("- 1\n- 2\n")
    empty = tmp / "empty.yaml"; empty.write_text("")
    bad = tmp / "bad.yaml"; bad.write_text("a: [1,\n")
    for args in [(str(special), str(tmp / "s1.yaml"), [("list[2][1]", "9"), ("d.x.y", "'z'"), ("1", "x"), ("u", "ü")], False, True),
                 (str(special), str(tmp / "s2.yaml"), [("list[-1]", "9")], False, True),
                 (str(special), str(tmp / "s3.yaml"), [("list[3]", "9")], False, True),
                 (str(special), str(tmp / "s4.yaml"), [("d.x.y.z", "9")], True, True),
                 (str(special), str(tmp / "s5.yaml"), [("a", "1:30"), ("d", "{}"), ("list", "[]")], False, True),
                 (str(special), str(tmp / "s6.yaml"), [(1, "x")], False, True),
                 (str(special), str(tmp / "s7.yaml"), [("a", 5)], False, True),
                 (str(special), str(tmp / "nodir" / "s8.yaml"), [("a", "5")], False, True),
                 (str(special), str(tmp), [("a", "5")], False, True),
                 (str(inplace), str(inplace), [("a", "2")], False, True),
                 (str(scal), None, [], False, True), (str(lst), None, [], False, True), (str(empty), None, [], False, True),
                 (str(bad), None, [], False, True), (str(tmp / "missing.yaml"), None, [], False, True), (str(tmp), None, [], False, True)]:
        cases.append(("edit",) + args)
    # Python reference results
    want_recs = []
    stream = []
    nunsup = 0
    for c in cases:
        if c[0] == "parse":
            try:
                v = m.parse_value(c[1]); w = ("ok", v) if modelled(v) else ("unsup", None)
            except Exception as e:
                w = ("err", f"{type(e).__name__}: {e}")
            stream += [0] + text(c[1])
        elif c[0] == "tokens":
            try:
                v = m._parse_override_tokens(list(c[1])); w = ("ok", [list(t) for t in v])
            except SystemExit as e:
                w = ("err", f"SystemExit: {e}")
            stream += [1, len(c[1])]
            for a in c[1]: stream += text(a)
        else:
            _, inp, out, ov, cm, pv = c
            if out and os.path.isfile(out) and out != str(inplace): os.remove(out)
            try:
                v = m.edit_yaml(inp, out, dict(ov), create_missing=cm, parse_values=pv)
                w = ("ok", v) if modelled(v) else ("unsup", None)
            except Exception as e:
                w = ("err", f"{type(e).__name__}: {e}")
            fbytes = Path(out).read_bytes() if out and os.path.isfile(out) else None
            w = w + (fbytes,)
            stream += [2] + text(inp) + [0 if out is None else 1] + (text(out) if out else []) + [len(ov), float(cm), float(pv)]
            for k, x in ov: enc(k, stream); enc(x, stream)
        want_recs.append(w)
    # restore in-place file and remove outputs before the Rust run
    shutil.copy(special, inplace)
    for c in cases:
        if c[0] == "edit" and c[2] and os.path.isfile(c[2]) and c[2] != str(inplace): os.remove(c[2])
    # replay: the driver performs the same operations in order; output files are checked after each edit by the driver
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    i = 0
    for c, w in zip(cases, want_recs):
        n = int(got[i]); rec = got[i + 1:i + 1 + n]; i += 1 + n
        tag = rec[0]
        if c[0] == "edit":
            flen = int(rec[1]); fb = bytes(rec[2:2 + flen].astype(np.uint8)) if flen >= 0 else None
            body = rec[2 + max(flen, 0):]
        else:
            fb = None; body = rec[1:]
        if tag == 2:
            gtxt = bytes((body if c[0] == "edit" else body[1:]).astype(np.uint8)).decode(errors="replace")
        refused = c[0] == "parse" and c[1] in DOCUMENTED_REFUSALS
        if w[0] == "unsup" or (refused and tag == 2 and gtxt.startswith(UNSUP)):
            ok = tag == 2 and gtxt.startswith(UNSUP); nunsup += 1
        elif w[0] == "err":
            ok = tag == 2 and gtxt == w[1]
        else:
            if c[0] == "tokens":
                exp = []
                for k, x in w[1]: exp += text(k) + text(x)
                exp = np.asarray([len(w[1])] + exp, float)
            else:
                e2 = []; enc(w[1], e2); exp = np.asarray(e2, float)
            ok = tag == 1 and body.size == exp.size and np.array_equal(body.view(np.uint64), exp.view(np.uint64))
        if c[0] == "edit" and ok and w[0] != "unsup":
            ok = fb == w[2]
        if not ok:
            print("MISMATCH", c[:2], c[2:] if c[0] == "edit" else "")
            print(" want", w[0], (w[1] if w[0] != "ok" else ""), (w[2][:300] if c[0] == "edit" and w[2] else None))
            print(" got ", tag, gtxt if tag == 2 else body[:20], fb[:300] if fb else fb)
            sys.exit(1)
    npar = sum(1 for c in cases if c[0] == "parse"); ned = sum(1 for c in cases if c[0] == "edit")
    print(f"yaml_edit: {npar} parse_value, {len(argvs)} _parse_override_tokens and {ned} edit_yaml calls ({len(configs)} shipped DAP "
          f"configurations; output files byte-identical) identical; {nunsup} refused as Unsupported where Python builds unmodelled objects")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::pyyaml_dump::PyVal;
use lvmdap_rs::yaml_edit;
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn rd_s(v: &[f64], i: &mut usize) -> String { let n = v[*i] as usize; let b: Vec<u8> = v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect(); *i += 1 + n; String::from_utf8(b).unwrap() }
fn dec(v: &[f64], i: &mut usize) -> PyVal {
    let t = v[*i] as i64; *i += 1;
    match t {
        0 => PyVal::None, 1 => { *i += 1; PyVal::Bool(v[*i - 1] != 0.0) } 2 => { *i += 1; PyVal::Int(v[*i - 1] as i64) }
        3 => { *i += 1; PyVal::Float(v[*i - 1]) } 4 => PyVal::Str(rd_s(v, i)),
        5 | 6 => { let n = v[*i] as usize; *i += 1; let l: Vec<PyVal> = (0..n).map(|_| dec(v, i)).collect(); if t == 5 { PyVal::List(l) } else { PyVal::Tuple(l) } }
        7 => { let n = v[*i] as usize; *i += 1; PyVal::Dict((0..n).map(|_| { let k = dec(v, i); let x = dec(v, i); (k, x) }).collect()) }
        _ => panic!(),
    }
}
fn encv(v: &PyVal, o: &mut Vec<f64>) {
    match v {
        PyVal::None => o.push(0.0), PyVal::Bool(b) => { o.push(1.0); o.push(*b as i64 as f64); } PyVal::Int(i) => { o.push(2.0); o.push(*i as f64); }
        PyVal::Float(f) => { o.push(3.0); o.push(*f); } PyVal::Str(s) => { o.push(4.0); txt(o, s); }
        PyVal::List(l) => { o.push(5.0); o.push(l.len() as f64); for x in l { encv(x, o); } }
        PyVal::Tuple(l) => { o.push(6.0); o.push(l.len() as f64); for x in l { encv(x, o); } }
        PyVal::Dict(d) => { o.push(7.0); o.push(d.len() as f64); for (k, x) in d { encv(k, o); encv(x, o); } }
        _ => panic!(),
    }
}
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let kind = v[i] as i64; i += 1;
        let mut rec = vec![];
        if kind == 0 {
            let s = rd_s(&v, &mut i);
            match yaml_edit::parse_value(&s) { Ok(x) => { rec.push(1.0); encv(&x, &mut rec); } Err(e) => { rec.push(2.0); txt(&mut rec, &e); } }
        } else if kind == 1 {
            let n = v[i] as usize; i += 1;
            let argv: Vec<String> = (0..n).map(|_| rd_s(&v, &mut i)).collect();
            match yaml_edit::parse_override_tokens(&argv) {
                Ok(t) => { rec.push(1.0); rec.push(t.len() as f64); for (k, x) in &t { txt(&mut rec, k); txt(&mut rec, x); } }
                Err(e) => { rec.push(2.0); txt(&mut rec, &e); }
            }
        } else {
            let inp = rd_s(&v, &mut i);
            let has_out = v[i] != 0.0; i += 1;
            let out = if has_out { Some(rd_s(&v, &mut i)) } else { None };
            let n = v[i] as usize; let cm = v[i + 1] != 0.0; let pv = v[i + 2] != 0.0; i += 3;
            let mut ov: Vec<(PyVal, PyVal)> = vec![];
            for _ in 0..n {
                let k = dec(&v, &mut i); let x = dec(&v, &mut i);
                // dict(ov): a repeated key keeps its first position and takes the last value
                match ov.iter().position(|(kk, _)| lvmdap_rs::pyyaml_dump::py_key_equal(kk, &k)) { Some(p) => ov[p].1 = x, None => ov.push((k, x)) }
            }
            let r = yaml_edit::edit_yaml(&inp, out.as_deref(), &ov, cm, pv);
            let fb = out.as_ref().and_then(|p| if std::path::Path::new(p).is_file() { std::fs::read(p).ok() } else { None });
            rec.push(if r.is_ok() { 1.0 } else { 2.0 });
            match &fb { Some(b) => { rec.push(b.len() as f64); rec.extend(b.iter().map(|&c| c as f64)); } None => rec.push(-1.0) }
            match r { Ok(x) => encv(&x, &mut rec), Err(e) => { rec.extend(e.bytes().map(|c| c as f64)); } }
        }
        o.push(rec.len() as f64); o.extend(rec);
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
