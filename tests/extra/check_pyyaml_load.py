"""Replay of Claude's PyYAML 6.0.3 safe_load port (src/pyyaml_load.rs) against yaml.safe_load.

String inputs (marks with snippets) and file inputs (open(..., encoding='utf-8'): universal newlines, 4096-character
reader chunks whose printable check fires lazily, marks without snippets) are compared value-for-value (floats
bitwise) or error-text-for-error-text. Inputs: every shipped DAP configuration, a catalogue of scanner/parser/
composer/constructor paths (directives, tags, anchors, merges, block/flow scalars, folding, chomping, escapes,
errors), files longer than one chunk with late non-printable characters, and 2000 random YAML-ish documents."""
import os, random, sys, tempfile
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text
from check_pyyaml_dump import enc


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver
    tmp = Path(tempfile.mkdtemp(prefix="yl_", dir=os.environ.get("YL_TMP")))
    docs = []
    for p in sorted(ref.glob("_examples/*.yaml")) + sorted(ref.glob("_legacy/*.yaml")):
        docs.append(p.read_text())
    cat = [
        "", "#c", "a", "a: 1", "- a\n- b", "a: [1, 2", "\tx", "a: b: c", "- a\nb: 1", "{a: 1, a: 2}", "? [1]\n: x", "!!int abc", "!!bool maybe",
        "!foo x", "x\n--- y", "a: 'unterminated", 'key: "bad \\q"', "%YAML 2.0\n--- x", "%YAML 1.1\n--- x", "%YAML 1.1\n%YAML 1.1\n--- x",
        "%TAG !e! tag:example.com,2000:\n--- !e!foo x", "%FOO bar baz\n--- x", "a: *nope", "&a [*a]", "a: &x {b: 1}\nc: *x", "a: &x 1\nb: *x",
        "a: &x 1\nb: &x 2", "base: &b {x: 1, y: 2}\nd:\n  <<: *b\n  y: 3", "d:\n  <<: [{a: 1}, {a: 2, b: 3}]\n  c: 4", "d:\n  <<: 1",
        "d:\n  <<: [1]", "=: v\nk: 1", "x: =", "x: <<", "! 12", "!!str 12", "!!float 1e5", "!!float abc", "!!float ''", "!!int ''", "!!int 0x1F",
        "!!int 0b101", "!!int 017", "!!int 09", "!!int 1:30", "!!int -0x10", "!!int --5", "!!null x", "!!null [1]", "!!seq x", "!!map x",
        "!!str [1]", "!!bool Yes", "!<tag:yaml.org,2002:str> 5", "!<foo", "!e!x y", "!!binary aGk=", "2001-12-14", "!!set {a, b}",
        "yes", "No", "on", "OFF", "~", "null", "Null", "", "1_000", "1:30", "190:20:30.15", "0o17", "0x_1F", "012", "08", "+12", "-0", ".5",
        "1.", "1e5", "1.0e+5", "-.inf", ".NaN", "0b1_0", "1:60", "a\n  b\n  c", "a: |\n  x\n  y\n", "a: |-\n  x\n\n", "a: |+\n  x\n\n",
        "a: >\n  x\n  y\n\n  z\n", "a: >2\n   x\n  y\n", "a: |0\n x", "a: |9\n x", "a: |x", "a: | #c\n x", "a: |\n\n  x\n", "- |\n  a\n- b",
        "a: 'it''s'", 'a: "\\x41\\u00e9\\U0001F600\\n\\t\\\\\\"\\/\\N\\_\\L\\P\\0\\a\\b\\e\\f\\r\\v\\ "', 'a: "\\xZZ"', 'a: "x\n  y\n\n  z"',
        "a: 'x\n  y'", 'a: "x\\\n  y"', "a: \"x\n--- y\"", "a: 'x", "[a, b, {c: d}, [e]]", "{a: [1, 2], b: {c: d}}", "[a: 1, b]",
        "{a, b: c}", "[? a : b]", "{? a}", "[,]", "{,}", "[a,]", "{a: b,}", "[a b]", "]", "}", "a: ]", "a: }", "a: [b, c]]", "{a: 1}}",
        "a:\n- b\n- c", "a:\n  - b\n  -\n  - d", "- - a\n  - b\n- c", "? a\n? b\n: c", "? |\n  x\n: y", "a: b\n c: d", "a:\n  b: 1\n c: 2",
        "a: b # c\nd: e", "a: b#c", "a: 'b' c", "a: \"b\" c", "- a\n -b", "-a", "- -a", "?a", "? a", ":a", ": a", "a :b", "a : b",
        "&a", "&a b", "!!str", "!!str &a b", "&a !!str b", "*a", "&a: b", "& b", "*", "a: &a\nb: *a", "a: !foo\nb: 1",
        "---", "--- \n...", "...", "--- a\n...\n--- b", "--- a\n...", "a\n...\n", "--- >\n  x\n", "---a", "--- |\n  x\n--- y",
        "\ufeffa: 1", "a: 1\r\nb: 2\r\n", "a: 1\rb: 2", "a: \u2028b", "a: b\u2029c: d", "a: \x85b", "a: x\x01y", "a: \x7f", "\ud7ff: x",
        "é: ü", "a: 😀", "'a': \"b\"", "\"a\nb\": c", "a" * 1100 + ": x", "[" + "a" * 1100 + ": x]", "{" * 5 + "}" * 5, "[[[[[]]]]]",
        "a: b: c: d", "a:\n\tb: 1", "a: |\n\tx", " a: 1\nb: 2", "a:\n  b\nc: d", "a: 'b\n\n  c'", "\"a\": 1\n'b': 2", "%", "%YAML", "%YAML 1",
        "%YAML 1.x", "%YAML 1.1 x", "%TAG ! foo\n--- !bar x", "%TAG !a foo\n--- x", "%TAG !a! foo\n%TAG !a! bar\n--- x", "! x", "!", "!a!b c",
        "!<!> x", "!<> x", "!%41 x", "!%4 x", "!%C3%A9 x", "!%FF x", "!%C3 x", "!%E2%82%28 x", "!%E2%28 x", "!%F0%9F%98 x", "!%ED%A0%80 x", "a: !!python/tuple [1, 2]", "- !!omap [a: 1]", "? !!str\n: v",
        "a: 1\n# c\n  # d\nb: 2", "a: [1, # c\n  2]", "[a\n,b]", "{a: b\n, c: d}", "  - a\n  - b", "a:\n    - b\n  - c", "a: 1\n  b: 2",
        "a: >-\n  x\n   y\n  z\n", "a: >+\n  x\n\n\n", "a: |2-\n    x\n", "a: '\n'", 'a: "\n"', "a: ' x '", "a:   b   ", "a: b   \n",
        "[1, 2]: x", "{a: 1}: x", "? - a\n: b", "a: !!str\n  - x", "-\n  a: 1\n  b: 2", "- a: 1\n  b: 2\n- c", "a: [b\nc]", "a: \"b\nc\"",
        "key with spaces: value with spaces", "a: http://x.y/z?q=1#f", "a: b:c", "a: b: ", "a: - b", "a: ? b", "[a: b: c]", "a: !!float 1:30.5",
        "a: !!int 1_2_3", "a: !!float 1_2.5_0", "a: !!float NaN", "a: !!float +Infinity", "a: !!float ' 1.5 '", "a: !!int ' 12 '",
    ]
    docs += cat
    rng = random.Random(9011)
    alphabet = ["a", "b", "1", " ", "  ", "\n", "\n  ", ":", ": ", "- ", "-", "?", "? ", ",", "[", "]", "{", "}", "#", "&a", "*a", "!", "!!str ",
                "'", '"', "|", ">", "\\", "%", "@", "`", "~", "null", "yes", "0x1", "1.5", "...", "---", "\t", "=", "<<", "é", "\r\n", "\x01"]
    for _ in range(2000):
        docs.append("".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40))))
    # file inputs: every catalogue entry + multi-chunk files with late non-printables and early errors
    files = []
    for i, d in enumerate(docs[:len(cat) + 13]):
        p = tmp / f"d{i}.yaml"; p.write_bytes(d.encode("utf-8", "surrogatepass") if "\ud7ff" not in d else d.encode()); files.append(str(p))
    big = "\n".join(f"key{i}: value number {i}" for i in range(1200))
    for pos in (10, 4095, 4096, 4097, 8191, 8192, 8193, 12000, 20000):
        s = big[:pos] + "\x01" + big[pos:]
        p = tmp / f"np{pos}.yaml"; p.write_text(s, encoding="utf-8"); files.append(str(p))
        s2 = "a: [\n" + big[:pos] + "\x01" + big[pos:]
        p = tmp / f"npe{pos}.yaml"; p.write_text(s2, encoding="utf-8"); files.append(str(p))
        s3 = "a: b: c\n" + big[:pos] + "\x01" + big[pos:]
        p = tmp / f"npf{pos}.yaml"; p.write_text(s3, encoding="utf-8"); files.append(str(p))
    p = tmp / "crlf.yaml"; p.write_bytes(b"a: 1\r\nb: |\r\n  x\r\n  y\r\nc: 'q\r\n  r'\r\n"); files.append(str(p))
    p = tmp / "cr.yaml"; p.write_bytes(b"a: 1\rb: 2\r"); files.append(str(p))
    files.append(str(tmp / "missing.yaml"))
    def modelled(v, seen):
        if isinstance(v, (list, dict)):
            if id(v) in seen: return False
            seen.add(id(v))
            items = v if isinstance(v, list) else [x for kv in v.items() for x in kv]
            return all(modelled(x, seen) for x in items)
        return v is None or type(v) in (bool, int, float, str) and (type(v) is not int or -2**63 <= v < 2**63)
    def run_py(fn):
        try:
            v = fn()
        except Exception as e:
            return ("err", f"{type(e).__name__}: {e}")
        if not modelled(v, set()):
            return ("unsupported", None)
        out = []; enc(v, out); return ("ok", out)
    def lf(f):
        with open(f, "r", encoding="utf-8") as h:
            return yaml.safe_load(h)
    inputs = [(0, d) for d in docs] + [(1, f) for f in files]
    stream = []
    for kind, x in inputs: stream += [kind] + text(x)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    i = 0; nunsup = nerr = 0
    for kind, x in inputs:
        n = int(got[i]); rec = got[i + 1:i + 1 + n]; i += 1 + n
        w = run_py((lambda: yaml.safe_load(x)) if kind == 0 else (lambda: lf(x)))
        gerr = rec[0] == 2
        gtxt = bytes(rec[2:].astype(np.uint8)).decode(errors="replace") if gerr else None
        if w[0] == "unsupported":
            ok = gerr and gtxt.startswith("Unsupported:"); nunsup += 1
        elif w[0] == "err":
            ok = gerr and gtxt == w[1]; nerr += 1
        else:
            wv = np.asarray(w[1], float)
            ok = not gerr and rec.size == wv.size + 1 and np.array_equal(rec[1:].view(np.uint64), wv.view(np.uint64))
        if not ok:
            print("input", kind, repr(x)[:300]); print(" got ", gtxt if gerr else rec[1:30]); print(" want", w[1] if w[0] != "ok" else w[1][:30], w[0])
            sys.exit(1)
    print(f"pyyaml safe_load: {len(docs)} string documents ({len(cat)} catalogue, 2000 random) and {len(files)} files identical "
          f"({nerr} identical errors; {nunsup} refused as Unsupported where Python builds shared/recursive or date/bytes/set objects)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::pyyaml_dump::PyVal;
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn encv(v: &PyVal, o: &mut Vec<f64>) {
    match v {
        PyVal::None => o.push(0.0),
        PyVal::Bool(b) => { o.push(1.0); o.push(*b as i64 as f64); }
        PyVal::Int(i) => { o.push(2.0); o.push(*i as f64); }
        PyVal::Float(f) => { o.push(3.0); o.push(*f); }
        PyVal::Str(s) => { o.push(4.0); txt(o, s); }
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
        let kind = v[i]; let n = v[i + 1] as usize;
        let bytes: Vec<u8> = v[i + 2..i + 2 + n].iter().map(|&c| c as u8).collect(); i += 2 + n;
        let s = String::from_utf8(bytes).unwrap();
        let r = if kind == 0.0 { lvmdap_rs::pyyaml_load::safe_load_str(&s) } else { lvmdap_rs::pyyaml_load::safe_load_file(&s) };
        let mut rec = vec![];
        match r { Ok(x) => { rec.push(1.0); encv(&x, &mut rec); } Err(e) => { rec.push(2.0); txt(&mut rec, &e); } }
        o.push(rec.len() as f64); o.extend(rec);
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
