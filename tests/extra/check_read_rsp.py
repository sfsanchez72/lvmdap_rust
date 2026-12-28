"""Replay of Claude's port of lvmdap.dap_tools.read_rsp (src/read_rsp.rs).

Inputs: every real DAP 1.2 `.rsp.txt` table in the given directory (read-only), and variants of one of them in a
scratch directory:
- integer and mixed columns, nan/inf/exponent tokens;
- spaces and tabs around fields, CRLF and CR line ends, blank lines, indented and interleaved comment lines.
Also variants that must be refused (BAD and empty fields, quotes, a text first line, a comma in the first comment,
inconsistent rows, underscores).
Compared: column names, dtypes, value bits and `meta['comments']`, or the exception class and text. A refusal is
counted separately and must be one of the listed refusal variants.

usage: python3 check_read_rsp.py REF DIRECTORY
"""
import ast
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
import numpy as np
from astropy.io import ascii
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

DRIVER = r'''
use std::io::BufRead;
use lvmdap_rs::pt_tables::GCol;
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        match lvmdap_rs::read_rsp::read_rsp(&l) {
            Ok(t) => {
                let mut parts = vec![format!("C={}", t.comments.join("\x1d"))];
                for (n, c) in &t.cols {
                    let v: Vec<String> = match c {
                        GCol::Int(v, _) => v.iter().map(|x| x.to_string()).collect(),
                        GCol::F64(v, _) => v.iter().map(|x| format!("{:016x}", x.to_bits())).collect(),
                        _ => vec!["?".into()],
                    };
                    parts.push(format!("{n}:{}:{}", c.dtype(), v.join(",")));
                }
                println!("OK\x1e{}", parts.join("\x1e"));
            }
            Err(e) => println!("ERR\x1e{}", e.replace('\n', " ")),
        }
    }
}
'''

REFUSE = {"bad", "empty", "quoted", "textfirst", "commacomment", "inconsistent", "underscore"}


def py_result(fn, path):
    try:
        t = fn(str(path))
    except Exception as e:  # noqa: BLE001
        return f"ERR\x1e{type(e).__name__}: {e}".replace("\n", " ")
    parts = ["C=" + "\x1d".join(t.meta.get("comments", []))]
    for n in t.colnames:
        a = np.asarray(t[n])
        if hasattr(t[n], "mask"):
            return "ERR\x1emasked column"
        if a.dtype.kind == "f":
            v = ",".join(f"{x:016x}" for x in a.astype("<f8").view("<u8"))
        elif a.dtype.kind == "i":
            v = ",".join(str(int(x)) for x in a)
        else:
            v = "?"
        parts.append(f"{n}:{a.dtype}:{v}")
    return "OK\x1e" + "\x1e".join(parts)


def variants(src, tmp):
    text = Path(src).read_text()
    lines = text.splitlines()
    com = [l for l in lines if l.startswith("#")]
    dat = [l for l in lines if not l.startswith("#")][:40]
    out = {}

    def put(name, content):
        p = Path(tmp) / f"{name}.rsp.txt"
        p.write_bytes(content.encode())
        out[name] = p

    def edit(fn):
        rows = [r.split(",") for r in dat]
        fn(rows)
        return [",".join(r) for r in rows]

    put("crop", "\n".join(com + dat) + "\n")
    put("ints", "\n".join(com + edit(lambda rows: [r.__setitem__(2, str(i - 7)) for i, r in enumerate(rows)])) + "\n")
    put("mixed", "\n".join(com + edit(lambda rows: [r.__setitem__(3, "nan" if i % 3 == 0 else ("-inf" if i % 3 == 1 else "1E+3")) for i, r in enumerate(rows)])) + "\n")
    put("spaces", "\n".join(com + [" , ".join(r.split(",")) + " \t" for r in dat]) + "\n")
    put("crlf", "\r\n".join(com + dat) + "\r\n")
    put("cr", "\r".join(com + dat))
    put("blank", "\n".join(com + dat[:10] + ["", "   "] + dat[10:]) + "\n\n")
    put("comments", "\n".join(com[:5] + ["  # indented note"] + com[5:] + dat[:5] + ["# interleaved", "\t#tab"] + dat[5:]))
    put("bigint", "\n".join(com + edit(lambda rows: [r.__setitem__(4, str(10**15 + i)) for i, r in enumerate(rows)])) + "\n")
    put("bad", "\n".join(com + edit(lambda rows: rows[3].__setitem__(5, "BAD"))) + "\n")
    put("empty", "\n".join(com + edit(lambda rows: rows[3].__setitem__(5, ""))) + "\n")
    put("quoted", "\n".join(com + edit(lambda rows: rows[2].__setitem__(1, '"1.5"'))) + "\n")
    put("textfirst", "\n".join(com + [",".join(f"c{i}" for i in range(len(dat[0].split(","))))] + dat) + "\n")
    put("commacomment", "\n".join(["# a, b, c"] + com + dat) + "\n")
    put("inconsistent", "\n".join(com + dat[:5] + [dat[5] + ",1.0"] + dat[6:]) + "\n")
    put("underscore", "\n".join(com + edit(lambda rows: rows[1].__setitem__(6, "1_000.5"))) + "\n")
    return out


def main():
    ref, directory = sys.argv[1], sys.argv[2]
    src = Path(ref, "lvmdap/dap_tools.py").read_text()
    nodes = [n for n in ast.parse(src).body if getattr(n, "name", "") in ("read_rsp", "header_columns_space")]
    ns = {"np": np, "ascii": ascii, "re": re, "Counter": Counter}
    exec(compile(ast.Module(nodes, []), "dap_tools.py", "exec"), ns)
    files = sorted(Path(directory).glob("*.rsp.txt"))
    with tempfile.TemporaryDirectory() as tmp:
        var = variants(files[0], tmp)
        cases = [(f.name, f) for f in files] + [(k, v) for k, v in var.items()]
        with native_driver(None, DRIVER) as run:
            got = run("".join(f"{p}\n" for _, p in cases).encode()).decode().split("\n")[:-1]
        bad = refused = same = 0
        for (label, path), g in zip(cases, got):
            want = py_result(ns["read_rsp"], path)
            if g.startswith("ERR\x1eUnsupported"):
                ok_refusal = label in REFUSE
                refused += ok_refusal
                bad += not ok_refusal
                print(f"  {label}: {'listed refusal' if ok_refusal else 'UNEXPECTED REFUSAL'} ({g[4:120]}); Python {want[:100]!r}")
                continue
            ok = g == want
            same += ok
            bad += not ok
            if not ok or label in var:
                print(f"  {label}: {'same' if ok else 'MISMATCH'} {want[:90]!r}")
            if not ok:
                print(f"    rs {g[:200]!r}")
    print(f"read_rsp: {len(cases)} files ({len(files)} real DAP 1.2 .rsp.txt tables + {len(var)} variants): {same} identical, "
          f"{refused} listed refusals; mismatches {bad}")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
