"""Replay of pyFIT3D.common.io.ReadArguments.__init__ / __getattr__ (src/read_arguments.rs).

The pinned class (and print_verbose) is executed from REF/lvmdap/pyFIT3D/common/io.py. Each case defines a
subclass with a chosen set of class attributes (absent ones stay absent, so __getattr__ returns None) and calls it
with an argument list (or None: sys.argv[1:]) and a verbose value. Covered:
- conversions int/float/str/eval and the 'none'/'None' skip;
- text and non-text defaults;
- usage exit (too few or too many arguments);
- verbose output, including an argument named `verbose`;
- the base class TypeError, a missing __N_tot_args__, a missing __conv_func__, a short __arg_names__
  (IndexError), the empty-argument UnboundLocalError, and conversion ValueErrors.
Cases where Python prints a function address (identity lambda) or evaluates a non-literal expression must be
refused (Unsupported) by Rust. Compared: stdout, outcome (dict items by repr, SystemExit, exception text),
and __getattr__ of a missing name.

Second part: readFileArgumentParser(prog, fromfile_prefix_chars='@+') with two positionals, --n and --flag,
against crate::read_arguments::parse_args_fromfile. The argument files cover comments, CRLF/CR, splitlines
separators (\x1c, U+2028), Python-only whitespace (\x1f, NBSP), nesting, a missing file, a directory and '@'.
Compared: the namespace repr, or exit status and stderr.

usage: python3 check_read_arguments.py REF
"""
import argparse
import ast
import contextlib
import os
import tempfile
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

FULL = {"mandatory": ["spec", "rsp"], "n_tot": 5, "names": ["spec", "rsp", "sigma", "plot", "nmc"],
        "conv": {"spec": "str", "rsp": "str", "sigma": "float", "nmc": "int"}, "defs": {"plot": ["s", "0"], "nmc": ["s", "20"]},
        "usage": "USE: prog SPEC RSP [SIGMA] [PLOT] [NMC]"}
CASES = [
    (FULL, ["f.txt", "r.fits"], False),
    (FULL, ["f.txt", "r.fits", "3.5", "[1, 2.5, 'a']", "7"], False),
    (FULL, ["f.txt"], False),
    (FULL, ["a", "b", "c", "d", "e", "f"], False),
    (FULL, ["f.txt", "None", "x"], False),
    (FULL, ["f.txt", "r.fits", " 1e3 ", "True", "0_7"], False),
    (FULL, ["f.txt", "r.fits", "nan", "{'k': (1,)}", " -12 "], True),
    (FULL, ["none", "r.fits", "-inf"], 2),
    (FULL, ["f.txt", "r.fits", "1"], 0.5),
    (FULL, ["f.txt", "r.fits", "1", "None", "1.5"], False),
    (FULL, None, True),
    (dict(FULL, defs={"plot": ["f", 2.5], "nmc": ["i", 3]}), ["f.txt", "r.fits"], False),
    (dict(FULL, defs={"plot": ["f", 2.5]}), ["f.txt", "r.fits"], True),
    (dict(FULL, defs={"plot": ["s", "abc"]}), ["f.txt", "r.fits"], False),
    (dict(FULL, defs={"plot": ["s", "-3"]}), ["f.txt", "r.fits", "2"], True),
    ({"mandatory": [], "n_tot": 3, "names": ["verbose", "x", "y"], "conv": {"x": "int"}}, ["1", "2"], False),
    ({"mandatory": [], "n_tot": 3, "names": ["verbose", "x", "y"], "conv": {}}, [], False),
    ({"mandatory": [], "n_tot": 3, "names": ["verbose", "x", "y"], "conv": {}}, ["0"], True),
    ({}, ["a"], False),
    ({"mandatory": ["a"]}, ["a"], False),
    ({"mandatory": ["a"], "n_tot": 2, "names": ["a", "b"]}, ["1"], False),
    ({"mandatory": ["a"], "n_tot": 2, "names": ["a", "b"]}, ["none"], False),
    ({"mandatory": ["a"], "n_tot": 3, "names": ["a", "b"], "conv": {"a": "int"}}, ["4"], False),
    ({"mandatory": ["a"], "n_tot": 3, "names": ["a", "b", "c"], "conv": {"a": "int"}}, ["4.0"], False),
    ({"mandatory": ["a"], "n_tot": 2, "names": ["a", "b"], "conv": {"a": "float"}}, ["1_000.5"], False),
    ({"mandatory": ["a"], "n_tot": 2, "names": ["a", "b"], "conv": {"a": "float"}}, ["1__0"], False),
]
ARGV1 = ["argv.txt", "argv.fits", "0.25"]
UNSUPPORTED = {12, 13}

DRIVER = r'''
use std::io::BufRead;
use lvmdap_rs::pyyaml_dump::{py_repr_value, PyVal};
use lvmdap_rs::read_arguments::*;
fn get<'a>(d: &'a PyVal, k: &str) -> Option<&'a PyVal> {
    match d { PyVal::Dict(m) => m.iter().find(|(a, _)| matches!(a, PyVal::Str(s) if s == k)).map(|e| &e.1), _ => None }
}
fn s(v: &PyVal) -> String { match v { PyVal::Str(x) => x.clone(), _ => panic!() } }
fn strs(v: &PyVal) -> Vec<String> { match v { PyVal::List(l) => l.iter().map(s).collect(), _ => panic!() } }
fn items(v: &PyVal) -> Vec<(String, PyVal)> { match v { PyVal::Dict(m) => m.iter().map(|(k, x)| (s(k), x.clone())).collect(), _ => panic!() } }
fn main() {
    for l in std::io::stdin().lock().lines() {
        let c = lvmdap_rs::pyyaml_load::safe_load_str(&l.unwrap()).unwrap();
        let sp = get(&c, "spec").unwrap();
        let conv = |v: &PyVal| match s(v).as_str() { "int" => Conv::Int, "float" => Conv::Float, "str" => Conv::Str, _ => Conv::Eval };
        let spec = Spec {
            mandatory: get(sp, "mandatory").map(strs),
            n_tot_args: get(sp, "n_tot").map(|v| match v { PyVal::Int(i) => *i, _ => panic!() }),
            arg_names: get(sp, "names").map(strs),
            conv_func: get(sp, "conv").map(|m| items(m).into_iter().map(|(k, v)| (k, conv(&v))).collect()),
            def_optional: get(sp, "defs").map(|m| items(m).into_iter().map(|(k, v)| match v {
                PyVal::List(p) => (k, if s(&p[0]) == "s" { PyVal::Str(s(&p[1])) } else { p[1].clone() }),
                _ => panic!(),
            }).collect()),
            usage_msg: get(sp, "usage").map(s),
        };
        let args = match get(&c, "args").unwrap() { PyVal::None => None, v => Some(strs(v)) };
        let verbose = get(&c, "verbose").unwrap().clone();
        let out = match read_arguments(&spec, args.as_deref(), &strs(get(&c, "argv1").unwrap()), verbose) {
            Outcome::Ok(r) => {
                let items: Vec<String> = r.dict.iter().map(|(k, v)| format!("{k}={}", py_repr_value(v).unwrap())).collect();
                format!("OK\x1e{}\x1e{}\x1e{}", r.stdout, items.join("\x1f"), py_repr_value(&r.getattr("missing_name")).unwrap())
            }
            Outcome::Exit { stdout } => format!("EXIT\x1e{stdout}"),
            Outcome::Err { stdout, error } => format!("ERR\x1e{stdout}\x1e{error}"),
        };
        println!("{}", out.replace('\n', "\\n"));
    }
}
'''


def main():
    ref = sys.argv[1]
    src = Path(ref, "lvmdap/pyFIT3D/common/io.py").read_text()
    nodes = [n for n in ast.parse(src).body if getattr(n, "name", "") in ("ReadArguments", "print_verbose")]
    assert len(nodes) == 2
    ns = {"sys": sys}
    exec(compile(ast.Module(nodes, []), "io.py", "exec"), ns)
    convs = {"int": int, "float": float, "str": str, "eval": eval}
    want = []
    for k, (spec, args, verbose) in enumerate(CASES):
        attrs = {}
        if "mandatory" in spec: attrs["__mandatory__"] = list(spec["mandatory"])
        if "n_tot" in spec: attrs["__N_tot_args__"] = spec["n_tot"]
        if "names" in spec: attrs["__arg_names__"] = list(spec["names"])
        if "conv" in spec: attrs["__conv_func__"] = {a: convs[b] for a, b in spec["conv"].items()}
        if "defs" in spec: attrs["__def_optional__"] = {a: v for a, (t, v) in spec["defs"].items()}
        if "usage" in spec: attrs["__usage_msg__"] = spec["usage"]
        cls = type(f"Sub{k}", (ns["ReadArguments"],), attrs)
        out = io.StringIO()
        argv0 = sys.argv
        sys.argv = ["prog"] + ARGV1
        try:
            with contextlib.redirect_stdout(out):
                obj = cls(args_list=None if args is None else list(args), verbose=verbose)
            items = "\x1f".join(f"{a}={v!r}" for a, v in obj.__dict__.items())
            w = f"OK\x1e{out.getvalue()}\x1e{items}\x1e{obj.missing_name!r}"
        except SystemExit as e:
            assert e.code is None
            w = f"EXIT\x1e{out.getvalue()}"
        except Exception as e:  # noqa: BLE001
            w = f"ERR\x1e{out.getvalue()}\x1e{type(e).__name__}: {e}"
        finally:
            sys.argv = argv0
        want.append(w.replace("\n", "\\n"))
    lines = "".join(json.dumps({"spec": s, "args": a, "argv1": ARGV1, "verbose": v}) + "\n" for s, a, v in CASES)
    with native_driver(None, DRIVER) as run:
        got = run(lines.encode()).decode().split("\n")[:-1]
    bad = 0
    for k, (w, g) in enumerate(zip(want, got)):
        if k in UNSUPPORTED:
            ok = g.startswith("ERR") and "Unsupported" in g
            tag = "refused (Unsupported) as required" if ok else "NOT REFUSED"
        else:
            ok = g == w
            tag = "identical" if ok else "MISMATCH"
        bad += not ok
        print(f"case {k}: {tag}: py {w[:150]!r}" + ("" if ok and k not in UNSUPPORTED else f"\n         rs {g[:300]!r}"))
    bad += fromfile_part(ref)
    print(f"ReadArguments: {len(CASES)} cases ({len(UNSUPPORTED)} required refusals), {bad} mismatches")
    print("PASS" if bad == 0 and len(got) == len(want) else "FAIL")
    sys.exit(bad != 0 or len(got) != len(want))


FF_DRIVER = r'''
use std::io::BufRead;
use lvmdap_rs::py_argparse::{Parser, ParseErr};
fn repr(s: &str) -> String { lvmdap_rs::dap_models::py_repr_str(s) }
fn main() {
    let mut lines = std::io::stdin().lock().lines().map(|l| l.unwrap().replace("\\n", "\n"));
    let usage = lines.next().unwrap();
    let help = lines.next().unwrap();
    let p = Parser { prog: "prog", usage: &usage, help: &help, positionals: &["spec", "rsp"],
                     options: &[&["-h", "--help"], &["--n"], &["--flag"]], known: false, nargs: &[0, 1, 0], check: None, required: &[] };
    for l in lines {
        let argv: Vec<String> = if l.is_empty() { vec![] } else { l.split('\x1f').map(|s| s.to_string()).collect() };
        let argv: Vec<String> = argv.into_iter().map(|a| if a == "<empty>" { String::new() } else { a }).collect();
        let out = match lvmdap_rs::read_arguments::parse_args_fromfile(&p, &argv, "@+") {
            Ok(r) => format!("Namespace(spec={}, rsp={}, n={}, flag={})", repr(&r.positionals[0]), repr(&r.positionals[1]),
                             r.values[1].as_ref().map(|v| repr(&v[0])).unwrap_or("None".into()), if r.given[2] { "True" } else { "False" }),
            Err(ParseErr::Exit((c, o, e))) => format!("EXIT {c}\x1e{o}\x1e{e}"),
            Err(ParseErr::Exception(e)) => format!("EXC {e}"),
        };
        println!("{}", out.replace('\n', "\\n"));
    }
}
'''

FILES = {"f1": "a.txt  r.fits # comment --flag\n--n 5\n", "f2": "@f1\n--flag\x1c--n\x1f7", "f3": "x.txt\r\ny.fits #b c\r--n\r\n  9  ",
         "f4": "spec#x rsp\n#--flag\n", "f5": "a\u00a0b\u2028--flag\n", "f6": "+f4 --n 3", "empty": ""}
FF_CASES = [["@f1"], ["+f2"], ["@missing"], ["@dir"], ["x", "@"], ["<empty>", "r"], ["@f3"], ["@f4"], ["@f5"], ["@f6", "--flag"],
            ["@empty", "s", "r"], ["s", "@f1"], ["-h"], ["s", "r", "--n"], ["@f1", "extra"], ["a@f1", "b"]]


def fromfile_part(ref):
    src = Path(ref, "lvmdap/pyFIT3D/common/io.py").read_text()
    node, = [n for n in ast.parse(src).body if getattr(n, "name", "") == "readFileArgumentParser"]
    ns = {"ap": argparse}
    exec(compile(ast.Module([node], []), "io.py", "exec"), ns)
    os.environ["COLUMNS"] = "80"
    parser = ns["readFileArgumentParser"](prog="prog", fromfile_prefix_chars="@+")
    parser.add_argument("spec")
    parser.add_argument("rsp")
    parser.add_argument("--n")
    parser.add_argument("--flag", action="store_true")
    home = os.getcwd()
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for k, v in FILES.items():
                Path(k).write_text(v, encoding="utf-8", newline="")
            os.mkdir("dir")
            want = []
            for argv in FF_CASES:
                av = ["" if a == "<empty>" else a for a in argv]
                out, err = io.StringIO(), io.StringIO()
                try:
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        w = repr(parser.parse_args(av))
                except SystemExit as e:
                    w = f"EXIT {e.code}\x1e{out.getvalue()}\x1e{err.getvalue()}"
                want.append(w.replace("\n", "\\n"))
            data = parser.format_usage().replace("\n", "\\n") + "\n" + parser.format_help().replace("\n", "\\n") + "\n"
            data += "".join("\x1f".join(a) + "\n" for a in FF_CASES)
            with native_driver(None, FF_DRIVER) as run:
                got = run(data.encode()).decode().split("\n")[:-1]
        finally:
            os.chdir(home)
    for argv, w, g in zip(FF_CASES, want, got):
        ok = w == g
        bad += not ok
        print(f"fromfile {argv}: {'identical' if ok else 'MISMATCH'}: py {w[:160]!r}" + ("" if ok else f"\n         rs {g[:300]!r}"))
    bad += len(got) != len(want)
    print(f"readFileArgumentParser fromfile: {len(FF_CASES)} cases, {bad} mismatches")
    return bad


if __name__ == "__main__":
    main()
