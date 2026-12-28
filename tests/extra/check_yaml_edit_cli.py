"""Replay of yaml_edit.main and additional_tools._yaml_edit (the lvm-dap-yaml-edit entry point; src/yaml_edit.rs,
argparse in src/py_argparse.rs) against the pinned Python, prog 'lvm-dap-yaml-edit'.

Inputs: every shipped DAP configuration (_examples/*.yaml, _legacy/*.yaml) edited with overrides of real keys
(scalars, YAML/Python-literal values, tuples, lists, indices into real list values, nested creation with
--create-missing and its abbreviations), repeated keys, '--' separators, overrides before the positionals, plus
errors: unknown key, invalid path, list index out of range, non-mapping documents, missing input, missing output
directory, unexpected tokens, missing values, explicit arguments to flags ('--c=1', '--create-missing=x'),
ambiguous '--=x', help forms and missing positionals. Compared: exit code or exception text, stdout, stderr and
the written YAML bytes."""
import argparse, ast, contextlib, io, re, sys, tempfile, shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Tuple
import importlib.util
import numpy as np
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver, reference
    spec = importlib.util.spec_from_file_location("pinned_yaml_edit", ref / "lvmdap/yaml_edit.py")
    ye = importlib.util.module_from_spec(spec); sys.modules["pinned_yaml_edit"] = ye; spec.loader.exec_module(ye)
    g = {"re": re, "dataclass": dataclass, "yaml": yaml, "ast": ast, "argparse": argparse, "sys": sys, "List": List, "Tuple": Tuple, "Any": Any,
         "__name__": "pinned_additional_tools"}
    import types; sys.modules["pinned_additional_tools"] = types.ModuleType("pinned_additional_tools")
    reference(str(ref), "lvmdap/_cmdline/additional_tools.py", {"_yaml_edit"}, g)
    funcs = [ye.main, g["_yaml_edit"]]
    sys.argv[0] = "lvm-dap-yaml-edit"
    tmp = Path(tempfile.mkdtemp())
    out = str(tmp / "out.yaml")
    configs = sorted(ref.glob("_examples/*.yaml")) + sorted(ref.glob("_legacy/*.yaml"))
    cases = []
    for k, c in enumerate(configs):
        data = yaml.safe_load(c.read_text())
        if not isinstance(data, dict): continue
        keys = list(data)
        lists = [x for x in keys if isinstance(data[x], list) and data[x]]
        cfg = str(c)
        cases.append([cfg, out])
        cases.append([cfg, out, f"--{keys[0]}=0.5", f"--{keys[-1]}", "[1, 2.5, 'x']"])
        cases.append([f"--{keys[1 % len(keys)]}", "(1, 2)", cfg, out])
        if lists: cases.append([cfg, out, f"--{lists[0]}[0]=yes", f"--{lists[0]}[{len(data[lists[0]])}]", "1"])
        cases.append([cfg, out, "--new.sub[0]=1"])
        cases.append([cfg, out, "--create", "--new.sub.deep={a: 1, b: [x, y]}", f"--{keys[0]}=1", f"--{keys[0]}=2"])
        cases.append([cfg, out, "--create-missing", "--", f"--{keys[0]}", "~"])
        cases.append([cfg, out, "--bad..path=1"])
    bad = tmp / "list.yaml"; bad.write_text("- a\n- b\n")
    cfg = str(configs[0])
    cases += [[str(bad), out], [str(tmp / "missing.yaml"), out], [cfg, str(tmp / "nodir/out.yaml")],
              [cfg, out, "z"], [cfg, out, "--key"], [cfg, out, "-x", "1"], [cfg, out, "--c=1"], [cfg, out, "--create-missing=x"],
              [cfg, out, "--=x"], ["-h"], ["--he"], ["-hx"], ["-h="], [], [cfg], [cfg, out, "--h"], [cfg, out, "-hc"],
              [cfg, out, "--key=-0.5"], [cfg, out, "--key", "-0.5"], [cfg, out, "--x", "a b"], [cfg, out, "--", "--k", "1"], [cfg, "--", out, "--k", "1"], [cfg, out, "--create-missing", "--", "--k", "1"], [cfg, out, "--", "--", "1"], ["--", cfg, out, "--n.x", "3"]]
    want, stream = [], []
    for argv in cases:
        for fi, f in enumerate(funcs):
            Path(out).unlink(missing_ok=True)
            so, se = io.StringIO(), io.StringIO()
            try:
                with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
                    r = f(list(argv))
                res = [1, r]
            except SystemExit as e:
                res = [1, e.code] if isinstance(e.code, int) else [2] + text(f"SystemExit: {e.code}")
            except Exception as e:
                res = [2] + text(f"{type(e).__name__}: {e}")
            written = Path(out).read_bytes() if Path(out).exists() else None
            want += res + text(so.getvalue()) + text(se.getvalue()) + ([0] if written is None else [1, len(written), *written])
    stream = text(out) + [len(cases)]
    for argv in cases:
        stream += [len(argv)]
        for a in argv: stream += text(a)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    shutil.rmtree(tmp)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); b0 = bad[0] if bad.size else m
        f = lambda a: repr("".join(chr(int(x)) if 0 <= x < 0x110000 and x == int(x) else f"[{x:g}]" for x in a.view(np.float64)[max(0, b0 - 150):b0 + 100]))
        print("MISMATCH", got.size, want.size); print("GOT ", f(got)); print("WANT", f(want)); sys.exit(1)
    print(f"yaml_edit.main + additional_tools._yaml_edit: {len(cases)} argument vectors x 2 ({len(configs)} shipped configurations) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::info_yaml::Outcome;
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let rd = |i: &mut usize| -> String { let n = v[*i] as usize; let s = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect()).unwrap(); *i += 1 + n; s };
    let mut i = 0;
    let out = rd(&mut i);
    let nc = v[i] as usize; i += 1;
    let cases: Vec<Vec<String>> = (0..nc).map(|_| { let n = v[i] as usize; i += 1; (0..n).map(|_| rd(&mut i)).collect() }).collect();
    let mut o: Vec<f64> = Vec::new();
    for argv in cases {
        for fi in 0..2 {
            let _ = std::fs::remove_file(&out);
            let (r, so, se) = if fi == 0 { lvmdap_rs::yaml_edit::yaml_edit_main("lvm-dap-yaml-edit", &argv) } else { lvmdap_rs::yaml_edit::additional_yaml_edit("lvm-dap-yaml-edit", &argv) };
            match r { Outcome::Exit(c) => o.extend([1.0, c as f64]), Outcome::Exception(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(&mut o, &e) } }
            txt(&mut o, &so); txt(&mut o, &se);
            match std::fs::read(&out) { Ok(w) => { o.extend([1.0, w.len() as f64]); o.extend(w.iter().map(|&c| c as f64)); } Err(_) => o.push(0.0) }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
