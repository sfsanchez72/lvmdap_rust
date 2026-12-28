"""Replay of Claude's port of `_no_traceback` (src/cli_hooks.rs) against every AST-identical definition in the pinned
reference (dap_core and 13 _cmdline scripts): each module's own function object is called as the excepthook with
exceptions of many classes and argument shapes (none, one, several; str/int/float/None/bool/list/tuple/dict args,
KeyError repr quoting, SystemExit codes), and the printed text is compared."""
import ast, contextlib, io, sys
from hashlib import sha256
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text
from check_pyyaml_dump import enc

MODULES = ["lvmdap/dap_core.py", "lvmdap/_cmdline/set_dap_redshift.py", "lvmdap/_cmdline/gas_cube_extractor.py", "lvmdap/_cmdline/cube2map.py",
           "lvmdap/_cmdline/dap.231118.py", "lvmdap/_cmdline/dap.231124.py", "lvmdap/_cmdline/dap.251218.py", "lvmdap/_cmdline/dap.back.py",
           "lvmdap/_cmdline/dap_joshua.py", "lvmdap/_cmdline/dap_v120.py", "lvmdap/_cmdline/gen_output_model.py", "lvmdap/_cmdline/preprocess_manga.py",
           "lvmdap/_cmdline/preprocess_muse.py", "lvmdap/_cmdline/sim_spec_rsp.py"]


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver, reference
    hooks = []
    for m in MODULES:
        g = {}; reference(str(ref), m, {"_no_traceback"}, g); hooks.append(g["_no_traceback"])
    excs = [(ValueError, ()), (ValueError, ("bad value",)), (ValueError, ("a", 2)), (KeyError, ("missing",)), (KeyError, ("it's",)), (KeyError, (3,)),
            (KeyError, ("a", "b")), (KeyError, ()), (TypeError, (None,)), (RuntimeError, (1.5,)), (RuntimeError, (float("nan"),)), (IndexError, ([1, "x"],)),
            (SystemExit, (2,)), (SystemExit, ("Unexpected token 'x'. Overrides must start with '--'.",)), (SystemExit, ()), (AssertionError, ()),
            (FileNotFoundError, ("[Errno 2] No such file",)), (Exception, ((1, 2),)), (Exception, ({"k": [1, 2.5]},)), (ZeroDivisionError, ("division by zero",)),
            (NotImplementedError, ("x\ny",)), (ValueError, ("Hα",)), (KeyError, ("Hα\t",)), (Exception, (True, None, 1e16, -0.0)), (LookupError, ("",))]
    want, stream = [], []
    for h in hooks:
        for cls, args in excs:
            exc = cls(*args)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                h(cls, exc, None)
            want += text(buf.getvalue())
            stream += text(cls.__name__) + [len(args)]
            for a in args: enc(a, stream)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or not np.array_equal(got, want):
        print("MISMATCH", got.size, want.size); sys.exit(1)
    print(f"_no_traceback: {len(hooks)} module definitions x {len(excs)} exceptions = {len(hooks) * len(excs)} hook calls identical")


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
        _ => panic!(),
    }
}
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let t = rd_s(&v, &mut i); let n = v[i] as usize; i += 1;
        let args: Vec<PyVal> = (0..n).map(|_| dec(&v, &mut i)).collect();
        txt(&mut o, &lvmdap_rs::cli_hooks::no_traceback(&t, &args).unwrap());
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
