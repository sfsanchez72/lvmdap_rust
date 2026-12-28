"""Replay ConfigEmissionModel._new_load (pinned: NameError on 'float64' at the first model block).

Files: a real config (NameError), header-only files with various verbose values (prints), bad
headers (unpacking ValueErrors), a bad float, CRLF, a model name with surrounding spaces, and a
missing file. State after the call (chi_goal, chi_step, n_free_param), messages and stdout compared.
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

from check_kin_rss import CFG
from check_lm_fit import namespace
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    files = {"real.cfg": CFG, "hdr.cfg": "0 3 0.25 0.05\n", "hdr_crlf.cfg": "0 7 1e-1 2\r\n\r\n# x\r\n",
             "spaces.cfg": "0 1 0.5 0.1\n  poly1d  \n1 1 0 2 -1\n", "short.cfg": "0 1 0.5\n", "long.cfg": "0 1 0.5 0.1 9\n",
             "badf.cfg": "0 1 x 0.1\n", "empty.cfg": "", "under.cfg": "0 2 1_0.5 0.1\nnot_a_model\n"}
    verbs = [("True", "Verbose::Bool(true)"), ("False", "Verbose::Bool(false)"), ("2", "Verbose::Int(2)"),
             ("0", "Verbose::Int(0)"), ("0.5", "Verbose::Float(0.5)")]
    code = ["use lvmdap_rs::{gas_config::*, emission_model::EmissionModels, dap_misc::Verbose}; use std::path::Path;",
            "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=Path::new(d.trim()).to_path_buf();",
            "let mut res:Vec<String>=Vec::new();"]
    out, want = io.StringIO(), []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for k, v in files.items():
            (tmp / k).write_bytes(v.encode())
        for k in list(files) + ["missing.cfg"]:
            for pv, rv in verbs:
                cf = g["ConfigEmissionModel"]()
                cf._filename, cf._verbose = str(tmp / k), eval(pv)
                try:
                    with contextlib.redirect_stdout(out):
                        cf._new_load()
                    msg = "ok"
                except (NameError, ValueError) as e:
                    msg = f"{type(e).__name__}: {e}"
                except OSError:
                    msg = "OSError"
                want.append(f"{msg}|{cf.chi_goal!r}|{cf.chi_step!r}|{cf.n_free_param}")
                code.append(f"let mut cf=EmissionModels::new(None,0.5,0.1,false).unwrap(); "
                            f"let m=match new_load(&mut cf,&d.join({json.dumps(k)}),{rv}) {{Ok(())=>\"ok\".to_string(), "
                            "Err(e) if e.starts_with(\"OSError\")=>\"OSError\".to_string(), Err(e)=>e}; "
                            "res.push(format!(\"{m}|{}|{}|{}\", lvmdap_rs::npcompat::py_repr_f64(cf.chi_goal), lvmdap_rs::npcompat::py_repr_f64(cf.chi_step), cf.free));")
        code.append("std::fs::write(d.join(\"res\"),res.join(\"\\n\")).unwrap();}")
        with native_driver(None, "\n".join(code)) as run:
            sout = run((str(tmp) + "\n").encode()).decode()
        got = (tmp / "res").read_text().split("\n")
    for a, b in zip(want, got):
        assert a == b, (a, b)
    assert len(want) == len(got)
    assert sout == out.getvalue(), (sout, out.getvalue())
    kinds = sorted({w.split("|")[0].split(":")[0] for w in want})
    print(f"_new_load: {len(want)} calls ({', '.join(kinds)}) with identical state, messages and stdout ({len(sout)} chars)")


if __name__ == "__main__":
    main()
