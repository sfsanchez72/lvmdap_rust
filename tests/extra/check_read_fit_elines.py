"""Replay gas_tools.read_fit_elines_output on output_config_final_fit files.

Files: several systems written by the pinned output_config_final_fit (eline + poly1d, random
real-scale parameters including -0.0), an unknown model type, verbose prints, and the reference
failures: '#ID' lines (SyntaxError), 'nan' tokens (NameError), truncated system (IndexError),
float model count (TypeError).
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

from check_lm_fit import namespace, TOOLS
from check_rnd_fit import configs
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    g["io"] = io
    g["__sigma_to_FWHM__"] = 2 * (2 * np.log(2)) ** 0.5
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/gas.py", {"output_config_final_fit"}, g)
    reference(ref, TOOLS, {"read_fit_elines_output"}, g)
    gen = np.random.default_rng(3)
    code = ["use lvmdap_rs::gas_output::*; use std::path::Path;",
            "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=Path::new(d.trim()).to_path_buf();",
            "let mut bin:Vec<u8>=Vec::new(); let put=|b:&mut Vec<u8>,v:&[f64]|{for x in v {b.extend_from_slice(&x.to_ne_bytes());}};"]
    want, out = [], io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        good = tmp / "good.out"
        for ic, text in enumerate(configs()):
            p = tmp / f"c{ic}.cfg"; p.write_text(text)
            cfg = g["ConfigEmissionModel"](str(p))
            pars = [x + gen.normal(size=x.size) * 10 ** gen.uniform(-3, 2) for x in cfg.guess]
            pars[0][3] = -0.0
            eps = [np.abs(gen.normal(size=x.size)) for x in cfg.guess]
            g["output_config_final_fit"](cfg, str(good), float(gen.uniform(0, 4)), parameters=pars, e_parameters=eps,
                                         append_output=ic > 0)
        txt = good.read_text()
        files = {"good.out": None, "voigt.out": "2 1.5\nvoigt 1 2 3 4 5 6 7 8 9 10\neline 6562.85 0 1.0 0.1 2 0.2 30 4 0 0\n",
                 "id.out": "#ID 3\n" + txt, "nan.out": txt + "1 nan\neline 1 1 1 1 1 1 1 1\n",
                 "trunc.out": "2 1.0\neline 1 2 3 4 5 6 7 8 9 10\n", "float.out": "2.0 1.0\n", "short.out": "1 1.0\neline 1 2 3\n"}
        for name, content in files.items():
            if content is not None: (tmp / name).write_text(content)
            for verbose in (0, 1):
                try:
                    with contextlib.redirect_stdout(out):
                        n, chi, systems = g["read_fit_elines_output"](str(tmp / name), verbose=verbose)
                    want += [0.0, len(n)] + [float(x) for x in n] + [float(x) for x in chi] + [float(isinstance(x, int)) for x in chi]
                    for s in systems:
                        want.append(len(s))
                        for k, v in s.items():
                            want += [len(v)] + list(v)
                            code_keys = k
                except SyntaxError: want.append(1.0)
                except NameError: want.append(2.0)
                except IndexError: want.append(3.0)
                except TypeError: want.append(4.0)
                code.append(f"match read_fit_elines_output(&d.join({json.dumps(name)}),{verbose}) {{"
                            "Ok((n,chi,sy))=>{put(&mut bin,&[0.0,n.len() as f64]); put(&mut bin,&n.iter().map(|x| x.f()).collect::<Vec<_>>());"
                            "put(&mut bin,&chi.iter().map(|x| x.f()).collect::<Vec<_>>()); put(&mut bin,&chi.iter().map(|x| matches!(x,PyNum::Int(_)) as i32 as f64).collect::<Vec<_>>());"
                            "for s in &sy {put(&mut bin,&[s.len() as f64]); for (_,v) in s {put(&mut bin,&[v.len() as f64]); put(&mut bin,v);}}}"
                            "Err(ReadElError::Eval(t))=>put(&mut bin,&[if t.starts_with('#') {1.0} else {2.0}]),"
                            "Err(ReadElError::Index)=>put(&mut bin,&[3.0]), Err(ReadElError::Type)=>put(&mut bin,&[4.0]), Err(e)=>panic!(\"{e:?}\")}")
        code.append("std::fs::write(d.join(\"bin\"),bin).unwrap();}")
        with native_driver(None, "\n".join(code)) as run:
            sout = run((str(tmp) + "\n").encode()).decode()
        got = np.frombuffer((tmp / "bin").read_bytes(), dtype=float)
        want = np.array(want, float)
        assert got.size == want.size, (got.size, want.size)
        assert np.array_equal(got.view("u8"), want.view("u8")), np.flatnonzero(got.view("u8") != want.view("u8"))[:5]
        assert sout == out.getvalue(), (sout, out.getvalue())
        print(f"read_fit_elines_output: {len(files)} files x 2 verbosities ({want.size} values/tags incl. 4 error kinds) "
              f"and verbose stdout identical")


if __name__ == "__main__":
    main()
