"""Replay pyFIT3D.common.io text/system helpers.

read_first_line, get_num_col_file, read_spectra (2/3/4/5 columns, comments, blank lines, NaN/inf
tokens, variance column, custom f_error, one-row file, too-few-columns IOError), read_masks_file
(2-column, one-row, empty, 3-column, missing, None), sel_waves (incl. the TypeError/ValueError from
odd mask tables), trim_waves, print_time / print_done / print_block_init with a pinned clock,
the create_*_from_list(s) writers, convert_arg_line_to_args and call_cmnd (success, failure,
stderr, log file). Values, files, messages and stdout are compared exactly.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    clock = types.SimpleNamespace(now=1766400000.75)
    class _Sys:
        argv = ["/opt/bin/fit_elines.py"]
        @property
        def stdout(self):
            return sys.stdout  # looked up at call time, as the real module attribute is
    g = {"np": np, "os": os, "io": io, "sys": _Sys(),
         "subprocess": __import__("subprocess"), "datetime": datetime, "time": types.SimpleNamespace(time=lambda: clock.now),
         "basename": os.path.basename, "isfile": os.path.isfile, "getcwd": os.getcwd, "abspath": os.path.abspath,
         "join": os.path.join, "__n_models_params__": 9}
    names = {"read_first_line", "get_num_col_file", "read_spectra", "trim_waves", "sel_waves", "read_masks_file",
             "remove_isfile", "print_time", "print_done", "print_block_init", "clean_preview_results_files",
             "create_emission_lines_mask_file_from_list", "create_emission_lines_file_from_list",
             "create_ConfigAutoSSP_from_lists", "readFileArgumentParser", "call_cmnd", "print_verbose"}
    g["ap"] = __import__("argparse")
    reference(ref, "lvmdap/pyFIT3D/common/io.py", names, g)
    code = ["#[allow(non_upper_case_globals)] const NaN: f64 = f64::NAN;",
            "#[allow(non_upper_case_globals)] const Infinity: f64 = f64::INFINITY;",
            "use lvmdap_rs::pyio::*; use std::path::Path; use std::io::Write;",
            "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=Path::new(d.trim()).to_path_buf();",
            "let mut bin:Vec<u8>=Vec::new(); let put=|b:&mut Vec<u8>,v:&[f64]|{for x in v {b.extend_from_slice(&x.to_ne_bytes());}};",
            "let tag=|r:&Result<(Vec<f64>,Vec<f64>,Vec<f64>),PyIoError>| match r {Ok(_)=>0.0, Err(PyIoError::Os(_))=>1.0, Err(PyIoError::Value(_))=>2.0, Err(PyIoError::Type(_))=>3.0, _=>9.0};"]
    want, out = [], io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = {
            "s2.txt": "# header\n3600.0 1.5\n\n3600.5 -2.25e1\n3601.0 nan\n",
            "s3.txt": "#c\n#c2\n1 3600 1.0 x\n".replace(" x", "") + "2 3601 2.0\n3 3602 -inf\n",
            "s4.txt": "1 3600 1.0 4.0\n2 3601 2.0 -9.0  # comment\n3 3602 3.0 0.25\n",
            "s5.txt": "1 3600 1.0 4.0 7\n2 3601 2.0 9.0 7\n",
            "s1.txt": "#only\n42\n",
            "one.txt": "1 3600 5.0\n",
            "m2.txt": "# masks\n3600.2 3600.7\n5577 5578.5\n",
            "m1.txt": "3600.2 3600.7\n",
            "m0.txt": "# nothing\n",
            "m3.txt": "1 2 3\n4 5 6\n",
        }
        for k, v in files.items():
            (tmp / k).write_text(v)
        wave = np.arange(3599.0, 3603.0, 0.25)
        fe = lambda f: 0.2 * np.sqrt(np.abs(f))
        for k in ("s2.txt", "s3.txt", "s4.txt", "s5.txt", "s1.txt", "one.txt"):
            for var, ferr in ((True, None), (False, fe)):
                want.append(float(g["get_num_col_file"](str(tmp / k))))
                code.append(f"put(&mut bin,&[get_num_col_file(&d.join({json.dumps(k)})).unwrap() as f64]);")
                try:
                    w, f, e = g["read_spectra"](str(tmp / k), f_error=ferr, variance_column=var)
                    want += [0.0] + list(np.atleast_1d(w)) + list(np.atleast_1d(f)) + list(np.atleast_1d(e))
                except OSError:
                    want.append(1.0)
                except ValueError:
                    want.append(2.0)
                fr = "FError::Default" if ferr is None else "FError::Func(&|f:&[f64]| f.iter().map(|x| 0.2*x.abs().sqrt()).collect())"
                code.append(f"let r=read_spectra(&d.join({json.dumps(k)}),{fr},{str(var).lower()}); put(&mut bin,&[tag(&r)]);"
                            "if let Ok((w,f,e))=&r {put(&mut bin,w); put(&mut bin,f); put(&mut bin,e);}")
        for rng_ in (None, (3600.0, 3601.5), (3601.0, 3601.0)):
            want += list(np.asarray(g["trim_waves"](wave, rng_), float))
            rr = "None" if rng_ is None else f"Some(({rng_[0]!r},{rng_[1]!r}))"
            code.append(f"put(&mut bin,&trim_waves(&{json.dumps(wave.tolist())},{rr}).iter().map(|&b| b as i32 as f64).collect::<Vec<_>>());")
        for k in ("m2.txt", "m1.txt", "m0.txt", "m3.txt", "missing.txt", None):
            with contextlib.redirect_stdout(out), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                masks, n = g["read_masks_file"](None if k is None else str(tmp / k))
            want.append(float(n))
            try:
                want += [0.0] + list(np.asarray(g["sel_waves"](masks, wave), float))
            except TypeError:
                want.append(3.0)
            except ValueError:
                want.append(2.0)
            arg = "None" if k is None else f"Some(&d.join({json.dumps(k)}))"
            code.append(f"let (m,n)=read_masks_file({arg},\"/opt/bin/fit_elines.py\").unwrap(); put(&mut bin,&[n as f64]);"
                        f"match sel_waves(m.as_ref(),&{json.dumps(wave.tolist())}) {{Ok(s)=>{{put(&mut bin,&[0.0]); put(&mut bin,&s.iter().map(|&b| b as i32 as f64).collect::<Vec<_>>());}}"
                        "Err(PyIoError::Type(_))=>put(&mut bin,&[3.0]), Err(PyIoError::Value(_))=>put(&mut bin,&[2.0]), Err(e)=>panic!(\"{e:?}\")}")
        with contextlib.redirect_stdout(out):
            t0 = g["print_time"]()
            t1 = g["print_time"](time_ini=1700000000.9)
            t2 = g["print_time"](print_seed=False, get_time_only=True)
            g["print_done"](t0 - 5)
            g["print_done"](1766399990.5, message="stage A")
            t3 = g["print_block_init"]("block X", print_seed=True)
        want += [t0, t1, t2, t3]
        now = clock.now
        code += [f"let t0=print_time(true,None,false,{now!r}); let t1=print_time(true,Some(1700000000.9),false,{now!r});",
                 f"let t2=print_time(false,None,true,{now!r}); print_done(PyNum::Int(t0-5),None,{now!r});",
                 f"print_done(PyNum::Float(1766399990.5),Some(\"stage A\"),{now!r}); let t3=print_block_init(\"block X\",true,{now!r});",
                 "put(&mut bin,&[t0 as f64,t1 as f64,t2 as f64,t3 as f64]);"]
        py, rs = tmp / "py", tmp / "rs"
        py.mkdir(); rs.mkdir()
        wl = [6562.85, 4861.36, 5006.843, 3727.0]
        g["create_emission_lines_mask_file_from_list"](wl, output_path=str(py))
        g["create_emission_lines_mask_file_from_list"](wl, eline_half_range=7.5, output_path=str(py), label="L")
        g["create_emission_lines_file_from_list"](wl + [float("nan"), 12345.678], output_path=str(py))
        g["create_emission_lines_file_from_list"](wl, output_path=str(py), label="L")
        g["create_ConfigAutoSSP_from_lists"](["4800 5100", "6500 6700"], ["a.cfg", "b.cfg"], output_path=str(py), label="L")
        code += [f"create_emission_lines_mask_file_from_list(&{json.dumps(wl)},16.0,Some(&d.join(\"rs\")),None).unwrap();",
                 f"create_emission_lines_mask_file_from_list(&{json.dumps(wl)},7.5,Some(&d.join(\"rs\")),Some(\"L\")).unwrap();",
                 f"create_emission_lines_file_from_list(&{json.dumps(wl)}.iter().copied().chain([f64::NAN,12345.678]).collect::<Vec<_>>(),Some(&d.join(\"rs\")),None).unwrap();",
                 f"create_emission_lines_file_from_list(&{json.dumps(wl)},Some(&d.join(\"rs\")),Some(\"L\")).unwrap();",
                 "create_config_auto_ssp_from_lists(&[\"4800 5100\",\"6500 6700\"],&[\"a.cfg\",\"b.cfg\"],Some(&d.join(\"rs\")),Some(\"L\")).unwrap();"]
        p = g["readFileArgumentParser"]()
        lines = ["--a 1 --b 2", "  x   y # comment z", "#all comment", "", "a#b c"]
        for l in lines:
            r = list(p.convert_arg_line_to_args(l))
            exp_r = "Vec::<String>::new()" if not r else f"vec!{json.dumps(r)}.iter().map(|s: &&str| s.to_string()).collect::<Vec<String>>()"
            code.append(f"assert_eq!(convert_arg_line_to_args({json.dumps(l)}), {exp_r});")
        cmds = ["echo hi; echo err 1>&2; printf 'a\\r\\nb'", "echo out; exit 3", "true"]
        for i, c in enumerate(cmds):
            with contextlib.redirect_stdout(out):
                g["call_cmnd"](c, verbose=(i != 2))
            g["call_cmnd"](c, logfile=str(py / "log.txt"))
            code += [f"call_cmnd({json.dumps(c)},None,{str(i != 2).lower()}).unwrap();",
                     f"call_cmnd({json.dumps(c)},Some((&d.join(\"rs\").join(\"log.txt\"),true)),true).unwrap();"]
        code.append("std::fs::write(d.join(\"bin\"),bin).unwrap();}")
        with native_driver(None, "\n".join(code)) as run:
            sout = run((str(tmp) + "\n").encode()).decode()
        got = np.frombuffer((tmp / "bin").read_bytes(), dtype=float)
        want = np.array(want, dtype=float)
        assert got.size == want.size, (got.size, want.size)
        bad = np.flatnonzero((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)))
        assert bad.size == 0, (bad[:5], got[bad[:5]], want[bad[:5]])
        exp = out.getvalue().replace("\n", "\n")
        if sout != exp:
            import difflib
            print("".join(difflib.unified_diff(exp.splitlines(True), sout.splitlines(True))))
            sys.exit(1)
        for f in sorted(py.iterdir()):
            assert f.read_bytes() == (rs / f.name).read_bytes(), (f.name, f.read_bytes()[:200], (rs / f.name).read_bytes()[:200])
        print(f"io helpers: {want.size} values/tags, {len(list(py.iterdir()))} written files, {len(lines)} argument lines "
              f"and stdout ({len(sout)} chars) identical")


if __name__ == "__main__":
    main()
