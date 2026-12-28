"""Replay the emission-line text outputs byte for byte.

EmissionLinesRND.output / EmissionLinesLM.output (output_config_final_fit, io.output_spectra via
np.savetxt, ConfigEmissionModel.print with its OUT_CONFIG stdout line) after fit_elines_main fits
of real LVM lines, with append mode and int/tuple spec ids; plus output_config_final_fit with
explicit parameters, ConfigEmissionModel.print(list_parameters) to stdout and a fuzz of Python's
'.4f', '.4g' and '%.18g' formatting (random, tie, tiny/huge, signed-zero and non-finite values).
"""
import contextlib
import io
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_lm_fit import namespace, TOOLS
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    reference(ref, TOOLS, {"guide_vel", "guide_sigma", "fit_elines_main"}, g)
    reference(ref, "lvmdap/dap_tools.py", {"InsufficientEmissionLineDataError", "fit_emission_line_system"}, g)
    g["io"] = io
    import itertools
    g["itertools"] = itertools
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose", "output_spectra"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/gas.py", {"output_config_final_fit"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    with fits.open(data / "m_lvmSCFrame-00006109.fits") as f, fits.open(data / "e_m_lvmSCFrame-00006109.fits") as e:
        real_f, real_e = np.asarray(f[0].data, float), np.asarray(e[0].data, float)
    wl_all = 3600.0 + 0.5 * np.arange(real_f.shape[1])
    np.random.seed(2212)
    gen = np.random.default_rng(22122)
    systems = [([6583.45, 6548.05, 6562.85], "both", 0), ([6716.44, 6730.82], "RND", 1),
               ([4958.91, 5006.84], "LM", 0), ([4861.36], "both", 1)]
    code = ["#[allow(non_upper_case_globals)] const NaN: f64 = f64::NAN;",
            "#[allow(non_upper_case_globals)] const Infinity: f64 = f64::INFINITY;",
            "use lvmdap_rs::{emission_system::*, fit_elines::ElinesFit, gas_output::*, npcompat::*, rng::LegacyRandomState};",
            "use std::path::Path; use std::io::Write as _;",
            "fn main(){let mut rng=LegacyRandomState::new(2212); let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=Path::new(d.trim());"]
    with tempfile.TemporaryDirectory() as tmp:
        py, rs = Path(tmp) / "py", Path(tmp) / "rs"
        py.mkdir(); rs.mkdir()
        stdout = io.StringIO()
        stdout.name = "<stdout>"  # sys.stdout.name in production
        for k, (lines, mode, fib) in enumerate(systems):
            sel = (wl_all > min(lines) - 120) & (wl_all < max(lines) + 120)
            wl, fl, ef = wl_all[sel], real_f[fib, sel], real_e[fib, sel]
            with np.errstate(all="ignore"):
                r = g["fit_emission_line_system"](wl, fl, ef, lines, n_mc=6, n_loops=3, run_mode=mode)
            el = r["fit"]
            spec_id = [None, 7, (3, 11), 0][k]
            append = k > 0
            with contextlib.redirect_stdout(stdout):
                el.output_to_screen(spec_id=spec_id)
                el.output(str(py / "out.txt"), filename_spectra=str(py / f"spec{k}.txt"),
                          filename_config=str(py / f"conf{k}.txt") if k != 1 else None,
                          append_output=append, spec_id=spec_id)
            sid = "None" if spec_id is None else (f"Some(SpecId::Two({spec_id[0]},{spec_id[1]}))" if isinstance(spec_id, tuple) else f"Some(SpecId::One({spec_id}))")
            conf = "None" if k == 1 else f'Some(&d.join("conf{k}.txt"))'
            code += [f"let w:Vec<f64>={json.dumps(wl.tolist())}.to_vec(); let f:Vec<f64>={json.dumps(fl.tolist())}.to_vec(); let s:Vec<f64>={json.dumps(ef.tolist())}.to_vec();",
                     f"let o=SystemOpts{{n_mc:6,n_loops:3,run_mode:{json.dumps(mode)}.into(),..SystemOpts::default()}};",
                     f"let r=fit_emission_line_system(&w,&f,&s,&{json.dumps(lines)},&o,None,&mut rng).unwrap();",
                     "let cfg=match r.fit {ElinesFit::Rnd(mut e)=>{e.output_to_screen(" + sid + ").unwrap(); e.output(&d.join(\"out.txt\"),Some(&d.join(\"spec" + str(k) + ".txt\"))," + conf + f",{str(append).lower()},{sid}).unwrap(); e.config}},",
                     "ElinesFit::Lm(mut e)=>{e.output_to_screen(" + sid + ").unwrap(); e.output(&d.join(\"out.txt\"),Some(&d.join(\"spec" + str(k) + ".txt\"))," + conf + f",{str(append).lower()},{sid}).unwrap(); e.config}}}};"]
            # explicit parameters and list_parameters on the fitted configuration
            pars = [p + gen.normal(size=p.size) * 10 ** gen.uniform(-6, 4) for p in el.config.guess]
            pars[0][2] = -0.0
            epars = [np.abs(gen.normal(size=p.size)) for p in el.config.guess]
            chi = float(gen.uniform(0, 5))
            with open(py / "extra.txt", "a") as fh:
                g["output_config_final_fit"](el.config, fh, chi, parameters=pars,
                                             e_parameters=epars if k % 2 else None, spec_id=k)
            with contextlib.redirect_stdout(stdout):
                el.config.print(list_parameters=pars)
            lit = lambda a: "vec![" + ",".join(f"{json.dumps([float(x) for x in r])}.to_vec()" for r in a) + "]"
            code += [f"let pars:Vec<Vec<f64>>={lit(pars)}; let epars:Vec<Vec<f64>>={lit(epars)};",
                     "{let mut fh=std::fs::OpenOptions::new().create(true).append(true).open(d.join(\"extra.txt\")).unwrap();",
                     f"fh.write_all(output_config_final_fit_text(&cfg,{chi!r},Some(&pars),{'Some(&epars)' if k % 2 else 'None'},Some(SpecId::One({k}))).unwrap().as_bytes()).unwrap();}}",
                     "config_print(&cfg, Some(&pars), None, 1).unwrap();"]
        fmt_vals = np.concatenate([gen.normal(size=300) * 10.0 ** gen.integers(-12, 14, 300),
                                   np.array([0.0, -0.0, 0.5, 1.5, 2.5, 0.125, 1.125, 12345.0, 99995.0, 0.00012345,
                                             1e-5, 9.9995e-5, 123456789.0, 1e16, 1e22, 5e-324, 1.7976931348623157e308,
                                             np.nan, np.inf, -np.inf, -1.25e-7, 0.000099995, 6562.85, -1234.56785])])
        fmt_py = "|".join(f"{format(v, '.4f')};{format(v, '.4g')};{'%.18g' % v}" for v in fmt_vals)
        code += [f"let vals:Vec<f64>={json.dumps([float(v) for v in fmt_vals]).replace('NaN', 'NaN').replace('-Infinity', '-Infinity')}.to_vec();",
                 "let s=vals.iter().map(|&v| format!(\"{};{};{}\", py_format_f(v,4), py_format_g(v,4), py_format_g(v,18))).collect::<Vec<_>>().join(\"|\");",
                 "std::fs::write(d.join(\"fmt.txt\"), s).unwrap(); }"]
        with native_driver(None, "\n".join(code)) as run:
            outp = run((str(rs) + "\n").encode())
        bad = []
        for p in sorted(py.iterdir()):
            q = rs / p.name
            if not q.exists() or q.read_bytes() != p.read_bytes():
                bad.append(p.name)
        expected_stdout = stdout.getvalue()
        got_stdout = outp.decode().replace(str(rs), str(py))
        if got_stdout != expected_stdout:
            import difflib
            print("".join(list(difflib.unified_diff(expected_stdout.splitlines(True), got_stdout.splitlines(True)))[:30]))
            bad.append("stdout")
        if (rs / "fmt.txt").read_text() != fmt_py:
            a, b = (rs / "fmt.txt").read_text().split("|"), fmt_py.split("|")
            bad.append("fmt " + str([(x, y) for x, y in zip(a, b) if x != y][:5]))
        if bad:
            print("MISMATCH", bad); sys.exit(1)
        n_bytes = sum(p.stat().st_size for p in py.iterdir())
        print(f"{len(systems)} fitted systems (RND/LM/BOTH): output()/output_spectra/print files bit-identical "
              f"({n_bytes} bytes, append + int/tuple spec_id), explicit-parameter outputs, output_to_screen and print() stdout ({len(expected_stdout)} chars); {fmt_vals.size} values x 3 formats identical")


if __name__ == "__main__":
    main()
