"""Replay of the pyFIT3D StPopSynt writers in src/stpopsynt.rs against the pinned methods.

Methods covered:
- output_coeffs_MC (write_header True raises the reference TypeError after creating the file; False writes rows);
- _print_header;
- output_to_screen (plot off);
- output (header when the file is new, CSV line appended).

Inputs are the three real pyFIT3D SSP libraries (SSPModels) with seeded coefficient/result sets, including NaN,
negative and int-valued results (lml = lmass = 0, an int AV_min). Files and printed text must be byte-identical."""
import os
import contextlib, io, json, os, sys, tempfile, types
from pathlib import Path
import numpy as np
from check_wls import native_driver
LIBS = [os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/gsd01_156.fits",
        os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/gsd01_3.fits",
        os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/miles_3_solar.fits"]
NAMES = ["rms", "med_flux", "best_redshift", "e_redshift", "best_sigma", "e_sigma", "AV_min", "e_AV_min", "age_min", "e_age_min",
         "met_min", "e_met_min", "age_min_mass", "e_age_min_mass", "met_min_mass", "e_met_min_mass", "systemic_velocity"]


def pn(v):
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool): return f"PyNum::Int({int(v)})"
    x = float(v)
    return "PyNum::Float(f64::NAN)" if np.isnan(x) else (f"PyNum::Float({'-' if x < 0 else ''}f64::INFINITY)" if np.isinf(x) else f"PyNum::Float({x!r})")


def arr(a):
    return "vec![" + ",".join("f64::NAN" if np.isnan(x) else repr(float(x)) for x in a) + "]"


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.modelling.stellar import SSPModels, StPopSynt
    rng = np.random.default_rng(3480)
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    (tmp / "py").mkdir(); (tmp / "rs").mkdir()
    code = ["use lvmdap_rs::{stpopsynt::*, gas_output::PyNum}; use std::path::Path;",
            "fn main(){ let mut out=String::new(); let rs=Path::new(" + json.dumps(str(tmp / "rs")) + ");"]
    want, k = [], 0
    for lib in LIBS:
        m = SSPModels(lib)
        n = m.n_models
        for case in range(6):
            k += 1
            c = rng.dirichlet(np.full(n, 0.4)); c[rng.random(n) < 0.3] = 0.0
            if case == 1: c[::3] = np.nan
            cmc = None if case == 2 else c
            cn = c / np.nansum(c); mcn = cn * 0.8; rms_c = rng.uniform(0, 0.05, n)
            vals = {k_: float(rng.normal(0.3, 0.5)) for k_ in NAMES}
            vals["best_redshift"] = float(rng.uniform(0, 0.03)); vals["best_sigma"] = float(rng.uniform(0, 300))
            vals["AV_min"] = [0.37, 1.0, 12345.678, 0.0001234, -0.5, 2][case]
            if case == 1: vals["e_sigma"] = np.nan
            res = [float(x) for x in rng.normal(1, 2, 22)]
            if case == 3: res[-2:] = [0, 0]
            if case == 4: res[11] = np.float64(1234.5); res[0] = np.inf
            ssp = types.SimpleNamespace(n_models=n, age_models=m.age_models, metallicity_models=m.metallicity_models,
                                        mass_to_light=m.mass_to_light, wavenorm=m.wavenorm)
            sigma_inst = None if case % 2 else 2.6
            ns = types.SimpleNamespace(ssp=ssp, coeffs_ssp_MC=cmc, coeffs_norm=cn, min_coeffs_norm=mcn, coeffs_ssp_MC_rms=rms_c,
                                       coeffs_input_MC=cn, coeffs_input_MC_rms=rms_c, best_AV=vals["AV_min"] if case != 5 else 0.25,
                                       verbose=1, output_results=res, plot=0, sigma_inst=sigma_inst, mass_to_light=1.5,
                                       spectra={}, output_spectra_list=[], filename=lib, filename_nl_fit=LIBS[case % 3], config=None, **vals)
            ns._print_header = types.MethodType(StPopSynt._print_header, ns)
            r = []
            for wh in (True, False):
                p = tmp / "py" / f"coeffs_{k}_{int(wh)}.txt"
                try:
                    StPopSynt.output_coeffs_MC(ns, str(p), write_header=wh); r.append("ok")
                except TypeError as e:
                    r.append(f"TypeError: {e}")
            StPopSynt._print_header(ns, str(tmp / "py" / f"hdr_{k}.txt"))
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    StPopSynt.output_to_screen(ns)
                r.append(buf.getvalue())
            except ValueError as e:
                r.append(f"ValueError: {e}")
            for rep in range(2):
                StPopSynt.output(ns, str(tmp / "py" / f"out_{k}.csv"))
            want.append("\x01".join(r))
            av_rs = pn(vals["AV_min"])
            view_c = (f"let ages={arr(m.age_models)}; let mets={arr(m.metallicity_models)}; let ml={arr(m.mass_to_light)};"
                      f"let cmc={'None::<Vec<f64>>' if cmc is None else 'Some(' + arr(cmc) + ')'}; let cn={arr(cn)}; let mcn={arr(mcn)}; let rms={arr(rms_c)};"
                      f"let v=CoeffsMcView{{n_models:{n},age_models:&ages,metallicity_models:&mets,mass_to_light:&ml,coeffs_ssp_mc:cmc.as_deref(),"
                      f"coeffs_norm:&cn,min_coeffs_norm:&mcn,coeffs_ssp_mc_rms:&rms,coeffs_input_mc:&cn,coeffs_input_mc_rms:&rms,"
                      f"best_av:{float(ns.best_AV)!r},verbose:Verbose::Int(1)}};")
            rv = ("let r=ResultsView{output_results:vec![" + ",".join(pn(x) for x in res) + "],"
                  + ",".join(f"{a.lower() if a not in ('AV_min', 'e_AV_min') else a.lower().replace('av', 'av')}:{pn(vals[a]) if a != 'AV_min' else av_rs}" for a in NAMES)
                  + f",sigma_inst_is_none:{str(sigma_inst is None).lower()}}};")
            wn = str(m.wavenorm)
            code.append("{" + view_c + rv +
                        f"let mut r_=Vec::new(); for wh in [true,false] {{ match output_coeffs_mc(&v,&rs.join(format!(\"coeffs_{k}_{{}}.txt\", wh as i32)),wh) {{Ok(())=>r_.push(\"ok\".to_string()), Err(e)=>r_.push(e)}} }}"
                        f"print_header(&rs.join(\"hdr_{k}.txt\"),{json.dumps(lib)},{json.dumps(LIBS[case % 3])},{json.dumps(wn)}).unwrap();"
                        f"match output_to_screen_text(&r) {{Ok(s)=>r_.push(s), Err(e)=>r_.push(e)}}"
                        f"for _ in 0..2 {{ output(&r,&rs.join(\"out_{k}.csv\"),{json.dumps(lib)},{json.dumps(LIBS[case % 3])},{json.dumps(wn)}).unwrap(); }}"
                        "out += &r_.join(\"\\x01\"); out.push('\\0'); }")
    code.append("print!(\"{out}\"); }")
    with native_driver(None, "\n".join(code)) as run:
        got = run(b"").decode().split("\0")[:-1]
    assert len(got) == len(want), (len(got), len(want))
    for i, (a, b) in enumerate(zip(want, got)):
        assert a == b, (i, a[:600], b[:600])
    nfiles = 0
    for p in sorted((tmp / "py").iterdir()):
        q = tmp / "rs" / p.name
        assert q.exists() and p.read_bytes() == q.read_bytes(), p.name
        nfiles += 1
    assert nfiles == len(list((tmp / "rs").iterdir()))
    print(f"StPopSynt output_coeffs_MC/_print_header/output_to_screen/output: {len(want)} states on 3 real pyFIT3D SSP libraries, "
          f"{nfiles} files byte-identical (incl. the write_header TypeError), printed text identical")


if __name__ == "__main__":
    main()
