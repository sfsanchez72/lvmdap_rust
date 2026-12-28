"""Replay of pyFIT3D StPopSynt.output_coeffs_MC_return_test, output_fits, output_single_ssp and
output_gas_emission_return (src/stpopsynt.rs) against the pinned methods, with time.time() pinned in pyFIT3D io.

Inputs:
- real pyFIT3D SSP libraries;
- output spectra built from real binned SFrame fibres and their wavelength grid;
- single-SSP tables with int, negative and float IDs;
- system lists with and without a fitted EL.

Arrays must match bit for bit, files byte for byte, and text and errors must be identical."""
import os
import contextlib, glob, io, json, os, sys, tempfile, time, types
from pathlib import Path
import numpy as np
from astropy.io import fits
from check_wls import native_driver
LIBS = [os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/gsd01_156.fits",
        os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/gsd01_3.fits",
        os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/miles_3_solar.fits"]
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def arr(a):
    return "vec![" + ",".join("f64::NAN" if np.isnan(x) else repr(float(x)) for x in np.ravel(a)) + "]"


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import lvmdap.pyFIT3D.common.io as pio
    import lvmdap.pyFIT3D.modelling.stellar as st
    from lvmdap.pyFIT3D.modelling.stellar import SSPModels, StPopSynt
    clock = types.SimpleNamespace(now=1766400000.25)
    pio.time = types.SimpleNamespace(time=lambda: clock.now)
    st.sys = types.SimpleNamespace(argv=["/usr/bin/auto_ssp_elines_single.py"])
    rng = np.random.default_rng(3525)
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    (tmp / "py").mkdir(); (tmp / "rs").mkdir()
    code = ["use lvmdap_rs::{stpopsynt::*, gas_output::PyNum}; use std::path::Path;",
            "fn main(){ let mut out=String::new(); let rs=Path::new(" + json.dumps(str(tmp / "rs")) + ");",
            "let bits=|v:&[f64]| v.iter().map(|x| format!(\"{:x}\", x.to_bits())).collect::<Vec<_>>().join(\",\");"]
    want = []
    # output_coeffs_MC_return_test
    for lib in LIBS:
        m = SSPModels(lib)
        for case in range(3):
            n = [m.n_models, 1, m.n_models][case]
            c = rng.dirichlet(np.full(m.n_models, 0.4)); c[::4] = np.nan
            ssp = types.SimpleNamespace(n_models=n, age_models=m.age_models, metallicity_models=m.metallicity_models, mass_to_light=m.mass_to_light)
            ns = types.SimpleNamespace(ssp=ssp, coeffs_ssp_MC=None if case == 2 else c, coeffs_norm=c * 0.9, min_coeffs_norm=c * 0.7,
                                       coeffs_ssp_MC_rms=c * 0.1, best_AV=0.37 + case)
            a = StPopSynt.output_coeffs_MC_return_test(ns)
            want.append(f"{list(a.shape)}:" + ",".join("%x" % v for v in a.ravel().view(np.uint64)))
            code.append(f"{{let ages={arr(m.age_models)}; let mets={arr(m.metallicity_models)}; let ml={arr(m.mass_to_light)}; let c={arr(c)};"
                        f"let cn:Vec<f64>=c.iter().map(|x| x*0.9).collect(); let mcn:Vec<f64>=c.iter().map(|x| x*0.7).collect(); let rms:Vec<f64>=c.iter().map(|x| x*0.1).collect();"
                        f"let v=CoeffsMcView{{n_models:{n},age_models:&ages,metallicity_models:&mets,mass_to_light:&ml,coeffs_ssp_mc:{'None' if case == 2 else 'Some(&c)'},"
                        f"coeffs_norm:&cn,min_coeffs_norm:&mcn,coeffs_ssp_mc_rms:&rms,coeffs_input_mc:&cn,coeffs_input_mc_rms:&rms,best_av:{0.37 + case!r},verbose:Verbose::Int(1)}};"
                        "let (a,s)=output_coeffs_mc_return_test(&v).unwrap(); out += &format!(\"{:?}:{}\", s, bits(&a)); out.push('\\0');}")
    # output_fits on real fibres
    f = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))[1]
    with fits.open(f) as h:
        F = np.nan_to_num(np.asarray(h["FLUX"].data, float))[:3, 1000:2500] * 1e16; wave = np.asarray(h["WAVE"].data, float)[1000:2500]
    for j in range(3):
        model = F[j] * rng.uniform(0.95, 1.05, F.shape[1])
        sl = [F[j], model, model + 0.2, F[j] - model, F[j] - model - 0.2, F[j] - 0.2]
        ns = types.SimpleNamespace(spectra={"raw_wave": wave}, output_spectra_list=sl)
        clock.now = 1766400000.25 + j
        StPopSynt.output_fits(ns, str(tmp / "py" / f"fit_{j}.fits"))
        want.append("ok")
        code.append("{let s:Vec<Vec<f64>>=vec![" + ",".join(arr(x) for x in sl) + f"]; let w={arr(wave)};"
                    f"output_fits(&rs.join(\"fit_{j}.fits\"),&s,&w,\"/usr/bin/auto_ssp_elines_single.py\",\"pyPipe3D v1.1.5\",{1766400000.25 + j!r},{1766400000.25 + j!r}).unwrap(); out += \"ok\"; out.push('\\0');}}")
    # output_single_ssp
    for j, tbl in enumerate([[(0, 0.0891, 0.019, 1.2345, 1.1), (7, 12.5893, 0.0004, 3.21, np.nan)], [(-3, 1.0, 0.02, 2.0, 2.0)],
                             [(1, 0.5, 0.02, 1.0, 1.0), (2.0, 1.0, 0.02, 1.0, 1.0)], []]):
        p = tmp / "py" / f"single_{j}.txt"
        p.write_text("old\n")
        ns = types.SimpleNamespace(output_table=tbl)
        try:
            StPopSynt.output_single_ssp(ns, str(p)); want.append("ok")
        except ValueError as e:
            want.append(f"ValueError: {e}")
        rows = ",".join(f"({'PyNum::Int(' + str(r[0]) + ')' if isinstance(r[0], int) else 'PyNum::Float(' + repr(float(r[0])) + ')'},[{','.join('f64::NAN' if np.isnan(x) else repr(float(x)) for x in r[1:])}])" for r in tbl)
        code.append(f"{{std::fs::write(rs.join(\"single_{j}.txt\"),\"old\\n\").unwrap(); match output_single_ssp(&rs.join(\"single_{j}.txt\"),&[{rows}]) {{Ok(())=>out+=\"ok\", Err(e)=>out+=&e}} out.push('\\0');}}")
    # output_gas_emission_return
    for fit_gas, els, verbose in [(True, [False, False], 1), (True, [False, True, False], 1), (False, [True], 1), (True, [False], 0), (True, [], True)]:
        systems = [{"EL": types.SimpleNamespace(output=lambda **k: None) if e else None} for e in els]
        ns = types.SimpleNamespace(fit_gas=fit_gas, verbose=verbose, config=types.SimpleNamespace(systems=systems, systems_config=[None] * len(els)))
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                StPopSynt.output_gas_emission_return(ns)
            want.append("ok|" + buf.getvalue())
        except NameError as e:
            want.append(f"NameError: {e}|" + buf.getvalue())
        vb = "Verbose::True" if verbose is True else f"Verbose::Int({verbose})"
        code.append(f"{{match output_gas_emission_return({str(fit_gas).lower()},&[{','.join(str(e).lower() for e in els)}],{vb}) {{Ok(s)=>out+=&format!(\"ok|{{s}}\"), Err((e,s))=>out+=&format!(\"{{e}}|{{s}}\")}} out.push('\\0');}}")
    code.append("print!(\"{out}\"); }")
    with native_driver(None, "\n".join(code)) as run:
        got = run(b"").decode().split("\0")[:-1]
    assert len(got) == len(want), (len(got), len(want))
    for i, (a, b) in enumerate(zip(want, got)):
        assert a == b, (i, a[:300], b[:300])
    nf = 0
    for p in sorted((tmp / "py").iterdir()):
        assert p.read_bytes() == (tmp / "rs" / p.name).read_bytes(), p.name
        nf += 1
    print(f"StPopSynt output_coeffs_MC_return_test/output_fits/output_single_ssp/output_gas_emission_return: {len(want)} calls "
          f"(3 real SSP libraries, real-fibre spectra), arrays bitwise, {nf} files byte-identical, errors and text identical")


if __name__ == "__main__":
    main()
