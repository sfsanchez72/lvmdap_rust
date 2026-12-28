"""Replay gas_tools map/cube outputs: create/append/output_emission_lines_parameters,
output_emission_lines_spectra and load_spec.

Parameter maps are filled for RSS (int spaxels) and cube ((ix, iy) spaxels) layouts from
configurations with eline and poly1d models (poly1d continuum integrals over the real LVM
wavelength grid use scalar float64 powers). The map arrays are compared bit for bit and the FITS
files written by output_emission_lines_parameters / output_emission_lines_spectra byte for byte,
with time.time() pinned to a deterministic sequence. The configuration with poly1d first
reproduces the reference IndexError in output_emission_lines_parameters.
"""
import json
import sys
import tempfile
import types
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_lm_fit import namespace, TOOLS
from check_rnd_fit import configs
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    consts = {"__version__": "pyPipe3D v1.1.5", "__n_models_params__": 9}
    clock = types.SimpleNamespace(n=0)
    def tick():
        clock.n += 1
        return 1766400000.0 + 0.37 * clock.n
    g.update({"fits": fits, "datetime": datetime, "os": __import__("os"), "time": types.SimpleNamespace(time=tick), **consts})
    sig2fwhm = 2 * (2 * np.log(2)) ** 0.5
    g["__sigma_to_FWHM__"] = sig2fwhm
    reference(ref, "lvmdap/pyFIT3D/common/io.py",
              {"get_data_from_fits", "get_wave_from_header", "array_to_fits", "write_img_header"}, g)
    reference(ref, TOOLS, {"load_spec", "create_emission_lines_parameters", "append_emission_lines_parameters",
                           "output_emission_lines_parameters", "output_emission_lines_spectra"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    frame, eframe = data / "m_lvmSCFrame-00006109.fits", data / "e_m_lvmSCFrame-00006109.fits"
    gen = np.random.default_rng(22121)
    texts = configs() + ["0 2 1.0 0.05\npoly1d\n0.5 1 -5 5 -1\n0.01 1 -1 1 -1\n" + "0 0 0 0 -1\n" * 7 +
                         "eline\n6562.85 0 6500 6600 -1\n10.0 1 0.0 60.0 -1\n1.8 1 0.8 4.0 -1\n0.0 1 -150 150 -1\n" +
                         "0 0 0 0 -1\n" * 5]
    code = ["#[allow(non_upper_case_globals)] const NaN: f64 = f64::NAN;",
            "use lvmdap_rs::{emission_model::EmissionModels, gas_maps::*, pyfits::*};",
            "use std::io::Write; use std::path::Path;",
            "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=d.trim().to_string();",
            "let mut n=0u32; let mut tick=move || {n+=1; 1766400000.0 + 0.37*n as f64};",
            "let mut out=std::io::stdout().lock(); let mut put=|v:&[f64]|{for x in v {out.write_all(&x.to_ne_bytes()).unwrap();}};"]
    expected, n_err = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        py, rs = Path(tmp) / "py", Path(tmp) / "rs"
        py.mkdir(); rs.mkdir()
        wave_all = g["get_wave_from_header"](g["get_data_from_fits"](str(frame), header=True)[1], wave_axis=1)
        for ic, text in enumerate(texts):
            path = Path(tmp) / f"c{ic}.cfg"
            path.write_text(text)
            cfg = g["ConfigEmissionModel"](str(path))
            sel = slice(500 + 300 * ic, 700 + 300 * ic)
            w = wave_all[sel]
            for layout, shape, spax in (("rss", (5,), [0, 3, 4, -1]), ("cube", (2, 3), [(0, 0), (2, 1), (1, 0)])):
                om = g["create_emission_lines_parameters"](cfg, shape if layout == "cube" else 5)
                code.append(f"let cfg=EmissionModels::from_text({json.dumps(text)}).unwrap(); let w:Vec<f64>={json.dumps(w.tolist())}.to_vec();")
                code.append(f"let mut om=create_emission_lines_parameters(&cfg,&{list(shape)});")
                for sp in spax:
                    pars = [gen.normal(size=9) * 10 ** gen.uniform(-3, 2) for _ in cfg.model_types]
                    std = [np.abs(gen.normal(size=9)) for _ in cfg.model_types]
                    el = types.SimpleNamespace(config=cfg, wavelength=w, final_fit_params_mean=pars, final_fit_params_std=std)
                    g["append_emission_lines_parameters"](el, om, sp)
                    lit = lambda a: "vec![" + ",".join(f"{json.dumps([float(x) for x in r])}.to_vec()" for r in a) + "]"
                    rsp = f"Spaxel::Two({sp[0]},{sp[1]})" if isinstance(sp, tuple) else f"Spaxel::One({sp})"
                    code.append(f"append_emission_lines_parameters(&cfg,&w,&{lit(pars)},&{lit(std)},&mut om,{rsp}).unwrap();")
                for k, v in om.items():
                    expected.append(np.ravel(v))
                    code.append(f"put(&om.get({json.dumps(k)}).unwrap().2);")
                prefix = f"{layout}{ic}"
                try:
                    g["output_emission_lines_parameters"](str(py / prefix), cfg, om)
                    code.append(f"output_emission_lines_parameters(&format!(\"{{d}}/{prefix}\"),&cfg,&om,&mut tick).unwrap();")
                except IndexError:
                    n_err += 1
                    # the writes before the failure happened; Rust stops at the same point
                    code.append(f"assert_eq!(output_emission_lines_parameters(&format!(\"{{d}}/{prefix}\"),&cfg,&om,&mut tick),Err(MapsError::Index));")
        # spectra outputs: RSS frame with its header (wave_axis=1) and a fresh cube (wave_axis=3)
        wave, flux, h, ef = g["load_spec"](str(frame), wave_axis=1, error_filename=str(eframe))
        expected += [np.asarray(wave, float), np.asarray(flux, float).ravel(), np.asarray(ef, float).ravel()]
        code.append(f"let (wv,fl,mut h,ef)=load_spec(Path::new({json.dumps(str(frame))}),1,Some(Path::new({json.dumps(str(eframe))})),0).unwrap();")
        code.append("match &wv {Wave::Float(v)=>put(v), _=>panic!()} for im in [&fl,&ef] {match &im.as_ref().unwrap().pixels {Pixels::F32(v)=>put(&v.iter().map(|&x| x as f64).collect::<Vec<_>>()), _=>panic!()}}")
        model = (flux * 0.9).astype(np.float64)
        res = flux - model
        g["output_emission_lines_spectra"](wave[:-1] if False else wave, [flux, model, res], h, prefix=str(py / "rss_sp"), wave_axis=1)
        code += ["let fl=fl.unwrap(); let fv=match &fl.pixels {Pixels::F32(v)=>v.clone(), _=>panic!()};",
                 "let md:Vec<f64>=fv.iter().map(|&x| (x*0.9f32) as f64).collect();",
                 "let rsd:Vec<f64>=fv.iter().zip(&md).map(|(&a,&b)| a as f64 - b).collect();",
                 "let wvv=match &wv {Wave::Float(v)=>v.clone(), _=>panic!()};",
                 "let mi=Image{shape:fl.shape.clone(),pixels:Pixels::F64(md)}; let ri=Image{shape:fl.shape.clone(),pixels:Pixels::F64(rsd)};",
                 "output_emission_lines_spectra(&wvv,[&fl,&mi,&ri],Some(&mut h),&format!(\"{d}/rss_sp\"),1,&mut tick).unwrap();"]
        cube = gen.normal(size=(6, 2, 3))
        cw = np.arange(4000.0, 4003.0, 0.5)
        g["output_emission_lines_spectra"](cw, [cube, cube * 2, cube - 1], None, prefix=str(py / "cube_sp"))
        cl = json.dumps(cube.ravel().tolist())
        code += [f"let c:Vec<f64>={cl}.to_vec(); let mk=|v:Vec<f64>| Image{{shape:vec![6,2,3],pixels:Pixels::F64(v)}};",
                 "let (a,b,e)=(mk(c.clone()),mk(c.iter().map(|x| x*2.0).collect()),mk(c.iter().map(|x| x-1.0).collect()));",
                 f"output_emission_lines_spectra(&{json.dumps(cw.tolist())},[&a,&b,&e],None,&format!(\"{{d}}/cube_sp\"),3,&mut tick).unwrap();}}"]
        with native_driver(None, "\n".join(code)) as run:
            got = np.frombuffer(run((str(rs) + "\n").encode()), dtype=float)
        want = np.concatenate(expected)
        assert got.size == want.size, (got.size, want.size)
        badv = np.flatnonzero(got.view("u8") != want.view("u8"))
        assert badv.size == 0, ("value mismatch", badv[:5], got[badv[:3]], want[badv[:3]])
        pyf, rsf = sorted(p.name for p in py.iterdir()), sorted(p.name for p in rs.iterdir())
        assert pyf == rsf, (set(pyf) ^ set(rsf))
        bad = [p for p in pyf if (py / p).read_bytes() != (rs / p).read_bytes()]
        if bad:
            a, b = (py / bad[0]).read_bytes(), (rs / bad[0]).read_bytes()
            print(bad[:5], [(i, a[i:i + 80], b[i:i + 80]) for i in range(0, 2880, 80) if a[i:i + 80] != b[i:i + 80]][:3])
            sys.exit(1)
        n = sum((py / p).stat().st_size for p in pyf)
        print(f"{len(texts) * 2} parameter-map sets (RSS and cube, eline+poly1d, {n_err} reference IndexErrors) bit-exact "
              f"({want.size} values incl. load_spec); {len(pyf)} FITS outputs byte-identical ({n} bytes)")


if __name__ == "__main__":
    main()
