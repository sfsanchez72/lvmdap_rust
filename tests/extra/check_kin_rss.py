"""Replay gas_tools.kin_rss_elines_main / kin_rss_elines_main_return / create_elines_table_EL.

Real LVM Halpha+[NII] spectra (both fibers of the example frame, plus scaled/NaN-contaminated
copies) are fitted with the pinned drivers and fitter classes on the shared legacy RandomState:
eflux given and synthesised, RND/LM/BOTH, memo (prints 'update'), guided, velocity/sigma guide
maps with masks, and an all-zero first spectrum (UnboundLocalError). Compared: the appended
out_file text, stdout, the in-place zeroing of the input arrays, spectra, parameter maps, the
elines table and the next RNG draws.
"""
import contextlib
import io
import itertools
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

from check_lm_fit import namespace, TOOLS
from check_wls import native_driver, reference

CFG = ("0 4 1.0 0.05\n"
       "eline\n6583.45 0 6500 6620 -1\n150 1 0 2000 -1\n1.4 1 0.6 3.0 -1\n0 1 -200 200 -1\n" + "0 0 0 0 -1\n" * 5 +
       "eline\n6562.85 0 6500 6620 -1\n500 1 0 8000 -1\n1.4 1 0.6 3.0 -1\n0 1 -200 200 -1\n" + "0 0 0 0 -1\n" * 5 +
       "eline\n6548.05 0 6500 6620 -1\n0.34 1 0 1 1\n1.4 1 0 0 1\n0 1 0 0 1\n" + "0 0 0 0 -1\n" * 5 +
       "poly1d\n20 1 -100 200 -1\n0 0 0 0 -1\n" + "0 0 0 0 -1\n" * 7)


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    g.update({"io": io, "itertools": itertools, "basename": os.path.basename, "Table": Table, "tab_vstack": vstack,
              "sys": types.SimpleNamespace(argv=["kin.py"], stdout=sys.stdout)})
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose", "output_spectra"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/gas.py", {"output_config_final_fit"}, g)
    g["__sigma_to_FWHM__"] = 2 * (2 * np.log(2)) ** 0.5
    reference(ref, TOOLS, {"guide_vel", "guide_sigma", "fit_elines_main", "create_emission_lines_parameters",
                           "append_emission_lines_parameters", "kin_rss_elines_main", "kin_rss_elines_main_return",
                           "create_elines_table_EL"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    with fits.open(data / "m_lvmSCFrame-00006109.fits") as f, fits.open(data / "e_m_lvmSCFrame-00006109.fits") as e:
        real_f, real_e = np.asarray(f[0].data, float), np.asarray(e[0].data, float)
    wl = 3600.0 + 0.5 * np.arange(real_f.shape[1])
    sel = (wl > 6500) & (wl < 6620)
    w = wl[sel]
    base_f = np.vstack([real_f[:, sel], 0.7 * real_f[::-1, sel]])
    base_e = np.vstack([real_e[:, sel], real_e[::-1, sel]])
    base_f[2, 10:13] = np.nan
    base_e[3, 5] = np.inf
    np.random.seed(2212)
    cases = [
        dict(run_mode="RND", n_MC=6, n_loops=3, eflux=True),
        dict(run_mode="BOTH", n_MC=5, n_loops=2, eflux=False, memo=True),
        dict(run_mode="LM", n_MC=4, n_loops=2, eflux=True, guided=True,
             vel_map=[10.0, -20.0, 5.0, 0.0], vel_mask_map=[1.0, 1.0, 0.0, 1.0], sigma_map=[1.5, 1.2, 1.0, 2.0], vel_fixed=1, sigma_fixed=1),
        dict(run_mode="RND", n_MC=4, n_loops=2, eflux=False, zero_first=True),
        dict(run_mode="both", n_MC=4, n_loops=2, eflux=True, ret=True, memo=True),
    ]
    code = ["#[allow(non_upper_case_globals)] const NaN: f64 = f64::NAN;",
            "#[allow(non_upper_case_globals)] const Infinity: f64 = f64::INFINITY;",
            "use lvmdap_rs::{emission_model::EmissionModels, kin_elines::*, rng::LegacyRandomState};",
            "use std::io::Write; use std::path::Path;",
            "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=d.trim().to_string();",
            f"let cfg=EmissionModels::from_text({json.dumps(CFG)}).unwrap(); let w:Vec<f64>={json.dumps(w.tolist())}.to_vec();",
            "let mut rng=LegacyRandomState::new(2212); let mut bin:Vec<u8>=Vec::new();",
            "let mut put=|b:&mut Vec<u8>,v:&[f64]|{for x in v {b.extend_from_slice(&x.to_ne_bytes());}};"]
    expected, stdout = [], io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        cfgp = Path(tmp) / "c.cfg"
        cfgp.write_text(CFG)
        py, rs = Path(tmp) / "py", Path(tmp) / "rs"
        py.mkdir(); rs.mkdir()
        for k, c in enumerate(cases):
            rf, re_ = base_f.copy(), base_e.copy()
            if c.get("zero_first"):
                rf[0] = 0.0
            cfg = g["ConfigEmissionModel"](str(cfgp))
            kw = {a: c[a] for a in ("run_mode", "n_MC", "n_loops", "memo", "guided", "vel_fixed", "sigma_fixed") if a in c}
            for m in ("vel_map", "vel_mask_map", "sigma_map"):
                if m in c: kw[m] = np.array(c[m])
            out = str(py / f"out{k}.txt")
            ok = True
            try:
                with contextlib.redirect_stdout(stdout), np.errstate(all="ignore"):
                    if c.get("ret"):
                        tab = g["kin_rss_elines_main_return"](w, rf, cfg, rss_eflux=re_ if c["eflux"] else None, **kw)
                    else:
                        spec, om = g["kin_rss_elines_main"](w, rf, cfg, out_file=out, rss_eflux=re_ if c["eflux"] else None, **kw)
            except UnboundLocalError:
                ok = False
            o = (f"KinRssOpts{{run_mode:{json.dumps(c['run_mode'])}.into(),n_mc:{c['n_MC']},n_loops:{c['n_loops']},"
                 f"memo:{str(c.get('memo', False)).lower()},guided:{str(c.get('guided', False)).lower()},"
                 f"vel_fixed:Some({c.get('vel_fixed', 2)}),sigma_fixed:Some({c.get('sigma_fixed', 2)}),..KinRssOpts::default()}}")
            mp = lambda m: f"Some(&{json.dumps(c[m])}[..])" if m in c else "None"
            code += [f"let mut rf:Vec<f64>={json.dumps(np.where(np.isnan(base_f), np.nan, base_f if not c.get('zero_first') else np.vstack([np.zeros_like(base_f[:1]), base_f[1:]])).ravel().tolist())}.to_vec();",
                     f"let mut re:Vec<f64>={json.dumps(base_e.ravel().tolist())}.to_vec();",
                     f"let maps=GuideMaps{{vel:{mp('vel_map')},vel_mask:{mp('vel_mask_map')},sigma:{mp('sigma_map')}}};",
                     f"let o={o}; let ef={'Some(&mut re[..])' if c['eflux'] else 'None'};"]
            if not ok:
                code.append(f"assert!(matches!(kin_rss_elines_main(&w,&mut rf,{w.size},&cfg,&Path::new(&d).join(\"out{k}.txt\"),ef,maps,&o,&mut rng),Err(KinError::UnboundEl)));")
                continue
            if c.get("ret"):
                cols = ["wl", "flux", "e_flux", "disp", "e_disp", "vel", "e_vel"]
                expected.append(np.column_stack([np.asarray(tab["id_fib"], float)] + [np.asarray(tab[x], float) for x in cols]).ravel())
                code.append("let rows=kin_rss_elines_main_return(&w,&mut rf,%d,&cfg,ef,maps,&o,&mut rng).unwrap();" % w.size)
                code.append("for r in &rows {put(&mut bin,&[r.id_fib as f64,r.wl,r.flux,r.e_flux,r.disp,r.e_disp,r.vel,r.e_vel]);}")
                code.append(f"assert_eq!(rows.iter().map(|r| r.model.clone()).collect::<Vec<_>>(), vec!{json.dumps([str(x) for x in tab['model']])});")
            else:
                expected += [np.ravel(spec)] + [np.ravel(v) for v in om.values()]
                code.append(f"let (spec,om)=kin_rss_elines_main(&w,&mut rf,{w.size},&cfg,&Path::new(&d).join(\"out{k}.txt\"),ef,maps,&o,&mut rng).unwrap();")
                code.append("put(&mut bin,&spec); for m in &om.maps {put(&mut bin,&m.2);}")
            expected += [rf.ravel(), re_.ravel()]
            code.append("put(&mut bin,&rf); put(&mut bin,&re);")
        expected.append(np.array([np.random.randn(), np.random.rand()]))
        code.append("put(&mut bin,&[rng.gauss(),rng.random_sample()]); std::fs::write(Path::new(&d).join(\"bin\"),bin).unwrap();}")
        with native_driver(None, "\n".join(code)) as run:
            sout = run((str(rs) + "\n").encode()).decode()
        got = np.frombuffer((rs / "bin").read_bytes(), dtype=float)
        want = np.concatenate(expected)
        assert got.size == want.size, (got.size, want.size)
        bad = np.flatnonzero((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)))
        if bad.size:
            ends = np.cumsum([e.size for e in expected]); b = int(np.searchsorted(ends, bad[0], side="right"))
            print("mismatch block", b, "offset", bad[0] - (ends[b - 1] if b else 0)); sys.exit(1)
        assert sout == stdout.getvalue(), (sout[:200], stdout.getvalue()[:200])
        for p in sorted(py.glob("out*.txt")):
            assert p.read_bytes() == (rs / p.name).read_bytes(), p.name
        n_out = sum(p.stat().st_size for p in py.glob("out*.txt"))
        print(f"{len(cases)} kin_rss driver runs ({sum(4 for _ in cases)} spectra; memo/guided/maps/UnboundLocalError) "
              f"bit-exact over {want.size} values incl. mutated inputs and RNG continuation; out files ({n_out} bytes) "
              f"and stdout ({len(sout)} chars) identical")


if __name__ == "__main__":
    main()
