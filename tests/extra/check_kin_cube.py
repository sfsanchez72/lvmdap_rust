"""Replay gas_tools.kin_cube_elines_main on a (nw, 2, 3) cube of real LVM Halpha+[NII] spectra.

Spaxels come from both fibers of the example frame (scaled copies, a NaN-contaminated column and
an all-zero spaxel). Pinned driver and fitters share the legacy RandomState with Rust; RND/BOTH,
memo, guide maps, synthesised/given eflux and oversize_chi are covered. Compared: out_file text,
stdout, in-place zeroing of the cube views, spectra, (ny, nx) parameter maps, next RNG draws.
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

from check_kin_rss import CFG
from check_lm_fit import namespace, TOOLS
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    g.update({"io": io, "itertools": itertools, "basename": os.path.basename, "Table": Table, "tab_vstack": vstack,
              "sys": types.SimpleNamespace(argv=["kin.py"], stdout=sys.stdout)})
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose", "output_spectra"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/gas.py", {"output_config_final_fit"}, g)
    g["__sigma_to_FWHM__"] = 2 * (2 * np.log(2)) ** 0.5
    reference(ref, TOOLS, {"guide_vel", "guide_sigma", "fit_elines_main", "create_emission_lines_parameters",
                           "append_emission_lines_parameters", "kin_cube_elines_main"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    with fits.open(data / "m_lvmSCFrame-00006109.fits") as f, fits.open(data / "e_m_lvmSCFrame-00006109.fits") as e:
        real_f, real_e = np.asarray(f[0].data, float), np.asarray(e[0].data, float)
    wl = 3600.0 + 0.5 * np.arange(real_f.shape[1])
    sel = (wl > 6500) & (wl < 6620)
    w = wl[sel]
    nw = w.size
    sp = [real_f[0, sel], real_f[1, sel], 0.6 * real_f[0, sel], np.zeros(nw), 1.3 * real_f[1, sel], 0.9 * real_f[0, sel]]
    ep = [real_e[0, sel], real_e[1, sel], real_e[0, sel], real_e[1, sel], real_e[1, sel], real_e[0, sel]]
    base_f = np.stack(sp, axis=1).reshape(nw, 2, 3)
    base_e = np.stack(ep, axis=1).reshape(nw, 2, 3)
    base_f[20:23, 1, 2] = np.nan
    base_e[7, 0, 1] = np.nan
    np.random.seed(2212)
    cases = [
        dict(run_mode="RND", n_MC=5, n_loops=2, eflux=True),
        dict(run_mode="BOTH", n_MC=4, n_loops=2, eflux=False, memo=True, oversize_chi=True),
        dict(run_mode="RND", n_MC=4, n_loops=2, eflux=True, vel_fixed=1, sigma_fixed=0,
             vel_map=[[10.0, -20.0, 5.0], [0.0, 3.0, 8.0]], vel_mask_map=[[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
             sigma_map=[[1.5, 1.2, 1.0], [2.0, 1.4, 1.1]], redefine_min=False),
    ]
    code = ["#[allow(non_upper_case_globals)] const NaN: f64 = f64::NAN;",
            "use lvmdap_rs::{emission_model::EmissionModels, kin_elines::*, rng::LegacyRandomState};",
            "use std::path::Path;",
            "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=d.trim().to_string();",
            f"let cfg=EmissionModels::from_text({json.dumps(CFG)}).unwrap(); let w:Vec<f64>={json.dumps(w.tolist())}.to_vec();",
            "let mut rng=LegacyRandomState::new(2212); let mut bin:Vec<u8>=Vec::new();",
            "let put=|b:&mut Vec<u8>,v:&[f64]|{for x in v {b.extend_from_slice(&x.to_ne_bytes());}};"]
    expected, stdout = [], io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        cfgp = Path(tmp) / "c.cfg"
        cfgp.write_text(CFG)
        py, rs = Path(tmp) / "py", Path(tmp) / "rs"
        py.mkdir(); rs.mkdir()
        for k, c in enumerate(cases):
            cf_, ce = base_f.copy(), base_e.copy()
            cfg = g["ConfigEmissionModel"](str(cfgp))
            kw = {a: c[a] for a in ("run_mode", "n_MC", "n_loops", "memo", "vel_fixed", "sigma_fixed", "oversize_chi", "redefine_min") if a in c}
            for m in ("vel_map", "vel_mask_map", "sigma_map"):
                if m in c: kw[m] = np.array(c[m])
            with contextlib.redirect_stdout(stdout), np.errstate(all="ignore"):
                spec, om = g["kin_cube_elines_main"](w, cf_, cfg, out_file=str(py / f"out{k}.txt"),
                                                     cube_eflux=ce if c["eflux"] else None, **kw)
            o = (f"KinCubeOpts{{run_mode:{json.dumps(c['run_mode'])}.into(),n_mc:{c['n_MC']},n_loops:{c['n_loops']},"
                 f"memo:{str(c.get('memo', False)).lower()},oversize_chi:{str(c.get('oversize_chi', False)).lower()},"
                 f"redefine_min:{str(c.get('redefine_min', True)).lower()},"
                 f"vel_fixed:Some({c.get('vel_fixed', 2)}),sigma_fixed:Some({c.get('sigma_fixed', 2)}),..KinCubeOpts::default()}}")
            mp = lambda m: f"Some(&{json.dumps(np.ravel(c[m]).tolist())}[..])" if m in c else "None"
            code += [f"let mut cf:Vec<f64>={json.dumps(base_f.ravel().tolist())}.to_vec();",
                     f"let mut ce:Vec<f64>={json.dumps(base_e.ravel().tolist())}.to_vec();",
                     f"let maps=GuideMaps{{vel:{mp('vel_map')},vel_mask:{mp('vel_mask_map')},sigma:{mp('sigma_map')}}};",
                     f"let o={o}; let ef={'Some(&mut ce[..])' if c['eflux'] else 'None'};",
                     f"let (spec,om)=kin_cube_elines_main(&w,&mut cf,({nw},2,3),&cfg,&Path::new(&d).join(\"out{k}.txt\"),ef,maps,&o,&mut rng).unwrap();",
                     "put(&mut bin,&spec); for m in &om.maps {put(&mut bin,&m.2);} put(&mut bin,&cf); put(&mut bin,&ce);"]
            expected += [np.ravel(spec)] + [np.ravel(v) for v in om.values()] + [cf_.ravel(), ce.ravel()]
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
        print(f"{len(cases)} kin_cube_elines_main runs (2x3 cubes of real spectra, {len(cases) * 6} spaxels) bit-exact over "
              f"{want.size} values incl. mutated cube views and RNG continuation; out files ({n_out} bytes) and stdout "
              f"({len(sout)} chars) identical")


if __name__ == "__main__":
    main()
