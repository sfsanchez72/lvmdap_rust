"""Replay gas_tools.fit_elines_main (RND, LM, BOTH and an unknown mode) with guide_vel/guide_sigma.

Runs the unchanged pinned functions and classes (scipy least_squares for LM) on real LVM frame
fluxes/errors (3900-4000 A, both fibers) and synthetic Ca H&K, sharing the legacy RandomState
with the Rust port. Compared bit for bit: returned class, model, final mean/std, final
chi-square, latest fit, configuration ranges/guess/to_fit and the next RNG draws.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_lm_fit import namespace, TOOLS
from check_rnd_fit import configs
from check_wls import native_driver, reference


def opt_rust(o):
    def f(v): return "None" if v is None else f"Some({float(v)!r})"
    def i(v): return "None" if v is None else f"Some({int(v)})"
    return ("FitElinesOpts{" + f"run_mode:{json.dumps(o['run_mode'])}.into(),n_mc:{o['n_MC']},n_loops:{o['n_loops']},"
            f"redefine_max:{str(o['redefine_max']).lower()},flux_max:{f(o['flux_max'])},"
            f"redefine_min:{str(o['redefine_min']).lower()},randomize_flux:{str(o['randomize_flux']).lower()},"
            f"vel_guide:{f(o['vel_guide'])},vel_mask:{i(o['vel_mask'])},vel_fixed:{i(o['vel_fixed'])},"
            f"sigma_guide:{f(o['sigma_guide'])},sigma_fixed:{i(o['sigma_fixed'])},"
            "..FitElinesOpts::default()}")


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    reference(ref, TOOLS, {"guide_vel", "guide_sigma", "fit_elines_main"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    with fits.open(data / "m_lvmSCFrame-00006109.fits") as f, fits.open(data / "e_m_lvmSCFrame-00006109.fits") as e:
        real_f, real_e = np.asarray(f[0].data, float), np.asarray(e[0].data, float)
    np.random.seed(2612202058)
    gen = np.random.default_rng(2212)
    variants = [
        dict(run_mode="RND", n_MC=10, n_loops=3),
        dict(run_mode="LM", n_MC=4, n_loops=2, vel_guide=20.0, vel_mask=1, vel_fixed=1),
        dict(run_mode="both", n_MC=6, n_loops=2, sigma_guide=1.7, vel_mask=True, sigma_fixed=2, redefine_max=True),
        dict(run_mode="xx", n_MC=8, n_loops=2, vel_guide=-15.0, vel_mask=1, vel_fixed=0, redefine_max=True,
             flux_max=30.0, redefine_min=True, randomize_flux=True),
        dict(run_mode="LM", n_MC=3, n_loops=2, redefine_max=True, sigma_guide=-1.0, vel_mask=0),
        dict(run_mode="BOTH", n_MC=5, n_loops=3, vel_guide=5.0, vel_mask=1, vel_fixed=True, sigma_guide=2.2, sigma_fixed=1),
    ]
    code = ["#[allow(non_upper_case_globals)] const NaN: f64 = f64::NAN;",
            "use lvmdap_rs::{emission_model::EmissionModels, fit_elines::*, rng::LegacyRandomState};",
            "use std::io::Write; fn main(){let mut out=std::io::stdout().lock();",
            "let mut rng=LegacyRandomState::new(2612202058);",
            "let mut put=|v:&[f64]|{for x in v {out.write_all(&x.to_ne_bytes()).unwrap();}};"]
    expected, cases, kinds = [], 0, {}
    wave = np.arange(3900., 4000., 0.5)
    sel = slice(600, 800)
    with tempfile.TemporaryDirectory() as tmp:
        for ic, text in enumerate(configs()):
            path = Path(tmp) / f"c{ic}.cfg"
            path.write_text(text)
            for iv, var in enumerate(variants):
                o = dict(redefine_max=False, flux_max=None, redefine_min=False, randomize_flux=False,
                         vel_guide=None, vel_mask=None, vel_fixed=2, sigma_guide=None, sigma_fixed=2)
                o.update(var)
                src = (ic + iv) % 3
                if src < 2:
                    flux, sigma = real_f[src, sel].copy(), np.abs(real_e[src, sel]).copy()
                else:
                    truth = (20 * np.exp(-0.5 * ((wave - 3933.66 * (1 + 25 / 299792.458)) / 1.6) ** 2) / 4.0
                             + 9 * np.exp(-0.5 * ((wave - 3968.47 * (1 + 25 / 299792.458)) / 1.6) ** 2) / 4.0 + 0.6)
                    sigma = gen.uniform(0.05, 0.3, wave.size)
                    flux = truth + gen.normal(size=wave.size) * sigma
                cfg = g["ConfigEmissionModel"](str(path))
                cases += 1
                try:
                    with np.errstate(all="ignore"):
                        el = g["fit_elines_main"](wave, flux, sigma, cfg, **o)
                except (ValueError, IndexError, np.linalg.LinAlgError):
                    el = None
                ro = {k: (int(v) if isinstance(v, bool) and k in ("vel_mask", "vel_fixed", "sigma_fixed") else v) for k, v in o.items()}
                head = [f"let cfg=EmissionModels::from_text({json.dumps(text)}).unwrap();",
                        f"let w:Vec<f64>={json.dumps(wave.tolist())}.to_vec();",
                        f"let f:Vec<f64>={json.dumps(flux.tolist())}.to_vec();",
                        f"let s:Vec<f64>={json.dumps(sigma.tolist())}.to_vec();",
                        f"let o={opt_rust(ro)};"]
                if el is None:
                    kinds["error"] = kinds.get("error", 0) + 1
                    code += head + ["assert!(fit_elines_main(&w,&f,&s,&cfg,&o,&mut rng).is_err());"]
                    continue
                kind = 0.0 if type(el).__name__ == "EmissionLinesRND" else 1.0
                kinds[kind] = kinds.get(kind, 0) + 1
                code += head + ["let el=fit_elines_main(&w,&f,&s,&cfg,&o,&mut rng).unwrap();",
                         "let (k,m,fm,fs,fc,lf,c)=match &el {ElinesFit::Rnd(e)=>(0.0,&e.model,&e.final_fit_params_mean,&e.final_fit_params_std,e.final_chi_sq,&e.latest_fit,&e.config),"
                         "ElinesFit::Lm(e)=>(1.0,&e.model,&e.final_fit_params_mean,&e.final_fit_params_std,e.final_chi_sq,&e.latest_fit,&e.config)};",
                         "put(&[k]); put(m); for r in fm {put(r);} for r in fs {put(r);} put(&[fc]); for r in lf {put(r);}",
                         "for r in c.lower.iter().chain(&c.upper).chain(&c.guess) {put(r);}",
                         "for r in &c.to_fit {put(&r.iter().map(|&b| b as i32 as f64).collect::<Vec<_>>());}"]
                expected += [np.array([kind]), np.asarray(el.model, float), np.ravel(el.final_fit_params_mean),
                             np.ravel(el.final_fit_params_std), np.array([el.final_chi_sq], float), np.ravel(el.latest_fit),
                             np.ravel(el.config.pars_0), np.ravel(el.config.pars_1), np.ravel(el.config.guess),
                             np.ravel(el.config.to_fit).astype(float)]
    expected.append(np.array([np.random.randn(), np.random.rand()]))
    code.append("put(&[rng.gauss(), rng.random_sample()]);")
    with native_driver(None, "\n".join(code) + "}") as run:
        got = np.frombuffer(run(b""), dtype=float)
    want = np.concatenate(expected)
    assert got.size == want.size, (got.size, want.size)
    bad = np.flatnonzero((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)))
    if bad.size:
        ends = np.cumsum([e.size for e in expected])
        b = int(np.searchsorted(ends, bad[0], side="right"))
        lo = ends[b - 1] if b else 0
        print("first mismatch block", b, "(case", b // 10, ") offset", bad[0] - lo)
        print(" want", want[lo:ends[b]][:8], "\n got ", got[lo:ends[b]][:8])
        sys.exit(1)
    print(f"{cases} fit_elines_main runs (returned RND {kinds.get(0.0, 0)}, LM {kinds.get(1.0, 0)}, "
          f"reference errors {kinds.get('error', 0)}) matched "
          f"bit-exactly ({want.size} values incl. guided ranges, to_fit masks and the next RNG draws)")


if __name__ == "__main__":
    main()
