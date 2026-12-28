"""End-to-end replay of EmissionLinesLM.fit (plot=0) against the pinned classes.

ConfigEmissionModel, EmissionLines and EmissionLinesLM run unchanged from the hash-checked
reference with SciPy's least_squares. Spectra are the real LVM frame fluxes and errors
(tests/reference/_examples/data/[e_]m_lvmSCFrame-00006109.fits, 3900-4000 A, both fibers)
plus synthetic Ca H&K lines. Both sides share the legacy RandomState stream. Compared bit
for bit: model, final mean/std, chi-squares, fitting-chain and chi-square-chain lengths,
the last evaluated parameters, best-fit locations, configuration count, final config guess
and the next RNG draws.
"""
import contextlib
from copy import deepcopy
import io
import json
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.optimize import least_squares

from check_wls import native_driver, reference
from check_rnd_fit import configs

GAS = "lvmdap/pyFIT3D/modelling/gas.py"
TOOLS = "lvmdap/pyFIT3D/common/gas_tools.py"
STATS = "lvmdap/pyFIT3D/common/stats.py"


def namespace(ref):
    consts = runpy.run_path(str(Path(ref) / "lvmdap/pyFIT3D/common/constants.py"))
    stats = reference(ref, STATS, {"pdl_stats", "WLS_invmat", "calc_chi_sq", "_STATS_POS"} - {"_STATS_POS"},
                      {"np": np, "_STATS_POS": {"mean": 0, "pRMS": 1, "median": 2, "min": 3,
                                                "max": 4, "adev": 5, "RMS": 6}})
    g = {"np": np, "sys": sys, "copy": deepcopy, "__c__": consts["__c__"],
         "_MODELS_ELINE_PAR": consts["_MODELS_ELINE_PAR"], "_EL_MODELS": consts["_EL_MODELS"],
         "__sigma_to_FWHM__": consts["__sigma_to_FWHM__"],
         "__ELRND_fine_search_option__": consts["__ELRND_fine_search_option__"],
         "__n_models_params__": consts["__n_models_params__"], "print_verbose": lambda *a, **k: None,
         "_STATS_POS": stats["_STATS_POS"], "pdl_stats": stats["pdl_stats"],
         "WLS_invmat": stats["WLS_invmat"], "calc_chi_sq": stats["calc_chi_sq"]}
    reference(ref, TOOLS, {"ConfigEmissionModel"}, g)
    g["least_squares"] = least_squares
    reference(ref, GAS, {"_eline_model", "_poly1d_model", "EmissionLines", "EmissionLinesRND", "EmissionLinesLM"}, g)
    return g


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    with fits.open(data / "m_lvmSCFrame-00006109.fits") as f, fits.open(data / "e_m_lvmSCFrame-00006109.fits") as e:
        real_f, real_e = np.asarray(f[0].data, float), np.asarray(e[0].data, float)
    np.random.seed(2612202058)
    gen = np.random.default_rng(2212)
    code = ["#[allow(non_upper_case_globals)] const NaN: f64 = f64::NAN;",
            "#[allow(non_upper_case_globals)] const Infinity: f64 = f64::INFINITY;",
            "use lvmdap_rs::{emission_model::EmissionModels, emission_lm::EmissionLinesLm, rng::LegacyRandomState};",
            "use std::io::Write; fn main(){let mut out=std::io::stdout().lock();",
            "let mut rng=LegacyRandomState::new(2612202058);",
            "let mut put=|v:&[f64]|{for x in v {out.write_all(&x.to_ne_bytes()).unwrap();}};"]
    expected, cases, errors, ok_fits, attempts = [], 0, 0, 0, 0
    wave = np.arange(3900., 4000., 0.5)
    sel = slice(int((3900 - 3600) / 0.5), int((4000 - 3600) / 0.5))
    with tempfile.TemporaryDirectory() as tmp:
        degenerate = configs()[2].replace("1.8 1 0.8 4.0 -1", "1.8 1 1.8 1.8 -1")   # free with lower == upper
        for ic, text in enumerate(configs() + [degenerate]):
            path = Path(tmp) / f"c{ic}.cfg"
            path.write_text(text)
            for src, n_mc, n_loops, check in (("real0", 6, 3, True), ("real1", 5, 2, True), ("synth", 8, 4, True),
                                             ("synth", 3, 5, False), ("zero", 4, 2, True), ("synth", 0, 2, True), ("realnan", 4, 2, True)):
                cases += 1
                if src == "realnan":
                    flux = real_f[0, sel].copy(); sigma = np.abs(real_e[0, sel]).copy(); flux[17] = np.nan
                elif src.startswith("real"):
                    flux = real_f[int(src[-1]), sel].copy(); sigma = np.abs(real_e[int(src[-1]), sel]).copy()
                elif src == "zero":
                    flux = np.zeros(wave.size); sigma = np.full(wave.size, 0.1)
                else:
                    truth = (20 * np.exp(-0.5 * ((wave - 3933.66 * (1 + 25 / 299792.458)) / 1.6) ** 2) / (1.6 * 2.5066)
                             + 9 * np.exp(-0.5 * ((wave - 3968.47 * (1 + 25 / 299792.458)) / 1.6) ** 2) / (1.6 * 2.5066) + 0.6)
                    sigma = gen.uniform(0.05, 0.3, wave.size)
                    flux = truth + gen.normal(size=wave.size) * sigma
                    sigma[gen.integers(0, wave.size, 3)] = 0.0
                cfg = g["ConfigEmissionModel"](str(path))
                obj = g["EmissionLinesLM"](wave, flux, sigma, cfg, n_mc, n_loops, 0.15, 0)
                try:
                    with np.errstate(all="ignore"):
                        obj.fit(check_stats=check)
                    failed = False
                    ok_fits += len(obj.best_fits_loc); attempts += len(obj.model_configurations)
                except (ValueError, IndexError, np.linalg.LinAlgError):
                    failed = True
                    errors += 1
                code += [f"let cfg=EmissionModels::from_text({json.dumps(text)}).unwrap();",
                         f"let w:Vec<f64>={json.dumps(wave.tolist())}.to_vec();",
                         f"let f:Vec<f64>={json.dumps(flux.tolist())}.to_vec();",
                         f"let s:Vec<f64>={json.dumps(sigma.tolist())}.to_vec();",
                         f"let mut e=EmissionLinesLm::new(w,f,s,&cfg,{n_mc},{n_loops},0.15,0).unwrap();",
                         f"let r=e.fit(&mut rng,{str(check).lower()});"]
                if failed:
                    code.append("assert!(r.is_err());")
                    continue
                code += ["r.unwrap();",
                         "put(&e.model); for r in &e.final_fit_params_mean { put(r); } for r in &e.final_fit_params_std { put(r); }",
                         "put(&[e.final_chi_sq, e.latest_chi_sq, e.fitting_chain.len() as f64, e.chi_sq_chain.len() as f64,"
                         " e.model_configurations.len() as f64]);",
                         "put(&e.best_fits_loc.iter().map(|&x| x as f64).collect::<Vec<_>>());",
                         "for r in e.latest_fit.iter().chain(&e.config.guess) { put(r); }"]
                expected += [np.asarray(obj.model, float), np.ravel(obj.final_fit_params_mean), np.ravel(obj.final_fit_params_std),
                             np.array([obj.final_chi_sq, obj.latest_chi_sq, len(obj.fitting_chain), len(obj.chi_sq_chain),
                                       len(obj.model_configurations)], float),
                             np.array(obj.best_fits_loc, float), np.ravel(obj.latest_fit), np.ravel(obj.config.guess)]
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
        print("first mismatch block", b, "offset", bad[0] - lo)
        print(" want", want[lo:ends[b]][:8], "\n got ", got[lo:ends[b]][:8])
        sys.exit(1)
    print(f"{cases} EmissionLinesLM.fit runs ({errors} reference errors; {ok_fits} successful and "
          f"{attempts - ok_fits} failed least_squares attempts) matched bit-exactly "
          f"({want.size} values incl. chains, final statistics and the next RNG draws)")


if __name__ == "__main__":
    main()
