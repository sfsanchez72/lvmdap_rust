"""End-to-end replay of EmissionLinesRND.fit against the pinned classes.

ConfigEmissionModel, EmissionLines and EmissionLinesRND are executed unchanged
from the hash-checked reference (module globals supplied from the pinned
constants/stats modules). Both sides share the legacy RandomState seed
2612202058 across all cases, so any difference in draw count or order shows
up in every later case. Compared bit-exactly: model, final mean/std rows,
final and latest chi-square, n_loops_real, fitting-chain length, best-fit
locations, narrowed ranges, corrected guesses and the next two draws.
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

from check_wls import native_driver, reference

GAS = "lvmdap/pyFIT3D/modelling/gas.py"
TOOLS = "lvmdap/pyFIT3D/common/gas_tools.py"
STATS = "lvmdap/pyFIT3D/common/stats.py"


def configs():
    # Ca H&K-like system: free K, H linked in flux (x0.5) and sigma (+0), plus a
    # free constant background; variants exercise fixed sigma, single line,
    # three lines and a narrow v0 range.
    hk = ("0 3 0.5 0.1\n"
          "eline\n3933.66 0 3900 3950 -1\n12.0 1 0.0 60.0 -1\n1.8 1 0.8 4.0 -1\n0.0 1 -150 150 -1\n"
          + "0 0 0 0 -1\n" * 5 +
          "eline\n3968.47 0 3950 3990 -1\n6.0 1 0.5 1 1\n1.8 1 0.0 0.0 1\n0.0 1 0.0 0.0 1\n"
          + "0 0 0 0 -1\n" * 5 +
          "poly1d\n0.5 1 -5 5 -1\n" + "0 0 0 0 -1\n" * 8)
    fixed_sigma = hk.replace("1.8 1 0.8 4.0 -1", "1.8 0 0.8 4.0 -1")
    single = ("0 1 0.5 0.1\neline\n3933.66 0 3900 3950 -1\n12.0 1 0.0 60.0 -1\n"
              "1.8 1 0.8 4.0 -1\n20.0 1 -50 50 -1\n" + "0 0 0 0 -1\n" * 5)
    three = hk.replace("0 3 0.5 0.1", "0 4 0.5 0.1") + (
        "eline\n3970.07 0 3950 3990 -1\n3.0 1 0.0 30.0 -1\n1.2 1 0.6 3.0 -1\n0.0 0 -150 150 3\n"
        + "0 0 0 0 -1\n" * 5).replace("0.0 0 -150 150 3", "0.0 1 0.0 0.0 1")
    return [hk, fixed_sigma, single, three]


def main():
    ref = sys.argv[1]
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
    reference(ref, GAS, {"_eline_model", "_poly1d_model", "EmissionLines", "EmissionLinesRND"}, g)

    np.random.seed(2612202058)
    gen = np.random.default_rng(2212)
    code = ["use lvmdap_rs::{emission_model::EmissionModels, emission_rnd_fit::EmissionLinesRnd, rng::LegacyRandomState};",
            "use std::io::Write; fn main(){let mut out=std::io::stdout().lock();",
            "let mut rng=LegacyRandomState::new(2612202058);",
            "let mut put=|v:&[f64]|{for x in v {out.write_all(&x.to_ne_bytes()).unwrap();}};"]
    expected, cases, errors, messages = [], 0, 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for ic, text in enumerate(configs()):
            path = Path(tmp) / f"c{ic}.cfg"
            path.write_text(text)
            for n_mc, n_loops, fine, vel_fixed, sigma_fixed, randomize, scale in (
                    (20, 3, False, False, False, False, 0.15), (20, 5, True, False, False, False, 0.15),
                    (12, 2, True, True, True, True, 0.3), (7, 1, False, True, False, False, 0.15),
                    (20, 0, False, False, False, False, 0.15)):
                cases += 1
                wave = np.arange(3900., 4000., 0.5)
                truth = (20 * np.exp(-0.5 * ((wave - 3933.66 * (1 + 25 / 299792.458)) / 1.6) ** 2) / (1.6 * 2.5066)
                         + 9 * np.exp(-0.5 * ((wave - 3968.47 * (1 + 25 / 299792.458)) / 1.6) ** 2) / (1.6 * 2.5066) + 0.6)
                sigma = gen.uniform(0.05, 0.3, wave.size)
                flux = truth + gen.normal(size=wave.size) * sigma
                cfg = g["ConfigEmissionModel"](str(path))
                obj = g["EmissionLinesRND"](wave, flux, sigma, cfg, n_mc, n_loops, scale, 0, fine_search=fine)
                fmax = None if cases % 2 else 1.7 * float(flux.max())
                obj.redefine_max_flux(flux_max=fmax, redefine_min=cases % 3 == 0, max_factor=1.2, min_factor=0.012)
                expected += [np.ravel(obj.config.pars_0), np.ravel(obj.config.pars_1), np.ravel(obj.config.guess),
                             np.ravel(obj.latest_fit)]
                buf = io.StringIO()
                try:
                    with np.errstate(all="ignore"), contextlib.redirect_stdout(buf):
                        obj.fit(vel_fixed=vel_fixed, sigma_fixed=sigma_fixed, randomize_flux=randomize)
                    failed = False
                except (ValueError, IndexError, np.linalg.LinAlgError):
                    failed = True
                    errors += 1
                messages += buf.getvalue().count("RND unable to fit...")
                code += [f"let cfg=EmissionModels::from_text({json.dumps(text)}).unwrap();",
                         f"let w:Vec<f64>={json.dumps(wave.tolist())}.to_vec();",
                         f"let f:Vec<f64>={json.dumps(flux.tolist())}.to_vec();",
                         f"let s:Vec<f64>={json.dumps(sigma.tolist())}.to_vec();",
                         f"let mut e=EmissionLinesRnd::new(w,f,s,&cfg,{n_mc},{n_loops},{scale!r},0,Some({str(fine).lower()})).unwrap();",
                         f"e.redefine_max_flux({'None' if fmax is None else f'Some({fmax!r})'},{str(cases % 3 == 0).lower()},1.2,0.012).unwrap();",
                         "for r in e.config.lower.iter().chain(&e.config.upper).chain(&e.config.guess).chain(&e.latest_fit) { put(r); }",
                         f"let r=e.fit(&mut rng,{str(vel_fixed).lower()},{str(sigma_fixed).lower()},{str(randomize).lower()},true,true,false,true);"]
                if failed:
                    code.append("assert!(r.is_err());")
                    continue
                code += ["r.unwrap();",
                         "put(&e.model); for r in &e.final_fit_params_mean { put(r); } for r in &e.final_fit_params_std { put(r); }",
                         "put(&[e.final_chi_sq, e.latest_chi_sq, e.n_loops_real as f64, e.fitting_chain.len() as f64]);",
                         "put(&e.best_fits_loc.iter().map(|&x| x as f64).collect::<Vec<_>>());",
                         "for r in e.config.lower.iter().chain(&e.config.upper).chain(&e.config.guess) { put(r); }"]
                expected += [obj.model, np.ravel(obj.final_fit_params_mean), np.ravel(obj.final_fit_params_std),
                             np.array([obj.final_chi_sq, obj.latest_chi_sq, obj.n_loops_real, len(obj.fitting_chain)], float),
                             np.array(obj.best_fits_loc, float),
                             np.ravel(cfg.pars_0), np.ravel(cfg.pars_1), np.ravel(obj.config.guess)]
                # cfg above is the caller's object; EmissionLines deep-copies it, so compare its own copy.
                expected[-3] = np.ravel(obj.config.pars_0)
                expected[-2] = np.ravel(obj.config.pars_1)
                obj.update_config(obj.final_fit_params_mean, update_ranges=True, frac_range=0.2)
                obj.update_config()
                expected += [np.ravel(obj.config.pars_0), np.ravel(obj.config.pars_1), np.ravel(obj.config.guess)]
                code += ["let fm=e.final_fit_params_mean.clone(); e.update_config(Some(&fm),true,0.2).unwrap(); e.update_config(None,false,0.2).unwrap();",
                         "for r in e.config.lower.iter().chain(&e.config.upper).chain(&e.config.guess) { put(r); }"]
    expected.append(np.array([np.random.randn(), np.random.rand()]))
    code.append("put(&[rng.gauss(), rng.random_sample()]);")
    with native_driver(None, "\n".join(code) + "}") as run:
        raw = run(b"")
    msg = b"RND unable to fit...\n"
    assert raw.count(msg) == messages, (raw.count(msg), messages)
    got = np.frombuffer(raw.replace(msg, b""), dtype=float)
    want = np.concatenate(expected)
    assert got.size == want.size, (got.size, want.size)
    bad = np.flatnonzero((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)))
    if bad.size:
        ends = np.cumsum([e.size for e in expected])
        b = int(np.searchsorted(ends, bad[0], side="right"))
        lo = ends[b - 1] if b else 0
        print("first mismatch block", b, "offset", bad[0] - lo)
        print(" want", want[lo:ends[b]][:12], "\n got ", got[lo:ends[b]][:12])
        sys.exit(1)
    print(f"{cases} EmissionLinesRND.fit runs ({errors} reference errors, {messages} unable-to-fit) matched bit-exactly ({want.size} values incl. ranges, "
          "chains, final statistics and the next RNG draws)")


if __name__ == "__main__":
    main()
