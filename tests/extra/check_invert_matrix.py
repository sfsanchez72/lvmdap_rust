"""Replay EmissionLines.create_system_model and EmissionLinesRND._invert_matrix.

Pinned gas.py/gas_tools.py/stats.py methods run unchanged on a namespace
object. Each fixture runs two successive _invert_matrix calls sharing one
legacy RNG stream, then create_system_model with ignore_poly1d, and finally
the next Gaussian and uniform draws. Exceptions must be errors in Rust.
"""
from copy import deepcopy
import json
import sys
from types import MethodType, SimpleNamespace

import numpy as np

from check_rnd_stack import GAS, config, fixtures
from check_wls import native_driver, reference

TOOLS = "lvmdap/pyFIT3D/common/gas_tools.py"
STATS = "lvmdap/pyFIT3D/common/stats.py"


def main():
    ref = sys.argv[1]
    mod = reference(ref, GAS, {"_eline_model", "_poly1d_model"}, {"np": np, "__c__": 299792.458})
    stats = reference(ref, STATS, {"pdl_stats", "WLS_invmat"}, {"np": np, "_STATS_POS": {"median": 2}})
    cfg_ns = reference(ref, TOOLS, {"get_updated_guess", "_set_linkings"}, {"np": np, "copy": deepcopy},
                       "ConfigEmissionModel")
    el = reference(ref, GAS, {"_create_single_model", "create_system_model", "update_fitting"},
                   {"np": np, "copy": deepcopy}, "EmissionLines")
    rnd = reference(ref, GAS, {"_models_flux_stacked", "_WLS_models", "_coeffs_to_models", "_invert_matrix"},
                    {"np": np, "copy": deepcopy, "_MODELS_ELINE_PAR": {"flux": 1},
                     "WLS_invmat": stats["WLS_invmat"], "pdl_stats": stats["pdl_stats"],
                     "_STATS_POS": {"median": 2}}, "EmissionLinesRND")

    gen = np.random.default_rng(2212)
    np.random.seed(2612202058)
    code = ["use lvmdap_rs::{emission_model::EmissionModels, emission_lines as el, rng::LegacyRandomState};",
            "use std::io::Write; fn main(){let mut out=std::io::stdout().lock();",
            "let mut rng=LegacyRandomState::new(2612202058);",
            "let mut put=|v:&[f64]|{for x in v {out.write_all(&x.to_ne_bytes()).unwrap();}};"]
    expected, calls, errors, labels = [], 0, 0, []
    for n in (31, 187):
        wave = np.arange(n) * .5 + 3900.
        code.append(f"let w:Vec<f64>=(0..{n}).map(|j| 3900.+j as f64*0.5).collect();")
        for rows in fixtures():
            for normed in (False, True):
                for threshold in (True, False):
                    flux = gen.normal(size=n) + 3. * np.exp(-0.5 * ((wave - 3933.7) / 1.3) ** 2)
                    sigma = gen.uniform(.1, .6, n)
                    text = config(rows)
                    cfg = SimpleNamespace(n_models=len(rows), model_types=[], to_fit=[], links=[],
                                          pars_0=[], pars_1=[], guess=[])
                    for name in ("get_updated_guess", "_set_linkings"):
                        setattr(cfg, name, MethodType(cfg_ns[name], cfg))
                    lines = text.splitlines()
                    for i in range(len(rows)):
                        cfg.model_types.append(lines[1 + i * 10])
                        g, mask, lo, hi, links = np.loadtxt(lines[2 + i * 10:11 + i * 10]).T
                        cfg.guess.append(g)
                        cfg.to_fit.append(mask.astype(bool))
                        cfg.links.append(links.astype(int))
                        cfg.pars_0.append(lo)
                        cfg.pars_1.append(hi)
                    obj = SimpleNamespace(config=cfg, latest_fit=[g + .25 for g in cfg.guess],
                                          fitting_chain=[], wavelength=wave, flux_fit=flux,
                                          sigma_flux=sigma)
                    obj._eline_model = lambda parameters, normed=False, w=wave: mod["_eline_model"](parameters, wavelength=w, normed=normed)
                    obj._poly1d_model = lambda parameters, w=wave: mod["_poly1d_model"](parameters, w)
                    for name, src in (("_create_single_model", el), ("create_system_model", el),
                                      ("update_fitting", el), ("_models_flux_stacked", rnd),
                                      ("_WLS_models", rnd), ("_coeffs_to_models", rnd),
                                      ("_invert_matrix", rnd)):
                        setattr(obj, name, MethodType(src[name], obj))
                    code += [f"let (mut cfg,_,_)=EmissionModels::load_config({json.dumps(text)}).unwrap();",
                             "let mut latest=cfg.guess.clone(); let mut chain=vec![];",
                             "for x in latest.iter_mut().flatten(){*x+=0.25;}",
                             f"let f:Vec<f64>={json.dumps(flux.tolist())}.to_vec();",
                             f"let s:Vec<f64>={json.dumps(sigma.tolist())}.to_vec();"]
                    nb = str(normed).lower()
                    th = str(threshold).lower()
                    for _ in range(2):
                        calls += 1
                        call = f"el::invert_matrix(&mut cfg,&mut latest,&mut chain,&w,&f,&s,&mut rng,{nb},{th})"
                        try:
                            with np.errstate(all="ignore"):
                                model = obj._invert_matrix(normed=normed, threshold=threshold)
                        except (IndexError, ValueError, np.linalg.LinAlgError):
                            errors += 1
                            code.append(f"assert!({call}.is_err());")
                            break
                        expected += [model, np.ravel(obj.latest_fit)]
                        labels += [("model", n, rows, normed, threshold, _), ("latest", n, rows, normed, threshold, _)]
                        code += [f"let m={call}.unwrap(); put(&m);",
                                 "for r in &latest { put(r); }",
                                 f"assert_eq!(chain.len(),{len(obj.fitting_chain)});"]
                    with np.errstate(all="ignore"):
                        sysm = obj.create_system_model(ignore_poly1d=True)
                    expected.append(sysm)
                    labels.append(("system", n, rows, normed, threshold))
                    code.append("put(&el::create_system_model(&cfg,&latest,&w,false,true,None).unwrap());")
    expected.append(np.array([np.random.randn(), np.random.rand()]))
    code.append("put(&[rng.gauss(), rng.random_sample()]);")
    with native_driver(None, "\n".join(code) + "}") as run:
        got = np.frombuffer(run(b""), dtype=float)
    want = np.concatenate(expected)
    bad = np.flatnonzero((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)))
    if bad.size:
        ends = np.cumsum([e.size for e in expected])
        b = int(np.searchsorted(ends, bad[0], side="right"))
        print("first mismatch block", b, "of", len(expected), "offset", bad[0] - (ends[b - 1] if b else 0),
              "labels", labels[b] if b < len(labels) else "rng")
        for k in range(max(0, b - 2), b + 1):
            lo = ends[k - 1] if k else 0
            print(k, labels[k][0], "want", want[lo:ends[k]][:6], "got", got[lo:ends[k]][:6])
    assert got.size == want.size, (got.size, want.size)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    finite = ~np.isnan(want)
    np.testing.assert_array_equal(got[finite].view("u8"), want[finite].view("u8"))
    print(f"{calls} _invert_matrix calls ({errors} reference errors) and "
          f"{want.size} exact model/parameter values matched, including the next RNG draws")


if __name__ == "__main__":
    main()
