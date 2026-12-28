"""Replay dap_tools.fit_emission_line_system (plot=False) on real LVM emission lines.

Uses the real frame tests/reference/_examples/data/[e_]m_lvmSCFrame-00006109.fits: Halpha+[NII],
[SII], Hbeta and [OIII] systems with the production defaults and option variants (run modes,
untied kinematics, background order 0/1/2, initial/fixed velocity, bad-pixel masks, NaN and
zero-error pixels) plus the reference ValueError/InsufficientEmissionLineDataError paths. The
pinned function, fitter classes and SciPy least_squares run unchanged and share the legacy
RandomState with Rust; everything returned is compared bit for bit.
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_lm_fit import namespace, TOOLS
from check_wls import native_driver, reference


def rust_opts(o):
    parts = []
    for k, v in o.items():
        if k == "sigma_bounds": parts.append(f"sigma_bounds:({float(v[0])!r},{float(v[1])!r})")
        elif k == "initial_velocity": parts.append(f"initial_velocity:Some({float(v)!r})")
        elif k == "run_mode": parts.append(f"run_mode:{json.dumps(v)}.into()")
        elif isinstance(v, bool): parts.append(f"{k}:{str(v).lower()}")
        elif k in ("n_mc", "n_loops", "bg_order"): parts.append(f"{k}:{int(v)}")
        else: parts.append(f"{k}:{float(v)!r}")
    return "SystemOpts{" + ",".join(parts + ["..SystemOpts::default()"]) + "}"


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    reference(ref, TOOLS, {"guide_vel", "guide_sigma", "fit_elines_main"}, g)
    g["ConfigEmissionModel"] = g["ConfigEmissionModel"]
    reference(ref, "lvmdap/dap_tools.py", {"InsufficientEmissionLineDataError", "fit_emission_line_system"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    with fits.open(data / "m_lvmSCFrame-00006109.fits") as f, fits.open(data / "e_m_lvmSCFrame-00006109.fits") as e:
        real_f, real_e = np.asarray(f[0].data, float), np.asarray(e[0].data, float)
    wl_all = 3600.0 + 0.5 * np.arange(real_f.shape[1])
    np.random.seed(2612202058)
    gen = np.random.default_rng(2212)
    ha, s2, hb, o3 = [6583.45, 6548.05, 6562.85], [6716.44, 6730.82], [4861.36], [4958.91, 5006.84]
    cases = [
        (ha, dict(n_mc=30, n_loops=15)),                     # production defaults
        (ha, dict(n_mc=8, n_loops=4, run_mode="RND")),
        (s2, dict(n_mc=8, n_loops=3, run_mode="RND", tie_kinematics=False, bg_order=1)),
        (hb, dict(n_mc=6, n_loops=3, run_mode="LM", initial_velocity=40.0, add_background=False)),
        (o3, dict(n_mc=6, n_loops=3, redshift=0.0001, fixed_velocity=True)),
        (o3, dict(n_mc=6, n_loops=2, bg_order=0, initial_velocity=900.0)),
        (ha, dict(n_mc=6, n_loops=3, run_mode="LM", redefine_max=False, sigma_guess=1.5)),
        ([9900.0], dict(n_mc=4, n_loops=2)),                 # Insufficient data (beyond the frame)
        (ha, dict(sigma_bounds=(2.0, 1.0))),                 # ValueError
        (ha, dict(velocity_range=-1.0)),                     # ValueError
    ]
    code = ["#[allow(non_upper_case_globals)] const NaN: f64 = f64::NAN;",
            "use lvmdap_rs::{emission_system::*, fit_elines::ElinesFit, rng::LegacyRandomState};",
            "use std::io::Write; fn main(){let mut out=std::io::stdout().lock();",
            "let mut rng=LegacyRandomState::new(2612202058); let mut msgs=String::new();",
            "let mut put=|v:&[f64]|{for x in v {out.write_all(&x.to_ne_bytes()).unwrap();}};"]
    expected, texts, n_ok = [], [], 0
    for k, (lines, o) in enumerate(cases):
        fib = k % 2
        lo, hi = min(lines) - 160, max(lines) + 160
        sel = (wl_all > lo) & (wl_all < hi)
        wl, flux, eflux = wl_all[sel], real_f[fib, sel].copy(), real_e[fib, sel].copy()
        bad = None
        if k == 4:
            bad = gen.random(wl.size) < 0.05
        if k == 6:
            flux[gen.integers(0, wl.size, 4)] = np.nan
            eflux[gen.integers(0, wl.size, 6)] = 0.0
        kw = dict(o)
        try:
            with np.errstate(all="ignore"):
                r = g["fit_emission_line_system"](wl, flux, eflux, lines, bad_pixel_mask=bad, **kw)
            el = r["fit"]
            kind = 0.0 if type(el).__name__ == "EmissionLinesRND" else 1.0
            expected += [np.array([0.0, kind]), np.asarray(el.model, float), np.ravel(el.final_fit_params_mean),
                         np.ravel(el.final_fit_params_std), np.array([el.final_chi_sq]),
                         r["mask"].astype(float), r["wavelength"], r["flux"], r["eflux"],
                         np.ravel(r["config"].guess), np.ravel(r["config"].pars_0), np.ravel(r["config"].pars_1)]
            n_ok += 1
            out = ("match r {Ok(r)=>{let (k,e_m,fm,fs,fc)=match &r.fit {ElinesFit::Rnd(e)=>(0.0,&e.model,&e.final_fit_params_mean,&e.final_fit_params_std,e.final_chi_sq),"
                   "ElinesFit::Lm(e)=>(1.0,&e.model,&e.final_fit_params_mean,&e.final_fit_params_std,e.final_chi_sq)};"
                   "put(&[0.0,k]); put(e_m); for x in fm {put(x);} for x in fs {put(x);} put(&[fc]);"
                   "put(&r.mask.iter().map(|&b| b as i32 as f64).collect::<Vec<_>>()); put(&r.wavelength); put(&r.flux); put(&r.eflux);"
                   "for x in r.config.guess.iter().chain(&r.config.lower).chain(&r.config.upper) {put(x);}}"
                   " Err(e)=>panic!(\"{e:?}\")}")
        except ValueError as ex:
            kind = 2.0 if type(ex).__name__ == "InsufficientEmissionLineDataError" else 1.0
            texts.append(str(ex)); expected.append(np.array([kind]))
            out = (f"match r {{Err(SystemError::Insufficient(m))=>{{assert_eq!(m, {json.dumps(str(ex))});put(&[2.0]);}}"
                   f"Err(SystemError::Value(m))=>{{assert_eq!(m, {json.dumps(str(ex))});put(&[1.0]);}} x=>panic!(\"{{:?}}\", x.err())}}")
        badlit = "None" if bad is None else "Some(&" + json.dumps([bool(b) for b in bad]) + "[..])"
        code += [f"let w:Vec<f64>={json.dumps(wl.tolist())}.to_vec();",
                 f"let f:Vec<f64>={json.dumps(flux.tolist())}.to_vec();",
                 f"let s:Vec<f64>={json.dumps(eflux.tolist())}.to_vec();",
                 f"let r=fit_emission_line_system(&w,&f,&s,&{json.dumps([float(x) for x in lines])},&{rust_opts(o)},{badlit},&mut rng);",
                 out]
    expected.append(np.array([np.random.randn(), np.random.rand()]))
    code.append("put(&[rng.gauss(), rng.random_sample()]);")
    with native_driver(None, "\n".join(code) + "}") as run:
        got = np.frombuffer(run(b""), dtype=float)
    want = np.concatenate(expected)
    assert got.size == want.size, (got.size, want.size)
    bad_ = np.flatnonzero((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)))
    if bad_.size:
        ends = np.cumsum([e.size for e in expected])
        b = int(np.searchsorted(ends, bad_[0], side="right"))
        lo = ends[b - 1] if b else 0
        print("first mismatch block", b, "offset", bad_[0] - lo, "\n want", want[lo:ends[b]][:8], "\n got ", got[lo:ends[b]][:8])
        sys.exit(1)
    print(f"{len(cases)} fit_emission_line_system calls on real LVM lines ({n_ok} fits, {len(texts)} reference "
          f"errors) matched bit-exactly ({want.size} values); messages: {texts}")


if __name__ == "__main__":
    main()
