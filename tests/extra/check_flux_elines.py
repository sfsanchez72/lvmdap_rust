"""Direct replay of lvmdap.flux_elines_tools on real LVM fibres.

Covers _np_column_names, _gaussian_kinematic_error, momana_spec_wave_corrected, _fit_emission_components_mc,
flux_elines_RSS_EW_tab and flux_elines_RSS_EW_cl (plot=0) of the pinned reference. Spectra are the binned SFrames
in DAP units (x1e16, err = 1/sqrt(ivar)); the "gas" spectrum is the observed flux minus a 101-pixel running median
that also serves as the stellar continuum (flux_ssp), as in the DAP where flux_elines runs on the SSP residual.
Every stochastic call uses an explicit seed or Generator; after each direct call one more normal deviate is drawn
from both generators, so the number of RNG draws consumed is compared as well. Bit for bit, messages exactly.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames

CRVAL, CDELT = 3600.0, 0.5
STRONG = [(3726.03, "[OII]"), (3728.82, "[OII]"), (3970.07, "Hepsilon"), (4101.77, "Hdelta"), (4340.49, "Hgamma"),
          (4685.68, "HeII"), (4861.36, "Hbeta"), (4958.91, "[OIII]"), (5006.84, "[OIII]"), (6300.3, "[OI]"),
          (6548.05, "[NII]"), (6562.85, "Halpha"), (6583.45, "[NII]"), (6678.15, "HeI"), (6716.44, "[SII]"),
          (6730.82, "[SII]"), (7005.67, "[ArV]"), (9068.62, "[SIII]"), (9530.98, "[SIII]")]
BLENDED = {"[OII]", "[NII]", "Halpha", "[SII]"}


def namespace(ref):
    from functools import lru_cache
    src = (Path(ref) / "lvmdap/flux_elines_tools.py").read_text()
    for text in ("_C_KMS = 299792.458", "_SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))",
                 "_NP_LABELS = ('flux', 'vel', 'disp', 'EW', 'e_flux', 'e_vel', 'e_disp', 'e_EW')"):
        assert text in src, text
    g = {"np": np, "fits": fits, "lru_cache": lru_cache, "_C_KMS": 299792.458,
         "_SIGMA_TO_FWHM": 2.0 * np.sqrt(2.0 * np.log(2.0)),
         "_NP_LABELS": ('flux', 'vel', 'disp', 'EW', 'e_flux', 'e_vel', 'e_disp', 'e_EW')}
    from contextvars import ContextVar
    assert "run_random_seed = ContextVar('run_random_seed', default=None)" in (Path(ref) / "lvmdap/random_seed.py").read_text()
    g["run_random_seed"] = ContextVar('run_random_seed', default=None)
    reference(ref, "lvmdap/random_seed.py", {"resolve_random_seed"}, g)
    reference(ref, "lvmdap/flux_elines_tools.py", {"_np_column_names", "_gaussian_kinematic_error",
                                                    "momana_spec_wave_corrected", "_fit_emission_components_mc",
                                                    "flux_elines_RSS_EW_tab", "flux_elines_RSS_EW_cl"}, g)
    return g


def opt(a):
    return [0.0] if a is None else [1.0, *np.asarray(a, float).ravel()]


def text(s):
    b = s.encode()
    return [len(b), *b]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    gen = np.random.default_rng(2212)
    stream, want, texts = [], [], []
    counts = {"momana": 0, "fit": 0, "tab": 0, "kin": 0, "names": 0, "errors": 0}

    def call(fn, record):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with np.errstate(all="ignore"):
                    res = fn()
        except np.linalg.LinAlgError as ex:
            want.append(2.0); texts.append(str(ex)); counts["errors"] += 1; return None
        except ValueError as ex:
            want.append(1.0); texts.append(str(ex)); counts["errors"] += 1; return None
        want.append(0.0); record(res); return res

    inner = {"fit": 0, "fit_mc": 0, "moments": 0}
    fit0, mom0 = g["_fit_emission_components_mc"], g["momana_spec_wave_corrected"]

    def fit_counted(*a, **k):
        inner["fit"] += 1; inner["fit_mc"] += not k.get("_analytic_errors", False)
        return fit0(*a, **k)

    def mom_counted(*a, **k):
        inner["moments"] += 1
        return mom0(*a, **k)

    frs = frames(root)
    data = []
    for name, wave, flux, err, lsf in frs:
        clean = np.where(np.isfinite(flux), flux, 0.0)
        ssp = median_filter(clean, size=(1, 101), mode="nearest")
        gas = flux - ssp
        essp = 0.05 * np.abs(ssp) + 0.01
        data.append((name, gas, err, ssp, essp, lsf, flux))

    # --- _gaussian_kinematic_error and _np_column_names
    for w, f, e in [(1.2, 3.0, 0.5), (1.2, -3.0, 0.5), (1.0, 0.0, 1.0), (1.0, np.nan, 1.0), (1.0, np.inf, 1.0),
                    (np.nan, 2.0, 1.0), (0.7, 1e-300, 1e300)]:
        stream += [5, w, f, e]; want.append(g["_gaussian_kinematic_error"](w, f, e)); counts["kin"] += 1
    for names, waves, strip in [(("Ha", "[NII] ", "  x"), ("6562.85", "6583.45", "1.00"), True),
                                (("Ha", "[NII] ", "  x"), ("6562.85", "6583.45", "1.00"), False), ((), (), True)]:
        stream += [6, float(strip), len(names)]
        for n_, w_ in zip(names, waves):
            stream += text(n_) + text(w_)
        cols = g["_np_column_names"](names, waves, strip)
        want.append(float(len(cols))); texts.extend(cols); counts["names"] += 1

    # --- momana_spec_wave_corrected
    mom_variants = [dict(), dict(_analytic_errors=True), dict(_analytic_errors=True, _flux_error_only=True),
                    dict(subtract_gas_baseline=False), dict(continuum_systematic=0.3, flux_systematic_fraction=0.05,
                    velocity_systematic_kms=3.0, dispersion_systematic_kms=2.0, ssp_continuum_fractional_error=0.02),
                    dict(min_valid_fraction=0.5, reject_masked_core=False, f_width=2.0, baseline_sidebands=(10.0, 40.0)),
                    dict(n_MC=37)]
    for name, gas, err, ssp, essp, lsf, flux in data:
        core = (np.arange(gas.shape[1]) * CDELT + CRVAL > 6555) & (np.arange(gas.shape[1]) * CDELT + CRVAL < 6572)
        score = np.nansum(np.where(np.isfinite(gas[:, core]), gas[:, core], 0), axis=1)
        fibs = list(np.argsort(-score)[:3]) + list(gen.choice(gas.shape[0], 2, replace=False))
        for q, fib in enumerate(fibs):
            bad = ~np.isfinite(flux[fib]) | ~np.isfinite(err[fib])
            if q == 1:
                bad = bad.copy(); bad[::41] = True
            for wl0 in (6562.85, 6583.45, 4861.36, 6716.44, 3726.03, 9530.98):
                vel = float(gen.uniform(-40, 40)); sig = float(np.sqrt(lsf[fib][0] ** 2 + gen.uniform(0, 1.0)))
                for k, var in enumerate(mom_variants):
                    if (k + q) % 3 == 2 and k > 0:
                        continue
                    kw = dict(var)
                    egas = None if (k == 3 and q % 2) else err[fib]
                    fssp = None if k == 6 else ssp[fib]
                    efssp = essp[fib] if k in (0, 4) else None
                    seed = int(gen.integers(0, 2**40)) if k == 4 else int(gen.integers(0, 2**31))
                    stream += [1, gas.shape[1], wl0, vel, sig, CRVAL, CDELT, *gas[fib], *opt(egas), *opt(fssp),
                               *opt(efssp), *bad.astype(float), seed]
                    o = dict(n_MC=200, f_width=1.5, subtract_gas_baseline=True, baseline_sidebands=(30.0, 60.0),
                             min_valid_fraction=0.9, reject_masked_core=True, continuum_systematic=0.0,
                             flux_systematic_fraction=0.0, velocity_systematic_kms=0.0, dispersion_systematic_kms=0.0,
                             ssp_continuum_fractional_error=0.0, _analytic_errors=False, _flux_error_only=False)
                    o.update(kw)
                    stream += [o["n_MC"], o["f_width"], float(o["subtract_gas_baseline"]), *o["baseline_sidebands"],
                               o["min_valid_fraction"], float(o["reject_masked_core"]), o["continuum_systematic"],
                               o["flux_systematic_fraction"], o["velocity_systematic_kms"],
                               o["dispersion_systematic_kms"], o["ssp_continuum_fractional_error"],
                               float(o["_analytic_errors"]), float(o["_flux_error_only"])]
                    rng = np.random.default_rng(seed)
                    call(lambda: g["momana_spec_wave_corrected"](gas[fib], wl0, vel, sig, CRVAL, CDELT,
                                                                 egas_flux__w=egas, flux_ssp__w=fssp,
                                                                 eflux_ssp__w=efssp, bad_pixel_mask=bad,
                                                                 random_state=rng, **{k_: o[k_] for k_ in o}),
                         lambda r: want.extend(r))
                    want.append(rng.normal())
                    counts["momana"] += 1
    # validation errors
    name, gas, err, ssp, essp, lsf, flux = data[0]
    bad = np.zeros(gas.shape[1], bool)
    for wl0, vel, sig, cdelt, kw in [(6562.85, 0.0, -1.0, CDELT, {}), (6562.85, np.nan, 1.0, CDELT, {}),
                                     (6562.85, 0.0, 1.0, -0.5, {}), (6562.85, 0.0, 1.0, CDELT, dict(n_MC=1)),
                                     (6562.85, 0.0, 1.0, CDELT, dict(min_valid_fraction=0.0)),
                                     (6562.85, 0.0, 1.0, CDELT, dict(baseline_sidebands=(40.0, 30.0))),
                                     (6562.85, 0.0, 1.0, CDELT, dict(flux_systematic_fraction=-1.0)),
                                     (6562.85, 0.0, 1.0, CDELT, dict(f_width=np.inf)),
                                     (0.0, 0.0, 1.0, CDELT, {}), (2000.0, 0.0, 1.0, CDELT, {})]:
        o = dict(n_MC=200, f_width=1.5, subtract_gas_baseline=True, baseline_sidebands=(30.0, 60.0),
                 min_valid_fraction=0.9, reject_masked_core=True, continuum_systematic=0.0,
                 flux_systematic_fraction=0.0, velocity_systematic_kms=0.0, dispersion_systematic_kms=0.0,
                 ssp_continuum_fractional_error=0.0, _analytic_errors=False, _flux_error_only=False)
        o.update(kw)
        stream += [1, gas.shape[1], wl0, vel, sig, CRVAL, cdelt, *gas[0], *opt(err[0]), *opt(None), *opt(None),
                   *bad.astype(float), 7]
        stream += [o["n_MC"], o["f_width"], float(o["subtract_gas_baseline"]), *o["baseline_sidebands"],
                   o["min_valid_fraction"], float(o["reject_masked_core"]), o["continuum_systematic"],
                   o["flux_systematic_fraction"], o["velocity_systematic_kms"], o["dispersion_systematic_kms"],
                   o["ssp_continuum_fractional_error"], float(o["_analytic_errors"]), float(o["_flux_error_only"])]
        rng = np.random.default_rng(7)
        call(lambda: g["momana_spec_wave_corrected"](gas[0], wl0, vel, sig, CRVAL, cdelt, egas_flux__w=err[0],
                                                     bad_pixel_mask=bad, random_state=rng, **o),
             lambda r: want.extend(r))
        want.append(rng.normal())
        counts["momana"] += 1

    # --- _fit_emission_components_mc
    groups = [[6548.05, 6562.85, 6583.45], [6716.44, 6730.82], [3726.03, 3728.82], [4861.36], [6562.85], [5006.84]]
    fit_variants = [dict(), dict(fixed_velocity=True), dict(full_refit_mc=True), dict(_analytic_errors=True),
                    dict(velocity_range=20.0, width_range=(0.8, 1.2))]
    wl = CRVAL + CDELT * np.arange(data[0][1].shape[1])
    for name, gas, err, ssp, essp, lsf, flux in data:
        core = (wl > 6555) & (wl < 6572)
        score = np.nansum(np.where(np.isfinite(gas[:, core]), gas[:, core], 0), axis=1)
        fibs = list(np.argsort(-score)[:2]) + list(gen.choice(gas.shape[0], 2, replace=False))
        for q, fib in enumerate(fibs):
            bad = ~np.isfinite(flux[fib]) | ~np.isfinite(err[fib]) | ~(err[fib] > 0)
            for gi, cr in enumerate(groups):
                vel = float(gen.uniform(-30, 30)); sig = float(np.sqrt(lsf[fib][0] ** 2 + gen.uniform(0, 0.8)))
                for k, var in enumerate(fit_variants):
                    if (k + gi + q) % 2 and k not in (0, 2):
                        continue
                    o = dict(velocity_range=60.0, width_range=(0.6, 1.8), full_refit_mc=False, fixed_velocity=False,
                             _analytic_errors=False)
                    o.update(var)
                    nmc = 23 if o["full_refit_mc"] else [200, 50, 1.7][q % 3]
                    fssp = None if (gi + q) % 3 == 0 else ssp[fib]
                    efssp = essp[fib] if (gi + q) % 3 == 1 else None
                    seed = int(gen.integers(0, 2**31))
                    ef = err[fib] if q != 3 else np.full(wl.size, 1.4826 * np.nanmedian(np.abs(gas[fib] - np.nanmedian(gas[fib]))))
                    stream += [2, wl.size, len(cr), *wl, *gas[fib], *ef, *bad.astype(float), *cr, vel, sig, nmc,
                               *opt(fssp), *opt(efssp), seed, o["velocity_range"], *o["width_range"],
                               float(o["full_refit_mc"]), float(o["fixed_velocity"]), float(o["_analytic_errors"])]
                    rng = np.random.default_rng(seed)
                    call(lambda: g["_fit_emission_components_mc"](wl, gas[fib], ef, bad, cr, vel, sig, nmc, ssp=fssp,
                                                                  essp=efssp, rng=rng, **o),
                         lambda r: want.extend(r.ravel()))
                    want.append(rng.normal())
                    counts["fit"] += 1
    # invalid inputs
    for vel, sig in [(0.0, -1.0), (np.nan, 1.0), (0.0, np.inf)]:
        name, gas, err, ssp, essp, lsf, flux = data[0]
        bad = np.zeros(wl.size, bool)
        stream += [2, wl.size, 2, *wl, *gas[0], *err[0], *bad.astype(float), 6716.44, 6730.82, vel, sig, 50.0,
                   *opt(None), *opt(None), 3, 60.0, 0.6, 1.8, 0.0, 0.0, 0.0]
        rng = np.random.default_rng(3)
        call(lambda: g["_fit_emission_components_mc"](wl, gas[0], err[0], bad, [6716.44, 6730.82], vel, sig, 50.0,
                                                      rng=rng), lambda r: want.extend(r.ravel()))
        want.append(rng.normal())
        counts["fit"] += 1

    # --- flux_elines_RSS_EW_tab / _cl
    cat_w0 = np.array([w for w, _ in STRONG], np.float32)  # read_tab_EL: dtype f4
    cat_n0 = [n for _, n in STRONG]
    tab_variants = [dict(), dict(_direct_names=True), dict(_mc_lines=False, _direct_names=True),
                    dict(fixed_velocity=True), dict(noerr=True), dict(mc_mixed=True), dict(noblend=True),
                    dict(cl=True), dict(full_refit_mc=True, n_MC=15), dict(nostrip=True, _direct_names=True),
                    dict(dup=True), dict(dup=True, cl=True), dict(dup=True, mc_mixed=True, _direct_names=True)]
    # dup: repeated rest wavelengths (duplicated catalogue lines with distinct ids), np.argsort tie order (D8)
    for fi, (name, gas, err, ssp, essp, lsf, flux) in enumerate(data):
        fibs = np.sort(gen.choice(gas.shape[0], 6, replace=False))
        for k, var in enumerate(tab_variants):
            if (k + fi) % 2 and k not in (0, 1, 4, 5, 10, 11, 12):
                continue
            var = dict(var)
            cat_n, cat_w = cat_n0, cat_w0
            if var.pop("dup", False):
                d = gen.choice(len(cat_n0), 5, replace=False)
                cat_n = cat_n0 + [cat_n0[j] + "_dup" for j in d] + [cat_n0[d[0]] + "_dup2"]
                cat_w = np.r_[cat_w0, cat_w0[d], cat_w0[d[:1]]].astype(np.float32)
                counts["dup"] = counts.get("dup", 0) + 1
            sub = fibs if k % 2 == 0 else fibs[:3]
            nx = len(sub)
            fl = gas[sub]; er = None if var.pop("noerr", False) else err[sub]
            sp = ssp[sub] if k % 3 != 2 else None
            esp = essp[sub] if k % 3 == 0 else None
            bad = np.zeros(fl.shape, bool); bad[:, ::67] = True
            vel = gen.uniform(-30, 30, nx); sig = np.sqrt(lsf[sub, 0] ** 2 + gen.uniform(0, 0.8, nx))
            if k == 0:
                vel[1] = np.nan
            if k == 6:
                sig[0] = -1.0
            blended = None if var.pop("noblend", False) else np.array([n in BLENDED for n in cat_n])
            mc = np.array([i % 3 != 0 for i in range(len(cat_n))]) if var.pop("mc_mixed", False) else var.pop("_mc_lines", True)
            cl = var.pop("cl", False)
            strip = not var.pop("nostrip", False)
            n_mc = var.pop("n_MC", 60.0)
            seed = int(gen.integers(0, 2**31))
            direct = var.pop("_direct_names", False)
            fixed = var.pop("fixed_velocity", False)
            full = var.pop("full_refit_mc", False)
            assert not var
            tab = {"id": np.array(cat_n), "wl": cat_w}
            if blended is not None:
                tab["blended"] = blended
            mcl = np.broadcast_to(np.asarray(mc, bool), (len(cat_n),))
            stream += [3, nx, fl.shape[1], CRVAL, CDELT, n_mc, len(cat_n), *cat_w.astype(float)]
            for n_ in cat_n:
                stream += text(n_)
            stream += [*fl.ravel(), *opt(None if blended is None else blended.astype(float)), *vel, *sig, *opt(er), *opt(sp),
                       *opt(esp), *bad.astype(float).ravel(), seed, float(full), float(fixed), float(direct),
                       *mcl.astype(float), float(strip), float(cl)]
            hdr = fits.Header(); hdr["CRVAL1"] = CRVAL; hdr["CDELT1"] = CDELT
            kw = dict(eflux__wyx=er, flux_ssp__wyx=sp, eflux_ssp__wyx=esp, bad_pixel_mask=bad, random_state=seed,
                      full_refit_mc=full, fixed_velocity=fixed, _direct_names=direct, _mc_lines=mc)

            def record(res, nx=nx):
                out, meta = res
                want.extend(out.ravel())
                if isinstance(meta, tuple):
                    want.append(float(len(meta))); texts.extend(meta)
                else:
                    cards = [(c.keyword, str(c.value)) for c in meta.cards if c.keyword not in ("CRVAL1", "CDELT1")]
                    want.append(float(len(cards)))
                    for kk, vv in cards:
                        texts.extend([kk, vv])

            g["_fit_emission_components_mc"], g["momana_spec_wave_corrected"] = fit_counted, mom_counted
            fn = g["flux_elines_RSS_EW_cl"] if cl else g["flux_elines_RSS_EW_tab"]
            with fits.conf.set_temp("strip_header_whitespace", strip):
                call(lambda: fn(fl, hdr, n_mc, tab, vel, sig, **kw), record)
            counts["tab"] += 1
            g["_fit_emission_components_mc"], g["momana_spec_wave_corrected"] = fit0, mom0

    payload = np.array(stream, float)
    with native_driver(None, DRIVER) as run:
        raw = run(payload.tobytes())
    nt = int.from_bytes(raw[:8], "little")
    got_texts = raw[8:8 + nt].decode().split("\x00")[:-1] if nt else []
    got = np.frombuffer(raw[8 + nt:], dtype=float)
    want = np.array(want, float)
    if got_texts != texts:
        bad_ = [(i, a, b) for i, (a, b) in enumerate(zip(got_texts, texts)) if a != b][:3]
        print("texts", len(got_texts), len(texts), bad_); sys.exit(1)
    if got.size != want.size or np.any((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))):
        k = min(got.size, want.size)
        b = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
        print("size", got.size, want.size, "mismatches", b.size, b[:5], want[b[:5]], got[b[:5]]); sys.exit(1)
    fin = np.isfinite(want).sum()
    print(f"flux_elines_tools on real LVM fibres: {counts['momana']} momana_spec_wave_corrected, {counts['fit']} "
          f"_fit_emission_components_mc, {counts['tab']} flux_elines_RSS_EW_tab/_cl calls ({counts.get('dup', 0)} with repeated rest wavelengths), {counts['kin']} "
          f"_gaussian_kinematic_error and {counts['names']} _np_column_names cases matched bit-exactly "
          f"({want.size} values, {fin} finite, {len(texts)} texts; RNG draw counts compared after every direct call; "
          f"inside the tab calls: {inner['moments']} moment and {inner['fit']} template/blend fits, {inner['fit_mc']} "
          f"with Monte Carlo errors; {counts['errors']} raised errors)")


DRIVER = r"""
use lvmdap_rs::flux_elines::*; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize;
    let (mut o, mut t) = (Vec::<f64>::new(), String::new());
    let take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    let one = |i: &mut usize| { let s = v[*i]; *i += 1; s };
    let opt = |n: usize, i: &mut usize| -> Option<Vec<f64>> { let f = v[*i]; *i += 1; if f != 0.0 { let s = v[*i..*i + n].to_vec(); *i += n; Some(s) } else { None } };
    let text = |i: &mut usize| -> String { let n = v[*i] as usize; *i += 1; let s: Vec<u8> = v[*i..*i + n].iter().map(|x| *x as u8).collect(); *i += n; String::from_utf8(s).unwrap() };
    let err = |e: FluxElinesError, o: &mut Vec<f64>, t: &mut String| match e {
        FluxElinesError::Value(s) => { o.push(1.0); t.push_str(&s); t.push('\0'); }
        FluxElinesError::LinAlg(s) => { o.push(2.0); t.push_str(&s); t.push('\0'); }
        FluxElinesError::Unsupported(s) => { o.push(3.0); t.push_str(&s); t.push('\0'); }
    };
    while i < v.len() {
        let kind = one(&mut i);
        if kind == 5.0 {
            let p = take(3, &mut i); o.push(gaussian_kinematic_error(p[0], p[1], p[2]));
        } else if kind == 6.0 {
            let strip = one(&mut i) != 0.0; let n = one(&mut i) as usize;
            let (mut ns, mut ws) = (vec![], vec![]);
            for _ in 0..n { ns.push(text(&mut i)); ws.push(text(&mut i)); }
            let c = np_column_names(&ns, &ws, strip);
            o.push(c.len() as f64); for s in c { t.push_str(&s); t.push('\0'); }
        } else if kind == 1.0 {
            let nw = one(&mut i) as usize;
            let h = take(5, &mut i);
            let gas = take(nw, &mut i);
            let eg = opt(nw, &mut i); let fs = opt(nw, &mut i); let es = opt(nw, &mut i);
            let bad: Vec<bool> = take(nw, &mut i).iter().map(|x| *x != 0.0).collect();
            let seed = one(&mut i) as u64;
            let p = take(14, &mut i);
            let mo = MomanaOpts { n_mc: p[0] as i64, f_width: p[1], subtract_gas_baseline: p[2] != 0.0,
                                  baseline_sidebands: (p[3], p[4]), min_valid_fraction: p[5], reject_masked_core: p[6] != 0.0,
                                  continuum_systematic: p[7], flux_systematic_fraction: p[8], velocity_systematic_kms: p[9],
                                  dispersion_systematic_kms: p[10], ssp_continuum_fractional_error: p[11],
                                  analytic_errors: p[12] != 0.0, flux_error_only: p[13] != 0.0 };
            let mut g = default_rng(seed);
            match momana_spec_wave_corrected(&gas, h[0], h[1], h[2], h[3], h[4], eg.as_deref(), fs.as_deref(), es.as_deref(),
                                             Some(&bad), &mo, Some(&mut g)) {
                Ok(r) => { o.push(0.0); o.extend(r); }
                Err(e) => err(e, &mut o, &mut t),
            }
            o.push(g.normal());
        } else if kind == 2.0 {
            let nw = one(&mut i) as usize; let nl = one(&mut i) as usize;
            let wl = take(nw, &mut i); let fl = take(nw, &mut i); let ef = take(nw, &mut i);
            let bad: Vec<bool> = take(nw, &mut i).iter().map(|x| *x != 0.0).collect();
            let cr = take(nl, &mut i); let p = take(3, &mut i);
            let fs = opt(nw, &mut i); let es = opt(nw, &mut i);
            let seed = one(&mut i) as u64; let q = take(6, &mut i);
            let co = ComponentOpts { velocity_range: q[0], width_range: (q[1], q[2]), full_refit_mc: q[3] != 0.0,
                                     fixed_velocity: q[4] != 0.0, analytic_errors: q[5] != 0.0 };
            let mut g = default_rng(seed);
            match fit_emission_components_mc(&wl, &fl, &ef, &bad, &cr, p[0], p[1], p[2], fs.as_deref(), es.as_deref(), Some(&mut g), &co) {
                Ok(r) => { o.push(0.0); o.extend(r); }
                Err(e) => err(e, &mut o, &mut t),
            }
            o.push(g.normal());
        } else {
            let nx = one(&mut i) as usize; let nw = one(&mut i) as usize;
            let h = take(3, &mut i); let ne = one(&mut i) as usize;
            let waves = take(ne, &mut i);
            let names: Vec<String> = (0..ne).map(|_| text(&mut i)).collect();
            let flux = take(nx * nw, &mut i);
            let bl: Option<Vec<bool>> = opt(ne, &mut i).map(|b| b.iter().map(|x| *x != 0.0).collect());
            let vel = take(nx, &mut i); let sig = take(nx, &mut i);
            let er = opt(nx * nw, &mut i); let sp = opt(nx * nw, &mut i); let esp = opt(nx * nw, &mut i);
            let bad: Vec<bool> = take(nx * nw, &mut i).iter().map(|x| *x != 0.0).collect();
            let seed = one(&mut i) as u64; let p = take(3, &mut i);
            let mc: Vec<bool> = take(ne, &mut i).iter().map(|x| *x != 0.0).collect();
            let strip = one(&mut i) != 0.0; let cl = one(&mut i) != 0.0;
            let to = TabOpts { random_state: Some(seed), full_refit_mc: p[0] != 0.0, fixed_velocity: p[1] != 0.0,
                               direct_names: p[2] != 0.0, mc_lines: mc, strip_header_whitespace: strip, ..Default::default() };
            let r = if cl { flux_elines_rss_ew_cl(&flux, nx, nw, h[0], h[1], h[2], &waves, &names, bl.as_deref(), &vel, &sig,
                                                  er.as_deref(), sp.as_deref(), esp.as_deref(), Some(&bad), 0, &to) }
                    else { flux_elines_rss_ew_tab(&flux, nx, nw, h[0], h[1], h[2], &waves, &names, bl.as_deref(), &vel, &sig,
                                                  er.as_deref(), sp.as_deref(), esp.as_deref(), Some(&bad), &to) };
            match r {
                Ok((out, meta)) => {
                    o.push(0.0); o.extend(out);
                    match meta {
                        NpMetadata::Names(c) => { o.push(c.len() as f64); for s in c { t.push_str(&s); t.push('\0'); } }
                        NpMetadata::Cards(c) => { o.push(c.len() as f64); for (k, vv) in c { t.push_str(&k); t.push('\0'); t.push_str(&vv); t.push('\0'); } }
                    }
                }
                Err(e) => err(e, &mut o, &mut t),
            }
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
