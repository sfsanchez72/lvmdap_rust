"""Direct replay of the legacy non-parametric line moments on real LVM fibres.

pyFIT3D.common.tools.momana_spec_wave / momana_spec_wave_250427 / flux_elines_cube_EW and
flux_elines_tools.flux_elines_RSS_EW / flux_elines_RSS_EW_tab_250427 / flux_elines_RSS_EW_cl_250427 of the pinned
reference. Spectra: binned SFrames in DAP units; the gas spectrum is flux minus a 101-pixel running median (also used
as the stellar continuum). The legacy routines draw from the global np.random stream: it is seeded before every call
and one more random_sample() is compared afterwards (draw count). In-place modifications of the input arrays,
output shapes, header cards and error messages are compared as well. Bit for bit.
"""
import contextlib
import io
import sys
import tempfile
import warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import namespace as fe_namespace, STRONG

CRVAL, CDELT = 3600.0, 0.5


def namespace(ref):
    g = fe_namespace(ref)
    const = (Path(ref) / "lvmdap/pyFIT3D/common/constants.py").read_text()
    assert "__c__ = 299792.458" in const and "__sigma_to_FWHM__ = 2*(2*np.log(2))**0.5" in const
    g["__c__"], g["__sigma_to_FWHM__"] = 299792.458, 2 * (2 * np.log(2)) ** 0.5
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"std_m"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"momana_spec_wave", "momana_spec_wave_250427",
                                                      "flux_elines_cube_EW"}, g)
    reference(ref, "lvmdap/flux_elines_tools.py", {"flux_elines_RSS_EW", "flux_elines_RSS_EW_tab_250427",
                                                    "flux_elines_RSS_EW_cl_250427"}, g)
    return g


def opt(a):
    return [0.0] if a is None else [1.0, *np.asarray(a, float).ravel()]


def text(s):
    b = s.encode()
    return [len(b), *b]


def axis(h, n):
    return [*opt(h.get(f"CRPIX{n}")), *opt(h.get(f"CRVAL{n}")), *opt(h.get(f"CDELT{n}"))]


def cards(h, skip=("CRPIX1", "CRVAL1", "CDELT1", "CRPIX3", "CRVAL3", "CDELT3")):
    # raw assigned values (the Card.value getter right-strips strings under strip_header_whitespace)
    with fits.conf.set_temp("strip_header_whitespace", False):
        return [(c.keyword, str(c.value)) for c in h.cards if c.keyword not in skip]


def strong_table():
    t = Table(names=("id", "wl"), dtype=("U64", "f4"))
    for w, n in STRONG:
        t.add_row((n, w))
    return t


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    gen = np.random.default_rng(2212)
    stream, want, texts = [], [], []
    counts = {"momana": 0, "momana_250427": 0, "tab250427": 0, "cl250427": 0, "rss_ew": 0, "cube": 0, "errors": 0}

    def call(fn, record):
        try:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("ignore")
                with np.errstate(all="ignore"):
                    res = fn()
        except Exception as ex:  # noqa: BLE001 - the error class and message are compared
            code = {"ValueError": 1, "OverflowError": 2, "IndexError": 3, "TypeError": 4, "KeyError": 5,
                    "NameError": 6, "FileNotFoundError": 7}[type(ex).__name__]
            want.append(float(code)); texts.append(ex.args[0] if code == 5 else str(ex)); counts["errors"] += 1
            return None
        want.append(0.0); record(res); return res

    data = []
    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        ssp = median_filter(clean, size=(1, 101), mode="nearest")
        data.append((name, flux - ssp, err, ssp, lsf))
    nw = data[0][1].shape[1]
    wl = CRVAL + CDELT * np.arange(nw)

    # constants and str(np.float32)
    f32 = [6562.85, 9600.0, 1e-5, 3726.03, 1e16, 0.0, 123456.7, 0.0001, 0.00010001, 9.99e15, -2.5e-7, 999999.9, 1e6, 9999999.0, -654321.0, 16777216.0]
    stream += [6, len(f32), *f32]
    texts.extend(str(np.float32(x)) for x in f32)
    want.append(g["__sigma_to_FWHM__"])

    # --- momana_spec_wave / _250427 direct
    for name, gas, err, ssp, lsf in data:
        core = (wl > 6555) & (wl < 6572)
        score = np.nansum(np.where(np.isfinite(gas[:, core]), gas[:, core], 0), axis=1)
        fibs = list(np.argsort(-score)[:2]) + list(gen.choice(gas.shape[0], 2, replace=False))
        med = np.nanmedian(err)
        for q, fib in enumerate(fibs):
            gz = np.where(np.isnan(gas[fib]), 0.0, gas[fib]) if q != 3 else gas[fib]
            ez = np.where(np.isfinite(err[fib]), np.clip(err[fib], -5 * med, 5 * med), 5 * med)
            for wl0 in (6562.85, 6583.45, 4861.36, 3610.0, 9790.0, 6716.44):
                for k in range(6):
                    variant = (k + q) % 2
                    vel = float(gen.uniform(-40, 40)); sig = float(gen.uniform(0.9, 2.6))
                    nmc = [10, 2, 1, 30, 0, 10][k]
                    eg = None if k == 2 else ez
                    sp = None if k == 3 else ssp[fib]
                    swe = [0.8, 0.8, 0.0, -1.0, 0.8, 0.8][k]
                    fw = [1.5, 2.0, 1.5, 1.5, 1.5, 2.5][k]
                    seed = int(gen.integers(0, 2**32))
                    stream += [1, variant, nw, *gz, wl0, vel, sig, CRVAL, CDELT, nmc, *opt(eg), *opt(sp), swe, fw, seed]
                    np.random.seed(seed)
                    if variant:
                        call(lambda: g["momana_spec_wave_250427"](gz, wl0, vel, sig, CRVAL, CDELT, n_MC=nmc,
                                                                  egas_flux__w=eg, flux_ssp__w=sp, f_width=fw),
                             lambda r: want.extend(float(x) for x in r))
                        counts["momana_250427"] += 1
                    else:
                        call(lambda: g["momana_spec_wave"](gz, wl0, vel, sig, CRVAL, CDELT, n_MC=nmc, egas_flux__w=eg,
                                                           flux_ssp__w=sp, sigma_we=swe, f_width=fw),
                             lambda r: want.extend(float(x) for x in r))
                        counts["momana"] += 1
                    want.append(np.random.random_sample())
    # error paths
    gz = np.where(np.isnan(data[0][1][0]), 0.0, data[0][1][0])
    for variant, wl0, vel, sig, nmc in [(0, 6562.85, np.nan, 1.0, 5), (1, 6562.85, 0.0, -3.0, 5), (0, np.inf, 0.0, 1.0, 5),
                                        (0, 6562.85, 0.0, 1.0, -1), (1, 6562.85, 0.0, np.nan, 3)]:
        seed = 11
        stream += [1, variant, nw, *gz, wl0, vel, sig, CRVAL, CDELT, nmc, *opt(None), *opt(None), 0.8, 1.5, seed]
        np.random.seed(seed)
        fn = g["momana_spec_wave_250427"] if variant else g["momana_spec_wave"]
        call(lambda: fn(gz, wl0, vel, sig, CRVAL, CDELT, n_MC=nmc), lambda r: want.extend(float(x) for x in r))
        want.append(np.random.random_sample())
        counts["momana_250427" if variant else "momana"] += 1

    tab = strong_table()
    cat_w = np.asarray(tab["wl"], float)
    cat_n = [str(x) for x in tab["id"]]

    def enc_cat():
        s = [len(cat_n), *cat_w]
        for n_ in cat_n:
            s += text(n_)
        return s

    # --- flux_elines_RSS_EW_tab_250427
    for fi, (name, gas, err, ssp, lsf) in enumerate(data):
        fibs = np.sort(gen.choice(gas.shape[0], 5, replace=False))
        for k in range(6):
            fl, er, sp = gas[fibs].copy(), err[fibs].copy(), ssp[fibs].copy()
            sp[:, ::97] = np.nan
            nx = len(fibs)
            vel = gen.uniform(-30, 30, nx); sig = gen.uniform(0.9, 2.2, nx)
            if k == 1:
                vel, sig = float(vel[0]), float(sig[0])
            if k == 2:
                vel, sig = vel[:3], sig[:3]
            if k == 5:
                vel = np.r_[vel, 5.0]; sig = np.r_[sig, 1.3]
            if k == 0:
                vel[1] = np.nan; sig[2] = -1.0
            er_in = None if k == 3 else er
            sp_in = None if k == 4 else sp
            vb = np.full(nx, vel) if np.ndim(vel) == 0 else vel
            sb = np.full(len(vb), sig) if np.ndim(sig) == 0 else sig
            hdr = fits.Header(); hdr["CRPIX1"] = 1; hdr["CRVAL1"] = CRVAL; hdr["CDELT1"] = CDELT
            if k == 3 and fi == 1:
                del hdr["CRPIX1"]
            seed = int(gen.integers(0, 2**32))
            nmc = 8
            stream += [2, nx, nw, *axis(hdr, 1), nmc, *enc_cat(), *fl.ravel(), len(vb), *vb, *sb, *opt(er_in),
                       *opt(sp_in), 60.0, seed]
            np.random.seed(seed)

            def record(res, fl=fl, er_in=er_in, sp_in=sp_in):
                out, h = res
                want.extend([float(out.shape[1]), *out.ravel()])
                cs = cards(h); want.append(float(len(cs)))
                for a, b in cs:
                    texts.extend([a, b])

            call(lambda: g["flux_elines_RSS_EW_tab_250427"](fl, hdr, nmc, tab, vel, sig, eflux__wyx=er_in,
                                                            flux_ssp__wyx=sp_in), record)
            want.extend(fl.ravel())
            if er_in is not None:
                want.extend(er_in.ravel())
            if sp_in is not None:
                want.extend(sp_in.ravel())
            want.append(np.random.random_sample())
            counts["tab250427"] += 1

    # --- flux_elines_RSS_EW_cl_250427 (run-seeded new tab)
    for fi, (name, gas, err, ssp, lsf) in enumerate(data):
        fibs = np.sort(gen.choice(gas.shape[0], 4, replace=False))
        for k in range(3):
            fl, er, sp = gas[fibs], err[fibs], ssp[fibs]
            nx = len(fibs)
            vel = gen.uniform(-30, 30, nx); sig = np.sqrt(lsf[fibs, 0] ** 2 + gen.uniform(0, 0.8, nx))
            hdr = fits.Header(); hdr["CRPIX1"] = 1; hdr["CRVAL1"] = CRVAL; hdr["CDELT1"] = CDELT
            if k == 2 and fi == 0:
                del hdr["CRPIX1"]
            if k == 2 and fi == 1:
                fl = fl[:0]; er = er[:0]; sp = sp[:0]; nx = 0; vel = vel[:0]; sig = sig[:0]
            base = int(gen.integers(0, 2**32))
            stream += [3, nx, nw, *axis(hdr, 1), 40.0, *enc_cat(), *fl.ravel(), *vel, *sig,
                       *opt(er if k != 1 else None), *opt(sp), base]
            token = g["run_random_seed"].set((base, 0))

            def record(res):
                out, h = res
                want.extend(out.ravel())
                cs = cards(h); want.append(float(len(cs)))
                for a, b in cs:
                    texts.extend([a, b])
            try:
                call(lambda: g["flux_elines_RSS_EW_cl_250427"](fl, hdr, 40.0, tab, vel, sig,
                                                               eflux__wyx=(er if k != 1 else None), flux_ssp__wyx=sp),
                     record)
            finally:
                g["run_random_seed"].reset(token)
            counts["cl250427"] += 1

    with tempfile.TemporaryDirectory() as tmp:
        cat_out = Path(tmp) / "out_of_range.txt"; cat_out.write_text("# comment\n1000.0 X\n20000 Y\n\n5000\n")
        cat_in = Path(tmp) / "in_range.txt"; cat_in.write_text("#x\n1000 X\r\n6562.85 Halpha\n")
        cat_bad = Path(tmp) / "bad.txt"; cat_bad.write_text("abc Halpha\n")
        cat_cube = Path(tmp) / "cube.txt"
        cat_cube.write_text("#  wl  id\n" + "".join(f"{w} {n}\n" for w, n in STRONG[9:16]) + "\n7000\n9600.0 [SIII]\n")
        # --- flux_elines_RSS_EW
        for fi, (name, gas, err, ssp, lsf) in enumerate(data):
            fibs = np.sort(gen.choice(gas.shape[0], 3, replace=False))
            for path in (cat_out, cat_in, cat_bad, Path(tmp) / "missing.txt"):
                fl, er, sp = gas[fibs].copy(), err[fibs].copy(), ssp[fibs].copy()
                sp[:, ::89] = np.nan
                nx = len(fibs)
                vel = gen.uniform(-30, 30, nx) if fi % 2 else float(gen.uniform(-30, 30))
                sig = gen.uniform(0.9, 2.2, nx) if fi % 2 else 1.5
                vb = np.full(nx, vel) if np.ndim(vel) == 0 else vel
                sb = np.full(len(vb), sig) if np.ndim(sig) == 0 else sig
                er_in = None if fi == 2 else er
                sp_in = None if fi == 3 else sp
                hdr = fits.Header(); hdr["CRPIX1"] = 1; hdr["CRVAL1"] = CRVAL; hdr["CDELT1"] = CDELT
                stream += [4, nx, nw, *axis(hdr, 1), *text(str(path)), *fl.ravel(), len(vb), *vb, *sb,
                           *opt(er_in), *opt(sp_in)]

                def record(res):
                    out, h = res
                    want.extend([float(out.shape[0]), float(out.shape[1]), float(len(cards(h)))])

                call(lambda: g["flux_elines_RSS_EW"](fl, hdr, 5, str(path), vel, sig, eflux__wyx=er_in,
                                                     flux_ssp__wyx=sp_in), record)
                want.extend(fl.ravel())
                if er_in is not None:
                    want.extend(er_in.ravel())
                if sp_in is not None:
                    want.extend(sp_in.ravel())
                counts["rss_ew"] += 1
        # --- flux_elines_cube_EW
        for fi, (name, gas, err, ssp, lsf) in enumerate(data):
            fibs = gen.choice(gas.shape[0], 12, replace=False)
            for k in range(3):
                ny, nx = 3, 4
                cube = gas[fibs].T.reshape(nw, ny, nx).copy()
                ecube = err[fibs].T.reshape(nw, ny, nx).copy()
                scube = ssp[fibs].T.reshape(nw, ny, nx).copy()
                scube[::113] = np.nan
                ny1, nx1 = (2, 3) if k == 1 else (ny, nx)
                vel = gen.uniform(-30, 30, (ny1, nx1))
                sig = float(gen.uniform(0.9, 2.0)) if k == 0 else gen.uniform(0.9, 2.0, (ny1, nx1))
                sb = np.full((ny1, nx1), sig) if np.ndim(sig) == 0 else sig
                e_in = None if (k == 2 and fi % 2) else ecube
                hdr = fits.Header(); hdr["CRPIX3"] = 1; hdr["CRVAL3"] = CRVAL; hdr["CDELT3"] = CDELT
                if k == 2 and fi == 2:
                    del hdr["CRVAL3"]
                seed = int(gen.integers(0, 2**32))
                stream += [5, nw, ny, nx, *axis(hdr, 3), 5, *text(str(cat_cube)), *cube.ravel(), ny1, nx1, *vel.ravel(),
                           *sb.ravel(), *opt(e_in), *opt(scube), seed]
                np.random.seed(seed)

                def record(res):
                    out, h = res
                    want.extend([float(out.shape[1]), float(out.shape[2]), *out.ravel()])
                    cs = cards(h); want.append(float(len(cs)))
                    for a, b in cs:
                        texts.extend([a, b])

                call(lambda: g["flux_elines_cube_EW"](cube, hdr, 5, str(cat_cube), vel, sig, eflux__wyx=e_in,
                                                      flux_ssp__wyx=scube), record)
                want.extend(cube.ravel())
                if e_in is not None:
                    want.extend(e_in.ravel())
                want.extend(scube.ravel())
                want.append(np.random.random_sample())
                counts["cube"] += 1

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
    print(f"legacy line moments on real LVM fibres: {counts['momana']} momana_spec_wave, {counts['momana_250427']} "
          f"momana_spec_wave_250427, {counts['tab250427']} flux_elines_RSS_EW_tab_250427, {counts['cl250427']} "
          f"flux_elines_RSS_EW_cl_250427, {counts['rss_ew']} flux_elines_RSS_EW and {counts['cube']} flux_elines_cube_EW "
          f"calls matched bit-exactly ({want.size} values incl. in-place input modifications, {np.isfinite(want).sum()} "
          f"finite, {len(texts)} texts, {counts['errors']} raised errors; legacy RNG draw counts compared)")


DRIVER = r"""
use lvmdap_rs::flux_elines_legacy::*; use lvmdap_rs::flux_elines::NpMetadata; use lvmdap_rs::rng::LegacyRandomState;
use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize;
    let (mut o, mut t) = (Vec::<f64>::new(), String::new());
    let take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    let one = |i: &mut usize| { let s = v[*i]; *i += 1; s };
    let opt = |n: usize, i: &mut usize| -> Option<Vec<f64>> { let f = v[*i]; *i += 1; if f != 0.0 { let s = v[*i..*i + n].to_vec(); *i += n; Some(s) } else { None } };
    let opt1 = |i: &mut usize| -> Option<f64> { let f = v[*i]; *i += 1; if f != 0.0 { let s = v[*i]; *i += 1; Some(s) } else { None } };
    let text = |i: &mut usize| -> String { let n = v[*i] as usize; *i += 1; let s: Vec<u8> = v[*i..*i + n].iter().map(|x| *x as u8).collect(); *i += n; String::from_utf8(s).unwrap() };
    let err = |e: LegacyError, o: &mut Vec<f64>, t: &mut String| {
        let (c, s) = match e {
            LegacyError::Value(s) => (1.0, s), LegacyError::Overflow(s) => (2.0, s), LegacyError::Index(s) => (3.0, s),
            LegacyError::Type(s) => (4.0, s), LegacyError::Key(s) => (5.0, s), LegacyError::Name(s) => (6.0, s),
            LegacyError::FileNotFound(s) => (7.0, s), LegacyError::Unsupported(s) => (9.0, s),
        };
        o.push(c); t.push_str(&s); t.push('\0');
    };
    let cards_out = |c: &[(String, String)], o: &mut Vec<f64>, t: &mut String| {
        o.push(c.len() as f64); for (k, vv) in c { t.push_str(k); t.push('\0'); t.push_str(vv); t.push('\0'); }
    };
    while i < v.len() {
        let kind = one(&mut i);
        if kind == 6.0 {
            let n = one(&mut i) as usize;
            for x in take(n, &mut i) { t.push_str(&py_str_f32(x as f32)); t.push('\0'); }
            o.push(sigma_to_fwhm());
        } else if kind == 1.0 {
            let variant = one(&mut i); let nw = one(&mut i) as usize;
            let gas = take(nw, &mut i); let p = take(6, &mut i);
            let eg = opt(nw, &mut i); let sp = opt(nw, &mut i);
            let q = take(3, &mut i);
            let mut rng = LegacyRandomState::new(q[2] as u32);
            let r = if variant != 0.0 { momana_spec_wave_250427(&gas, p[0], p[1], p[2], p[3], p[4], p[5] as i64, eg.as_deref(), sp.as_deref(), q[1], &mut rng) }
                    else { momana_spec_wave(&gas, p[0], p[1], p[2], p[3], p[4], p[5] as i64, eg.as_deref(), sp.as_deref(), q[0], q[1], &mut rng) };
            match r { Ok(r) => { o.push(0.0); o.extend(r); } Err(e) => err(e, &mut o, &mut t) }
            o.push(rng.random_sample());
        } else if kind == 2.0 {
            let nx = one(&mut i) as usize; let nw = one(&mut i) as usize;
            let ax = Axis { crpix: opt1(&mut i), crval: opt1(&mut i), cdelt: opt1(&mut i) };
            let nmc = one(&mut i) as i64;
            let ne = one(&mut i) as usize; let waves = take(ne, &mut i);
            let names: Vec<String> = (0..ne).map(|_| text(&mut i)).collect();
            let mut fl = take(nx * nw, &mut i);
            let nv = one(&mut i) as usize; let vel = take(nv, &mut i); let sig = take(nv, &mut i);
            let mut er = opt(nx * nw, &mut i); let mut sp = opt(nx * nw, &mut i);
            let w_range = one(&mut i); let seed = one(&mut i) as u32;
            let mut rng = LegacyRandomState::new(seed);
            match flux_elines_rss_ew_tab_250427(&mut fl, nx, nw, ax, nmc, &waves, true, &names, &vel, &sig, er.as_deref_mut(), sp.as_deref_mut(), w_range, 0, &mut rng) {
                Ok((out, nxo, c)) => { o.push(0.0); o.push(nxo as f64); o.extend(out); cards_out(&c, &mut o, &mut t); }
                Err(e) => err(e, &mut o, &mut t),
            }
            o.extend(&fl); if let Some(e) = &er { o.extend(e); } if let Some(s) = &sp { o.extend(s); }
            o.push(rng.random_sample());
        } else if kind == 3.0 {
            let nx = one(&mut i) as usize; let nw = one(&mut i) as usize;
            let ax = Axis { crpix: opt1(&mut i), crval: opt1(&mut i), cdelt: opt1(&mut i) };
            let nmc = one(&mut i);
            let ne = one(&mut i) as usize; let waves = take(ne, &mut i);
            let names: Vec<String> = (0..ne).map(|_| text(&mut i)).collect();
            let fl = take(nx * nw, &mut i); let vel = take(nx, &mut i); let sig = take(nx, &mut i);
            let er = opt(nx * nw, &mut i); let sp = opt(nx * nw, &mut i);
            let base = one(&mut i) as u64;
            match flux_elines_rss_ew_cl_250427(&fl, nx, nw, ax, nmc, &waves, &names, None, &vel, &sig, er.as_deref(), sp.as_deref(), 0, Some(base)) {
                Ok((out, meta)) => {
                    o.push(0.0); o.extend(out);
                    match meta {
                        NpMetadata::Cards(c) => cards_out(&c, &mut o, &mut t),
                        NpMetadata::Names(_) => unreachable!(),
                    }
                }
                Err(e) => err(e, &mut o, &mut t),
            }
        } else if kind == 4.0 {
            let nx = one(&mut i) as usize; let nw = one(&mut i) as usize;
            let ax = Axis { crpix: opt1(&mut i), crval: opt1(&mut i), cdelt: opt1(&mut i) };
            let path = text(&mut i);
            let mut fl = take(nx * nw, &mut i);
            let nv = one(&mut i) as usize; let vel = take(nv, &mut i); let sig = take(nv, &mut i);
            let mut er = opt(nx * nw, &mut i); let mut sp = opt(nx * nw, &mut i);
            match flux_elines_rss_ew(&mut fl, nx, nw, ax, &path, &vel, &sig, er.as_deref_mut(), sp.as_deref_mut()) {
                Ok((out, nxo)) => { o.push(0.0); o.extend([out.len() as f64 / nxo.max(1) as f64, nxo as f64, 0.0]); }
                Err(e) => err(e, &mut o, &mut t),
            }
            o.extend(&fl); if let Some(e) = &er { o.extend(e); } if let Some(s) = &sp { o.extend(s); }
        } else {
            let nw = one(&mut i) as usize; let ny = one(&mut i) as usize; let nx = one(&mut i) as usize;
            let ax = Axis { crpix: opt1(&mut i), crval: opt1(&mut i), cdelt: opt1(&mut i) };
            let nmc = one(&mut i) as i64; let path = text(&mut i);
            let mut cube = take(nw * ny * nx, &mut i);
            let ny1 = one(&mut i) as usize; let nx1 = one(&mut i) as usize;
            let vel = take(ny1 * nx1, &mut i); let sig = take(ny1 * nx1, &mut i);
            let mut ec = opt(nw * ny * nx, &mut i); let mut sc = opt(nw * ny * nx, &mut i);
            let seed = one(&mut i) as u32;
            let mut rng = LegacyRandomState::new(seed);
            match flux_elines_cube_ew(&mut cube, nw, ny, nx, ax, nmc, &path, &vel, ny1, nx1, &sig, ec.as_deref_mut(), sc.as_deref_mut(), &mut rng) {
                Ok((out, nyo, nxo, c)) => { o.push(0.0); o.push(nyo as f64); o.push(nxo as f64); o.extend(out); cards_out(&c, &mut o, &mut t); }
                Err(e) => err(e, &mut o, &mut t),
            }
            o.extend(&cube); if let Some(e) = &ec { o.extend(e); } if let Some(s) = &sc { o.extend(s); }
            o.push(rng.random_sample());
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
