"""Direct replay of lvmdap.linked_line_fitter (_flux_mapping, fit_linked_lines) against src/linked_lines.rs.

Real data: fibres of the four binned LVM SFrames in the verified handoff tree (FLUX, IVAR -> eflux, the
per-fibre LSF HDU converted from FWHM to sigma; fluxes scaled by 1e16 as load_LVM_rss does, plus one raw-unit
case per frame), the brightest-Halpha fibres plus seeded random ones. Line
clusters are the usual LVM sets (Halpha+[NII] with the 1/3 ratio link, [SII] and [OII] bounded ratios,
Hbeta+[OIII], two-component duplicates as two_component.py/step3_refine.py build them), across background
degrees, fixed/free kinematics, kinematic bounds, bad-pixel masks, small max_nfev, fit_window_velocity, and
every validation error / failure message, and the flux_lower_nsigma path (BVLS lower flux bounds with links and
bounded ratios, fbound flags, conditional covariance; invalid nsigma failures). All outputs (fluxes, errors,
kinematics, models, chi2, dof, success, message, rbound, fbound) are compared bit for bit.
"""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.optimize import least_squares, lsq_linear
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference

FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))
HA = [6548.05, 6562.85, 6583.45]
SII = [6716.44, 6730.82]
OIII = [4861.33, 4958.91, 5006.84]
OII = [3726.03, 3728.82]


def frames(root):
    out = []
    for f in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")):
        with fits.open(f) as h:
            wave = np.asarray(h["WAVE"].data, float)
            # load_LVM_rss(flux_scale=1e16): fluxes and errors in 1e-16 erg/s/cm^2/A
            flux = np.asarray(h["FLUX"].data, float) * 1e16
            ivar = np.asarray(h["IVAR"].data, float)
            lsf = np.asarray(h["LSF"].data, float) / FWHM
        with np.errstate(divide="ignore", invalid="ignore"):
            err = 1.0 / np.sqrt(ivar) * 1e16
        out.append((f.name, wave, flux, err, lsf))
    if not out:
        raise SystemExit(f"FAIL: no lvmSFrame-bin-*.fits under {root}; an empty replay compares nothing")
    return out


def cases(frs, gen):
    """Yield (label, wave, flux, err, lsf, rest, kwargs)."""
    for name, wave, flux, err, lsf in frs:
        core = (wave > 6555) & (wave < 6572)
        with np.errstate(invalid="ignore"):
            score = np.nansum(np.where(np.isfinite(flux[:, core]), flux[:, core], 0), axis=1)
        order = list(np.argsort(-score)[:4]) + list(gen.choice(flux.shape[0], 2, replace=False))
        for q, fib in enumerate(order):
            fl, er, ls = flux[fib], err[fib], lsf[fib]
            v = float(gen.uniform(-40, 40))
            base = dict(initial_velocity=v)
            yield f"{name}:{fib}:ha", wave, fl, er, ls, HA, dict(base, flux_links={0: (2, 1 / 3.0)},
                                                              background_degree=[-1, 0, 1][q % 3])
            yield f"{name}:{fib}:sii", wave, fl, er, ls, SII, dict(base, bounded_ratios={0: (1, 0.4, 1.5)},
                                                                background_degree=1, sigma_kms_bounds=(0.0, 250.0))
            yield f"{name}:{fib}:oiii", wave, fl, er, ls, OIII, dict(base, flux_links={1: (2, 0.335)},
                                                                  velocity_bounds=(v - 300, v + 300))
            yield f"{name}:{fib}:oii", wave, fl, er, ls, OII, dict(base, bounded_ratios={1: (0, 0.35, 1.5)},
                                                                background_degree=0, max_nfev=[150, 4, 2][q % 3])
            two = HA + HA
            labels = [0, 0, 0, 1, 1, 1]
            starts = {0: v, 1: v + 70.0}
            yield f"{name}:{fib}:two", wave, fl, er, ls, two, dict(
                base, velocity_groups=labels, dispersion_groups=labels, flux_links={0: (2, 1 / 3.0), 3: (5, 1 / 3.0)},
                component_velocity_starts=starts, component_velocity_bounds={k: (s - 33, s + 33) for k, s in starts.items()},
                sigma_kms_bounds=(0.0, 180.0), background_degree=-1, fit_window_velocity=v + 10.0)
            if q < 4:
                ns = [1.0, 3.0, 0.5, 2.0][q]
                yield f"{name}:{fib}:ha-lb", wave, fl, er, ls, HA, dict(base, flux_links={0: (2, 1 / 3.0)}, background_degree=1,
                                                                      flux_lower_nsigma=ns)
                yield f"{name}:{fib}:sii-lb", wave, fl, er, ls, SII, dict(base, bounded_ratios={0: (1, 0.4, 1.5)}, background_degree=1,
                                                                        sigma_kms_bounds=(0.0, 250.0), flux_lower_nsigma=ns)
                yield f"{name}:{fib}:oii-lb", wave, fl, er, ls, OII, dict(base, bounded_ratios={1: (0, 0.35, 1.5)}, background_degree=0,
                                                                        flux_lower_nsigma=ns)
                yield f"{name}:{fib}:free-lb", wave, fl, er, ls, HA + SII, dict(base, background_degree=1, flux_lower_nsigma=ns)
                yield f"{name}:{fib}:two-lb", wave, fl, er, ls, two, dict(
                    base, velocity_groups=labels, dispersion_groups=labels, flux_links={0: (2, 1 / 3.0), 3: (5, 1 / 3.0)},
                    component_velocity_starts=starts, component_velocity_bounds={k: (s - 33, s + 33) for k, s in starts.items()},
                    sigma_kms_bounds=(0.0, 180.0), background_degree=1, flux_lower_nsigma=ns)
            if q == 0:
                yield f"{name}:{fib}:lb-neg", wave, fl, er, ls, HA, dict(base, flux_lower_nsigma=-1.0)
                yield f"{name}:{fib}:lb-fixed", wave, fl, er, ls, HA, dict(base, fixed_velocities={0: v}, fixed_sigmas_kms={0: 30.0},
                                                                         background_degree=0, flux_lower_nsigma=1.0)
                yield f"{name}:{fib}:raw", wave, fl / 1e16, er / 1e16, ls, HA, dict(base, flux_links={0: (2, 1 / 3.0)})
                yield f"{name}:{fib}:fixv", wave, fl, er, ls, HA, dict(base, fixed_velocities={0: v},
                                                                      background_degree=-1)
                yield f"{name}:{fib}:fixs", wave, fl, er, ls, HA, dict(
                    base, velocity_groups=[0, 1, 0], dispersion_groups=[0, 0, 1], fixed_sigmas_kms={1: 25.0},
                    fixed_fluxes={0: float(np.nanmax(fl[(wave > 6540) & (wave < 6555)]))})
                yield f"{name}:{fib}:allfix", wave, fl, er, ls, HA, dict(
                    base, fixed_velocities={0: v}, fixed_sigmas_kms={0: 30.0}, background_degree=0)
                bad = np.zeros(wave.size, bool); bad[(wave > 6575) & (wave < 6590)] = True; bad[::37] = True
                yield f"{name}:{fib}:bad", wave, fl, er, ls, HA, dict(base, bad_pixel_mask=bad, background_degree=1)
                # a line whose whole core is masked with a tiny intrinsic width -> zero design column
                bad2 = np.zeros(wave.size, bool); bad2[(wave > 6600 - 45) & (wave < 6600 + 45)] = True
                yield f"{name}:{fib}:zerocol", wave, fl, er, ls, [6562.85, 6600.0], dict(
                    base, bad_pixel_mask=bad2, fixed_sigmas_kms={0: 0.0}, fit_padding=60.0, background_degree=-1)
                yield f"{name}:{fib}:dup", wave, fl, er, ls, [6562.85, 6562.85], dict(base, background_degree=0)
                yield f"{name}:{fib}:covdef", wave, fl, er, ls, HA, dict(
                    base, velocity_groups=[1, 0, 0], fixed_fluxes={0: 0.0}, background_degree=-1)
                yield f"{name}:{fib}:fixedonly", wave, fl, er, ls, HA, dict(
                    base, fixed_fluxes={0: 1.0, 1: 2.0, 2: 3.0}, fixed_velocities={0: v}, fixed_sigmas_kms={0: 40.0},
                    background_degree=-1)
    name, wave, flux, err, lsf = frs[0]
    fl, er, ls = flux[0], err[0], lsf[0]
    b = dict(initial_velocity=0.0)
    errors = [
        ([], b), ([6562.85, -1.0], b), (HA, dict(b, background_degree=2)), (HA, dict(b, fit_padding=0.0)),
        (HA, dict(b, velocity_groups=[0, 0])), (HA, dict(b, fixed_velocities={5: 0.0})),
        (HA, dict(b, fixed_sigmas_kms={0: -1.0})), (HA, dict(b, fixed_velocities={0: np.inf})),
        (HA, dict(b, flux_links={0: (1, 0.5), 1: (0, 2.0)})), (HA, dict(b, flux_links={0: (7, 0.5)})),
        (HA, dict(b, flux_links={0: (1, np.nan)})), (HA, dict(b, flux_links={4: (1, 0.5)})),
        (HA, dict(b, flux_links={0: (1, 0.5)}, fixed_fluxes={0: 1.0})), (HA, dict(b, fixed_fluxes={1: np.inf})),
        (HA, dict(b, bounded_ratios={0: (0, 0.1, 1.0)})), (HA, dict(b, bounded_ratios={0: (2, 1.0, 0.5)})),
        (HA, dict(b, flux_links={0: (2, 0.3)}, bounded_ratios={1: (2, 0.1, 1.0)})),
        (HA, dict(b, initial_sigma_kms=-1.0)), (HA, dict(b, initial_velocity=np.nan)),
        (HA, dict(b, velocity_bounds=(10.0, 10.0))), (HA, dict(b, sigma_kms_bounds=(50.0, 20.0))),
        (HA, dict(b, component_velocity_bounds={0: (9e5, 9.1e5)})),
        (HA, dict(b, bad_pixel_mask=np.ones(wave.size, bool))),
        (HA, dict(b, fit_padding=0.3)),
    ]
    for q, (rest, kw) in enumerate(errors):
        yield f"err{q}", wave, fl, er, ls, rest, kw
    yield "badshape", wave, fl[:-1], er, ls, HA, b
    w2 = wave.copy(); w2[100] = w2[99]
    yield "nonmono", w2, fl, er, ls, HA, b
    yield "maskshape", wave, fl, er, ls, HA, dict(b, bad_pixel_mask=np.zeros(5, bool))


def encode(wave, fl, er, ls, rest, kw):
    s = [len(wave), len(fl), len(er), len(ls), len(rest), *wave, *fl, *er, *ls, *rest, kw.get("initial_velocity"), kw.get("initial_sigma_kms", 30.0)]
    for key in ("velocity_groups", "dispersion_groups"):
        g = kw.get(key)
        s += [0] if g is None else [1, len(g), *g]
    for key in ("fixed_velocities", "fixed_sigmas_kms"):
        d = kw.get(key) or {}
        s += [len(d)] + [x for k, v in d.items() for x in (k, v)]
    for key in ("velocity_bounds", "sigma_kms_bounds"):
        t = kw.get(key)
        s += [0] if t is None else [1, *t]
    d = kw.get("flux_links") or {}
    s += [len(d)] + [x for k, (j, r) in d.items() for x in (k, j, r)]
    d = kw.get("fixed_fluxes") or {}
    s += [len(d)] + [x for k, v in d.items() for x in (k, v)]
    d = kw.get("bounded_ratios") or {}
    s += [len(d)] + [x for k, (j, lo, hi) in d.items() for x in (k, j, lo, hi)]
    s += [kw.get("background_degree", 0), kw.get("fit_padding", 30.0)]
    bad = kw.get("bad_pixel_mask")
    s += [-1] if bad is None else [len(bad), *bad.astype(float)]
    s += [kw.get("max_nfev", 150)]
    t = kw.get("fit_window_velocity")
    s += [0] if t is None else [1, t]
    d = kw.get("component_velocity_starts") or {}
    s += [len(d)] + [x for k, v in d.items() for x in (k, v)]
    d = kw.get("component_velocity_bounds") or {}
    s += [len(d)] + [x for k, (lo, hi) in d.items() for x in (k, lo, hi)]
    t = kw.get("flux_lower_nsigma")
    s += [0] if t is None else [1, t]
    return s


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np, "least_squares": least_squares, "lsq_linear": lsq_linear}
    reference(ref, "lvmdap/flux_lower_bound.py", {"line_limits", "bounded_coefficients", "flags_for_flux",
                                                   "coefficient_covariance"}, g)
    src = (Path(ref) / "lvmdap/linked_line_fitter.py").read_text()
    assert "_C = 299792.458\n" in src and "_ROOT2PI = np.sqrt(2.0 * np.pi)\n" in src
    g["_C"], g["_ROOT2PI"] = 299792.458, np.sqrt(2.0 * np.pi)
    reference(ref, "lvmdap/linked_line_fitter.py", {"_flux_mapping", "fit_linked_lines"}, g)
    gen = np.random.default_rng(2212)
    frs = frames(root)
    stream, want, texts, labels = [], [], [], []
    stats = {"ok": 0, "success": 0, "errors": 0, "messages": {}}
    for label, wave, fl, er, ls, rest, kw in cases(frs, gen):
        stream += encode(wave, fl, er, ls, rest, kw)
        labels.append(label)
        try:
            with np.errstate(all="ignore"):
                r = g["fit_linked_lines"](wave, fl, er, rest, ls, **kw)
        except ValueError as ex:
            want.append(1.0); texts.append(str(ex)); stats["errors"] += 1; continue
        except IndexError as ex:
            want.append(2.0); texts.append(str(ex)); stats["errors"] += 1; continue
        stats["ok"] += 1; stats["success"] += bool(r["success"])
        key = r["message"].split(":")[0][:48]
        stats["messages"][key] = stats["messages"].get(key, 0) + 1
        rb = r.get("rbound")
        want += [0.0, *r["flux"], *r["e_flux"], *r["vel"], *r["e_vel"], *r["disp"], *r["e_disp"], *r["model"],
                 *r["model_full"], float(r["success"]), r["chi2"], r["chi2_red"], r["dof"], r["n_pixels"]]
        want += [-9.0] if rb is None else [float(len(rb)), *rb.astype(float)]
        fb = r.get("fbound")
        want += [-9.0] if fb is None else [float(len(fb)), *np.asarray(fb).astype(float)]
        if fb is not None:
            stats["fbound"] = stats.get("fbound", 0) + 1
            for code in np.unique(fb):
                stats[f"fb{int(code)}"] = stats.get(f"fb{int(code)}", 0) + 1
        texts.append(r["message"])
    # _flux_mapping on its own (direct calls, including errors)
    fm_cases = [(3, {0: (2, 1 / 3.0)}, None), (4, {0: (1, 2.0), 1: (2, 0.5)}, {3: 1.5}), (2, None, {0: 2.0, 1: 3.0}),
                (5, {4: (3, 0.7), 3: (0, 1.3), 1: (0, 2.0)}, {2: 0.25}), (3, {0: (1, 1.0), 1: (0, 1.0)}, None),
                (3, {0: (5, 1.0)}, None), (3, {7: (1, 1.0)}, None), (2, {0: (1, 1.0)}, {0: 1.0}), (1, None, None)]
    fm_stream, fm_want = [], []
    for n, links, fixed in fm_cases:
        fm_stream += [n, len(links or {})] + [x for k, (j, r) in (links or {}).items() for x in (k, j, r)]
        fm_stream += [len(fixed or {})] + [x for k, v in (fixed or {}).items() for x in (k, v)]
        try:
            M, b = g["_flux_mapping"](n, links, fixed)
            fm_want += [0.0, M.shape[1], *M.ravel(), *b]
        except ValueError as ex:
            fm_want.append(1.0); texts.append(str(ex))
        except IndexError as ex:
            fm_want.append(2.0); texts.append(str(ex))
    payload = np.array([len(labels), *stream, len(fm_cases), *fm_stream], float)
    with native_driver(None, DRIVER) as run:
        raw = run(payload.tobytes())
    nt = int.from_bytes(raw[:8], "little")
    got_texts = raw[8:8 + nt].decode().split("\x00")[:-1] if nt else []
    got = np.frombuffer(raw[8 + nt:], dtype=float)
    want = np.array(want + fm_want, float)
    if got_texts != texts:
        for q, (a, b) in enumerate(zip(got_texts, texts)):
            if a != b:
                print("text mismatch", q, repr(a), repr(b))
                for z in range(max(0, q - 3), min(len(texts), q + 25)):
                    print(z, labels[z] if z < len(labels) else "-", "| rust:", got_texts[z] if z < len(got_texts) else None, "| py:", texts[z])
                break
        print(len(got_texts), len(texts)); sys.exit(1)
    if got.size != want.size or (bad := np.flatnonzero((got.view("u8") != want.view("u8"))
                                                       & ~(np.isnan(got) & np.isnan(want)))).size:
        k = min(got.size, want.size)
        b = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
        print("size", got.size, want.size, "mismatches", b.size, "first", b[:3], want[b[:3]], got[b[:3]])
        sys.exit(1)
    print(f"{len(labels)} fit_linked_lines calls on real LVM fibres ({stats['ok']} fits, {stats['success']} successful, "
          f"{stats['errors']} validation errors; bounded: {stats.get('fbound', 0)} fbound results, "
          f"{ {k: v for k, v in stats.items() if k.startswith('fb') and k != 'fbound'} }) + {len(fm_cases)} _flux_mapping cases "
          f"matched bit-exactly ({want.size} values, {len(texts)} messages); messages {stats['messages']}")


DRIVER = r"""
use lvmdap_rs::linked_lines::*; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize;
    let mut take = |k: usize| { let s = v[i..i + k].to_vec(); i += k; s };
    let (mut o, mut t) = (Vec::<f64>::new(), String::new());
    let ncase = take(1)[0] as usize;
    for _ in 0..ncase {
        let h = take(5); let n = h[4] as usize;
        let wave = take(h[0] as usize); let fl = take(h[1] as usize); let er = take(h[2] as usize);
        let ls = take(h[3] as usize); let rest = take(n);
        let iv = take(2);
        let mut op = LinkedOptions::new(iv[0]); op.initial_sigma_kms = iv[1];
        let groups = |take: &mut dyn FnMut(usize) -> Vec<f64>| -> Option<Vec<i64>> {
            if take(1)[0] != 0.0 { let c = take(1)[0] as usize; Some(take(c).iter().map(|x| *x as i64).collect()) } else { None } };
        op.velocity_groups = groups(&mut take); op.dispersion_groups = groups(&mut take);
        let kv = |take: &mut dyn FnMut(usize) -> Vec<f64>| -> Vec<(i64, f64)> {
            let c = take(1)[0] as usize; (0..c).map(|_| { let p = take(2); (p[0] as i64, p[1]) }).collect() };
        op.fixed_velocities = kv(&mut take); op.fixed_sigmas_kms = kv(&mut take);
        let pair = |take: &mut dyn FnMut(usize) -> Vec<f64>| -> Option<(f64, f64)> {
            if take(1)[0] != 0.0 { let p = take(2); Some((p[0], p[1])) } else { None } };
        op.velocity_bounds = pair(&mut take); op.sigma_kms_bounds = pair(&mut take);
        let c = take(1)[0] as usize;
        op.flux_links = (0..c).map(|_| { let p = take(3); (p[0] as i64, (p[1] as i64, p[2])) }).collect();
        op.fixed_fluxes = kv(&mut take);
        let c = take(1)[0] as usize;
        op.bounded_ratios = (0..c).map(|_| { let p = take(4); (p[0] as i64, (p[1] as i64, p[2], p[3])) }).collect();
        let p = take(2); op.background_degree = p[0] as i64; op.fit_padding = p[1];
        let nb = take(1)[0];
        if nb >= 0.0 { op.bad_pixel_mask = Some(take(nb as usize).iter().map(|x| *x != 0.0).collect()); }
        op.max_nfev = take(1)[0] as i64;
        if take(1)[0] != 0.0 { op.fit_window_velocity = Some(take(1)[0]); }
        op.component_velocity_starts = kv(&mut take);
        let c = take(1)[0] as usize;
        op.component_velocity_bounds = (0..c).map(|_| { let p = take(3); (p[0] as i64, (p[1], p[2])) }).collect();
        if take(1)[0] != 0.0 { op.flux_lower_nsigma = Some(take(1)[0]); }
        match fit_linked_lines(&wave, &fl, &er, &rest, &ls, &op) {
            Ok(r) => {
                o.push(0.0);
                for a in [&r.flux, &r.e_flux, &r.vel, &r.e_vel, &r.disp, &r.e_disp, &r.model, &r.model_full] { o.extend(a.iter()); }
                o.extend([r.success as i32 as f64, r.chi2, r.chi2_red, r.dof as f64, r.n_pixels as f64]);
                match &r.rbound { None => o.push(-9.0), Some(rb) => { o.push(rb.len() as f64); o.extend(rb.iter().map(|x| *x as f64)); } }
                match &r.fbound { None => o.push(-9.0), Some(fb) => { o.push(fb.len() as f64); o.extend(fb.iter().map(|x| *x as f64)); } }
                t.push_str(&r.message); t.push('\0');
            }
            Err(LinkedError::Value(s)) => { o.push(1.0); t.push_str(&s); t.push('\0'); }
            Err(LinkedError::Index(s)) => { o.push(2.0); t.push_str(&s); t.push('\0'); }
            Err(LinkedError::Unsupported(s)) => { o.push(3.0); t.push_str(&s); t.push('\0'); }
        }
    }
    let nfm = take(1)[0] as usize;
    for _ in 0..nfm {
        let h = take(2); let (n, nl) = (h[0] as usize, h[1] as usize);
        let links: Vec<(i64, (i64, f64))> = (0..nl).map(|_| { let p = take(3); (p[0] as i64, (p[1] as i64, p[2])) }).collect();
        let nfx = take(1)[0] as usize;
        let fixed: Vec<(i64, f64)> = (0..nfx).map(|_| { let p = take(2); (p[0] as i64, p[1]) }).collect();
        match flux_mapping(n, &links, &fixed) {
            Ok((m, nr, b)) => { o.push(0.0); o.push(nr as f64); o.extend(&m); o.extend(&b); }
            Err(LinkedError::Value(s)) => { o.push(1.0); t.push_str(&s); t.push('\0'); }
            Err(LinkedError::Index(s)) => { o.push(2.0); t.push_str(&s); t.push('\0'); }
            Err(LinkedError::Unsupported(s)) => { o.push(3.0); t.push_str(&s); t.push('\0'); }
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
