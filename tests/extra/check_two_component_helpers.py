"""Direct replay of two_component._linfit, component_bad, keep_preliminary_primary and mw_result.

_linfit is exercised with the call patterns of two_component.linked_clusters / _fit_sequential_secondary on real
LVM fibres (binned SFrames, 1e16 DAP units, per-fibre LSF): the duplicated-Halpha anchor fit with labels [0, 1],
two-component cluster fits with a fixed anchor, residual fits, single-component fits, primary_bounds clipping,
sigma_limits (finite and NaN sigma_gas), an empty line set (np.nanmax error) and flux_lower_nsigma (bounded
amplitudes, fbound flags compared). component_bad runs on real wavelength/LSF grids for float64 and float32 rest wavelengths. Bit for bit.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, lsq_linear
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames, HA

HALPHA = 6562.85


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np, "least_squares": least_squares, "lsq_linear": lsq_linear}
    reference(ref, "lvmdap/flux_lower_bound.py", {"line_limits", "bounded_coefficients", "flags_for_flux",
                                                   "coefficient_covariance"}, g)
    g["_C"], g["_ROOT2PI"] = 299792.458, np.sqrt(2.0 * np.pi)
    reference(ref, "lvmdap/linked_line_fitter.py", {"_flux_mapping", "fit_linked_lines"}, g)
    src = (Path(ref) / "lvmdap/component_scan.py").read_text()
    assert "C_KMS = 299792.458" in src
    g["C_KMS"] = 299792.458
    reference(ref, "lvmdap/gas_width.py", {"gas_sigma_max_observed", "gas_sigma_max_intrinsic_kms"}, g)
    reference(ref, "lvmdap/multicomp_continuum.py", {"line_windows"}, g)
    reference(ref, "lvmdap/two_component.py", {"_linfit", "component_bad", "keep_preliminary_primary", "mw_result"}, g)
    gen = np.random.default_rng(2212)
    frs = frames(root)
    stream, want, texts = [], [], []
    nlin = 0
    for name, wave, flux, err, lsf in frs:
        core = (wave > 6555) & (wave < 6572)
        score = np.nansum(np.where(np.isfinite(flux[:, core]), flux[:, core], 0), axis=1)
        for q, fib in enumerate(list(np.argsort(-score)[:3]) + list(gen.choice(flux.shape[0], 2, replace=False))):
            fl, er, ls = flux[fib], err[fib], lsf[fib]
            bad = np.zeros(wave.size, bool); bad[::53] = True
            v1 = float(gen.uniform(-30, 30)); v2 = v1 + float(gen.uniform(40, 120))
            sl = [(350.0, 15.0), (300.0, np.nan), None][q % 3]
            pb = [(v1 - 20, v1 + 50), None, (v1 - 50, v1 + 5)][q % 3]
            calls = [
                (np.array([HALPHA, HALPHA]), [v1, v2], [0, 1], {}, pb, None, sl),
                (np.array(HA + HA), [v1, v2], [0, 0, 0, 1, 1, 1], {1: (v2, 25.0)}, pb, None, sl),
                (np.array(HA[1:] + HA), [v1, v2], [0, 0, 1, 1, 1], {}, None, None, sl),
                (np.array(HA), [v1], [0, 0, 0], {}, pb, None, (350.0, 15.0)),
                (np.array([6716.44, 6730.82, 6716.44]), [v1, np.nan], [0, 0, 0], {0: (v1, 20.0)}, None, None, sl),
                (np.array(HA[:2]), [v1, v2], [0, 1], {0: (v1, 30.0), 1: (v2, 40.0)}, None, None, None),
                (np.array(HA + HA), [v1, v2], [0, 0, 0, 1, 1, 1], {1: (v2, 25.0)}, pb, [1.0, 3.0, 0.5][q % 3], sl),
                (np.array(HA[1:] + HA), [v1, v2], [0, 0, 1, 1, 1], {}, None, 2.0, sl),
            ]
            for rest, starts, labels, fixed, pbs, nsig, sig in calls:
                stream += enc_linfit(wave, fl, er, bad, ls, rest, starts, labels, fixed, pbs, nsig, sig)
                nlin += 1
                try:
                    with np.errstate(all="ignore"):
                        r = g["_linfit"](wave, fl, er, bad, ls, rest, starts, labels, fixed, primary_bounds=pbs,
                                         flux_lower_nsigma=nsig, sigma_limits=sig)
                except ValueError as ex:
                    want.append(1.0); texts.append(str(ex)); continue
                want += result_values(r); texts.append(r["message"])
    name, wave, flux, err, lsf = frs[0]
    bad = np.zeros(wave.size, bool)
    for rest, nsig, sig in [(np.array([]), None, (350.0, 15.0)), (np.array(HA), 1.0, None)]:
        stream += enc_linfit(wave, flux[0], err[0], bad, lsf[0], rest, [0.0, 50.0], [0] * len(rest), {}, None, nsig, sig)
        nlin += 1
        if nsig is not None:
            with np.errstate(all="ignore"):
                r = g["_linfit"](wave, flux[0], err[0], bad, lsf[0], rest, [0.0, 50.0], [0] * len(rest), {},
                                 flux_lower_nsigma=nsig, sigma_limits=sig)
            want += result_values(r); texts.append(r["message"]); continue
        try:
            with np.errstate(all="ignore"):
                g["_linfit"](wave, flux[0], err[0], bad, lsf[0], rest, [0.0, 50.0], [0] * len(rest), {},
                             flux_lower_nsigma=nsig, sigma_limits=sig)
            raise AssertionError("expected an error")
        except ValueError as ex:
            want.append(1.0); texts.append(str(ex))
    # component_bad on the real grids
    ncb = 0
    for name, wave, flux, err, lsf in frs:
        for fib in gen.choice(lsf.shape[0], 3, replace=False):
            for strong in (np.array([4861.33, 5006.84, 6562.85, 6583.45, 6730.82]), np.array([3726.03, 9068.6, 9600.0]),
                           np.array([4861.33, 6562.85], np.float32), np.array([], float)):
                for v in (float(gen.uniform(-300, 300)), np.nan, 0.0):
                    m = g["component_bad"](wave, lsf[fib], strong, v)
                    stream += [2, len(wave), *wave, *lsf[fib], float(strong.dtype == np.float32), len(strong), *strong, v]
                    want += [*m.astype(float)]
                    ncb += 1
    kp = [(p, a, b) for p in (1.0, np.nan, np.inf, -3.0) for a in (False, True) for b in (False, True)]
    for p, a, b in kp:
        stream += [3, p, float(a), float(b)]
        want.append(float(bool(g["keep_preliminary_primary"](p, a, b))))
    sources = ["gaia", "gaia-mixed", "LMC", "SMC", "MagBridge", "LV", "undetermined", "", "Gaia", "LV "]
    for src_ in sources:
        bts = src_.encode()
        stream += [4, len(bts), *bts]
    payload = np.array([nlin, *stream], float)
    with native_driver(None, DRIVER) as run:
        raw = run(payload.tobytes())
    nt = int.from_bytes(raw[:8], "little")
    got_texts = raw[8:8 + nt].decode().split("\x00")[:-1] if nt else []
    got = np.frombuffer(raw[8 + nt:], dtype=float)
    want = np.array(want + [g["mw_result"](s) for s in sources], float)
    assert got_texts == texts, [(a, b) for a, b in zip(got_texts, texts) if a != b][:3]
    if got.size != want.size or np.any((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))):
        k = min(got.size, want.size)
        b = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
        print("size", got.size, want.size, "mismatches", b.size, b[:3], want[b[:3]], got[b[:3]]); sys.exit(1)
    print(f"{nlin} _linfit calls on real LVM fibres, {ncb} component_bad masks, {len(kp)} keep_preliminary_primary "
          f"and {len(sources)} mw_result cases matched bit-exactly ({want.size} values, {len(texts)} messages)")


def enc_linfit(wave, fl, er, bad, ls, rest, starts, labels, fixed, pb, nsig, sig):
    s = [1, len(wave), len(rest), len(starts), *wave, *fl, *er, *bad.astype(float), *ls, *rest, *starts, *labels]
    s += [len(fixed)] + [x for k, (v, sg) in fixed.items() for x in (k, v, sg)]
    s += [0] if pb is None else [1, *pb]
    s += [0] if nsig is None else [1, nsig]
    s += [0] if sig is None else [1, *sig]
    return s


def result_values(r):
    rb = r.get("rbound")
    out = [0.0, *r["flux"], *r["e_flux"], *r["vel"], *r["e_vel"], *r["disp"], *r["e_disp"], *r["model"],
           *r["model_full"], float(r["success"]), r["chi2"], r["chi2_red"], r["dof"], r["n_pixels"]]
    fb = r.get("fbound")
    return (out + ([-9.0] if rb is None else [float(len(rb)), *rb.astype(float)])
            + ([-9.0] if fb is None else [float(len(fb)), *np.asarray(fb).astype(float)]))


DRIVER = r"""
use lvmdap_rs::linked_lines::*; use lvmdap_rs::two_component::*; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize;
    let (mut o, mut t) = (Vec::<f64>::new(), String::new());
    let nlin = v[0] as usize; i += 1;
    let take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    while i < v.len() {
        let kind = v[i];
        if kind == 1.0 {
            let h = take(4, &mut i); let (nw, n, ns) = (h[1] as usize, h[2] as usize, h[3] as usize);
            let wave = take(nw, &mut i); let fl = take(nw, &mut i); let er = take(nw, &mut i);
            let bad: Vec<bool> = take(nw, &mut i).iter().map(|x| *x != 0.0).collect();
            let ls = take(nw, &mut i); let rest = take(n, &mut i); let starts = take(ns, &mut i);
            let labels: Vec<i64> = take(n, &mut i).iter().map(|x| *x as i64).collect();
            let nf = take(1, &mut i)[0] as usize;
            let fixed: Vec<(i64, (f64, f64))> = (0..nf).map(|_| { let p = take(3, &mut i); (p[0] as i64, (p[1], p[2])) }).collect();
            let pb = if take(1, &mut i)[0] != 0.0 { let p = take(2, &mut i); Some((p[0], p[1])) } else { None };
            let ns_ = if take(1, &mut i)[0] != 0.0 { Some(take(1, &mut i)[0]) } else { None };
            let sl = if take(1, &mut i)[0] != 0.0 { let p = take(2, &mut i); Some((p[0], p[1])) } else { None };
            match linfit(&wave, &fl, &er, &bad, &ls, &rest, &starts, &labels, &fixed, pb, ns_, sl) {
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
        } else if kind == 2.0 {
            let h = take(2, &mut i); let nw = h[1] as usize;
            let wave = take(nw, &mut i); let ls = take(nw, &mut i);
            let p = take(2, &mut i); let (is32, ns) = (p[0] != 0.0, p[1] as usize);
            let strong = take(ns, &mut i); let vel = take(1, &mut i)[0];
            let m = if is32 { component_bad_f32(&wave, &ls, &strong.iter().map(|x| *x as f32).collect::<Vec<_>>(), vel) }
                    else { component_bad(&wave, &ls, &strong, vel) };
            o.extend(m.iter().map(|x| *x as i32 as f64));
        } else if kind == 3.0 {
            let p = take(4, &mut i);
            o.push(keep_preliminary_primary(p[1], p[2] != 0.0, p[3] != 0.0) as i32 as f64);
        } else {
            let h = take(2, &mut i); let nb = h[1] as usize;
            let bytes: Vec<u8> = take(nb, &mut i).iter().map(|x| *x as u8).collect();
            o.push(mw_result(std::str::from_utf8(&bytes).unwrap()) as f64);
        }
    }
    let _ = nlin;
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
