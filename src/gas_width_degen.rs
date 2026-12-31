//! `gas_width.correct_degenerate_best_groups`: the BEST-table correction of degenerate blend groups. It is not
//! called within lvmdap.
//!
//! For each row with a finite anchor velocity and at least two fitted lines:
//! - The observed centres are computed at the anchor velocity, with `np.interp` LSF widths capped at
//!   `gas_sigma_max_observed(centers, inst, *sigma_limits)` (`np.minimum`, NaN propagating).
//! - Each blend group of two or more lines whose `sum(|F|) - |sum(F)|` exceeds `n_sigma` times the aperture error
//!   is replaced. All its fields become NaN and its `degen_*` flags are set to 2.
//! - The line with the largest |flux| then carries the aperture flux and error, the anchor velocity and the
//!   instrumental width, with flag 1.
//! - Python e6ffeb2 and cdb6bfa (Rust 3.2.4): the masked pixels of that line are filled with its Gaussian profile
//!   (`fill_masked_aperture`); flag 3 when more than 1% of the profile was filled; when the brightest line has less
//!   than `min_visible` (0.1) of its profile unmasked there is no measurement: all the lines of the group become NaN,
//!   with flag 4.
//!
//! Table cells follow NumPy assignment: a float into an integer column truncates, and NaN raises ValueError.
use crate::dap_models::{Tab, TabCol};

const C_KMS: f64 = 299792.458;
/// `gas_width.FILL_REL_ERROR = (0.2, 0.1)` (Python cdb6bfa): relative error of the flux filled in the masked pixels
/// of a line, `max(FILL_REL_ERROR[0], FILL_REL_ERROR[1] / visible)`.
pub const FILL_REL_ERROR: (f64, f64) = (0.2, 0.1);
const FIELDS: [&str; 9] = ["flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW", "sigma_kms"];

fn col_idx(t: &Tab, name: &str) -> Option<usize> { t.names.iter().position(|n| n == name) }

/// `np.ma.asarray(col, dtype=float).filled(np.nan)`.
fn as_float(t: &Tab, name: &str) -> Result<Option<Vec<f64>>, String> {
    let Some(k) = col_idx(t, name) else { return Ok(None) };
    let fill = |v: Vec<f64>, m: &Option<Vec<bool>>| match m {
        Some(m) => v.iter().zip(m).map(|(&x, &b)| if b { f64::NAN } else { x }).collect(),
        None => v,
    };
    match &t.cols[k] {
        TabCol::Num(v, m) => Ok(Some(fill(v.clone(), m))),
        TabCol::Int(v, m) => Ok(Some(fill(v.iter().map(|&x| x as f64).collect(), m))),
        TabCol::Text(_) => Err(format!("ValueError: could not convert string to float (column {name})")),
        TabCol::Other => Err(format!("Unsupported: multidimensional column {name}")),
    }
}

/// `tab[name][i] = value` for a float value.
fn set_f(t: &mut Tab, name: &str, i: usize, value: f64) -> Result<(), String> {
    let k = col_idx(t, name).ok_or_else(|| format!("KeyError: '{name}'"))?;
    match &mut t.cols[k] {
        TabCol::Num(d, m) => { d[i] = value; if let Some(m) = m { m[i] = false; } }
        TabCol::Int(d, m) => {
            if !value.is_finite() {
                return Err(if value.is_nan() { "ValueError: cannot convert float NaN to integer".into() }
                           else { "OverflowError: cannot convert float infinity to integer".into() });
            }
            d[i] = value.trunc() as i64;
            if let Some(m) = m { m[i] = false; }
        }
        TabCol::Text(d) => d[i] = crate::npcompat::py_repr_f64(value),
        TabCol::Other => return Err(format!("Unsupported: multidimensional column {name}")),
    }
    Ok(())
}

/// `tab[name][i] = value` for an int value.
fn set_i(t: &mut Tab, name: &str, i: usize, value: i64) -> Result<(), String> {
    let k = col_idx(t, name).ok_or_else(|| format!("KeyError: '{name}'"))?;
    match &mut t.cols[k] {
        TabCol::Num(d, m) => { d[i] = value as f64; if let Some(m) = m { m[i] = false; } }
        TabCol::Int(d, m) => { d[i] = value; if let Some(m) = m { m[i] = false; } }
        TabCol::Text(d) => d[i] = value.to_string(),
        TabCol::Other => return Err(format!("Unsupported: multidimensional column {name}")),
    }
    Ok(())
}

/// Python `float(text)` of the text after the last underscore.
fn rest_of(key: &str) -> Result<f64, String> {
    let tail = key.rsplit('_').next().unwrap_or(key);
    crate::dap_models::py_float(tail).ok_or_else(|| format!("ValueError: could not convert string to float: '{tail}'"))
}

/// `fill_masked_aperture(wave, flux, error, bad, window, center, width, n_width=3.0)` (Python e6ffeb2) ->
/// (flux, error, visible). Masks are `bad | ~isfinite(flux) | ~isfinite(error) | error <= 0`. NumPy order of
/// operations: `np.gradient`, pairwise `np.sum` of the compacted selections, array `**2` as x*x,
/// `lost * profile / norm` as `(lost * profile) / norm`.
#[allow(clippy::too_many_arguments)]
pub fn fill_masked_aperture(wave: &[f64], flux: &[f64], error: &[f64], bad: &[bool], window: &[bool], center: f64, width: f64,
                            n_width: f64) -> (f64, f64, f64) {
    use crate::recipe_ports::{np_gradient, np_pairwise_sum as psum};
    let total = crate::recipe_ports::aperture_flux(wave, flux, bad, window);
    let sigma = crate::local_candidates::aperture_error::aperture_error(wave, error, bad, window);
    let n = wave.len();
    let good: Vec<bool> = (0..n).map(|i| !bad[i] && flux[i].is_finite() && error[i].is_finite() && error[i] > 0.0).collect();
    let near: Vec<bool> = (0..n).map(|i| (wave[i] - center).abs() <= n_width * width).collect();
    let missing: Vec<bool> = (0..n).map(|i| near[i] && window[i] && !good[i]).collect();
    if !missing.iter().any(|&b| b) { return (total, sigma, 1.0); }
    let dl = np_gradient(wave);
    let profile: Vec<f64> = (0..n).map(|i| {
        let t = (wave[i] - center) / width;
        let e = (-0.5 * (t * t)).exp();
        if near[i] { e } else { 0.0 }
    }).collect();
    let fitted: Vec<bool> = (0..n).map(|i| near[i] && good[i]).collect();
    let sel = |m: &[bool], f: &dyn Fn(usize) -> f64| -> Vec<f64> { (0..n).filter(|&i| m[i]).map(f).collect() };
    let visible = psum(&sel(&fitted, &|i| profile[i] * dl[i])) / psum(&sel(&near, &|i| profile[i] * dl[i]));
    let norm = psum(&sel(&fitted, &|i| profile[i] * profile[i]));
    if !(norm > 0.0) { return (total, sigma, visible); }
    let lost = psum(&sel(&missing, &|i| profile[i] * dl[i]));
    let filled = lost * psum(&sel(&fitted, &|i| profile[i] * flux[i])) / norm;
    let weight: Vec<f64> = (0..n).map(|i| {
        let a = if window[i] && good[i] { dl[i] } else { 0.0 };
        let b = if fitted[i] { lost * profile[i] / norm } else { 0.0 };
        a + b
    }).collect();
    let used: Vec<bool> = weight.iter().map(|&w| w != 0.0).collect();
    // Python builtin max(a, b): b only when b > a
    let (r0, r1) = (FILL_REL_ERROR.0, FILL_REL_ERROR.1 / visible);
    let relative = if r1 > r0 { r1 } else { r0 };
    let fe = relative * filled;
    let sigma = (psum(&sel(&used, &|i| { let x = weight[i] * error[i]; x * x })) + fe * fe).sqrt();
    (total + filled, sigma, visible)
}

/// `correct_degenerate_best_groups(tab_best, keys, wave, gas, error, bad, lsf, anchor_velocity, sigma_limits,
/// n_resolution, n_width, n_sigma, min_visible)` → number of replaced groups; `tab` is updated in place. `sigma_limits` is
/// `(sigma_max_kms, sigma_gas)`. Errors are Python `"Class: message"` texts.
#[allow(clippy::too_many_arguments)]
pub fn correct_degenerate_best_groups(tab: &mut Tab, keys: &[String], wave: &[f64], gas: &[Vec<f64>], error: &[Vec<f64>],
                                      bad: &[Vec<bool>], lsf: &[Vec<f64>], anchor_velocity: &[f64],
                                      sigma_limits: (f64, Option<f64>), n_resolution: f64, n_width: f64, n_sigma: f64,
                                      min_visible: f64)
                                      -> Result<i64, String> {
    let keys: Vec<String> = keys.iter().filter(|k| col_idx(tab, &format!("flux_{k}_best")).is_some()).cloned().collect();
    let n = tab.len;
    for key in &keys {
        let name = format!("degen_{key}_best");
        if col_idx(tab, &name).is_none() { tab.set(&name, TabCol::Int(vec![0; n], None)); }
    }
    let rest: Vec<f64> = keys.iter().map(|k| rest_of(k)).collect::<Result<_, _>>()?;
    let mut values: Vec<Vec<Vec<f64>>> = Vec::new(); // field -> key -> row
    for field in ["flux", "vel", "disp"] {
        let mut per = Vec::with_capacity(keys.len());
        for k in &keys {
            per.push(as_float(tab, &format!("{field}_{k}_best"))?.unwrap_or_else(|| vec![f64::NAN; n]));
        }
        values.push(per);
    }
    let (smax, sgas) = sigma_limits;
    let mut replaced = 0i64;
    for i in 0..n {
        let v = *anchor_velocity.get(i).ok_or_else(|| format!("IndexError: index {i} is out of bounds for axis 0 with size {}", anchor_velocity.len()))?;
        if !v.is_finite() { continue; }
        let (fl, ve, di) = (&values[0], &values[1], &values[2]);
        let fitted: Vec<usize> = (0..keys.len()).filter(|&k| fl[k][i].is_finite() && ve[k][i].is_finite() && di[k][i].is_finite() && di[k][i] > 0.0).collect();
        if fitted.len() < 2 { continue; }
        let centers: Vec<f64> = fitted.iter().map(|&k| rest[k] * (1.0 + v / C_KMS)).collect();
        let inst = crate::npcompat::np_interp(&centers, wave, &lsf[i]);
        let widths: Vec<f64> = fitted.iter().zip(&centers).zip(&inst).map(|((&k, &c), &s)| {
            let mut limit = (s * s + (c * smax / C_KMS).powi(2)).sqrt();
            if let Some(g) = sgas.filter(|g| g.is_finite()) { limit = if limit.is_nan() || limit >= g { limit } else { g }; }
            let d = di[k][i];
            if d.is_nan() || limit.is_nan() { f64::NAN } else if limit < d { limit } else { d }
        }).collect();
        let (idx, lengths) = crate::local_candidates::blend_groups::blend_groups(&centers, &inst, n_resolution);
        let mut start = 0usize;
        for &len in &lengths {
            let group: Vec<usize> = idx[start..start + len as usize].iter().map(|&g| g as usize).collect();
            start += len as usize;
            if group.len() < 2 { continue; }
            let fluxes: Vec<f64> = group.iter().map(|&g| fl[fitted[g]][i]).collect();
            let gc: Vec<f64> = group.iter().map(|&g| centers[g]).collect();
            let gw: Vec<f64> = group.iter().map(|&g| widths[g]).collect();
            let window: Vec<bool> = crate::local_candidates::group_window::group_window(wave, &gc, &gw, n_width).iter().map(|&b| b != 0).collect();
            let sigma = crate::local_candidates::aperture_error::aperture_error(wave, &error[i], &bad[i], &window);
            let abs_sum = crate::npcompat::np_sum(&fluxes.iter().map(|f| f.abs()).collect::<Vec<_>>());
            let sum_abs = crate::npcompat::np_sum(&fluxes).abs();
            if !(sigma.is_finite() && abs_sum - sum_abs > n_sigma * sigma) { continue; }
            // np.argmax(np.abs(fluxes)): first maximum (fluxes are finite here)
            let mut best = 0usize;
            for (j, f) in fluxes.iter().enumerate() { if f.abs() > fluxes[best].abs() { best = j; } }
            let carrier = group[best];
            let (flux, sigma, visible) = fill_masked_aperture(wave, &gas[i], &error[i], &bad[i], &window, centers[carrier], inst[carrier], n_width);
            let measured = visible >= min_visible;
            for &g in &group {
                let key = &keys[fitted[g]];
                for field in FIELDS {
                    let column = format!("{field}_{key}_best");
                    if col_idx(tab, &column).is_some() { set_f(tab, &column, i, f64::NAN)?; }
                }
                set_i(tab, &format!("degen_{key}_best"), i, if measured { 2 } else { 4 })?;
            }
            if !measured { continue; }
            let key = keys[fitted[carrier]].clone();
            set_f(tab, &format!("flux_{key}_best"), i, flux)?;
            set_f(tab, &format!("e_flux_{key}_best"), i, sigma)?;
            set_f(tab, &format!("vel_{key}_best"), i, v)?;
            set_f(tab, &format!("disp_{key}_best"), i, inst[carrier])?;
            set_i(tab, &format!("degen_{key}_best"), i, if visible > 0.99 { 1 } else { 3 })?;
            replaced += 1;
        }
    }
    Ok(replaced)
}

#[cfg(test)]
mod masked_core_tests {
    //! tests/test_degenerate_masked_core.py (Python e6ffeb2).
    use super::*;

    const CENTER: f64 = 4861.36;
    const WIDTH: f64 = 0.67;
    const FLUX: f64 = 200.0;
    const KEYS: [&str; 2] = ["HeII_4859.30", "Hbeta_4861.36"];

    /// `np.arange(4800.0, 4920.0, 0.5)`.
    fn wave() -> Vec<f64> { (0..240).map(|i| 4800.0 + 0.5 * i as f64).collect() }

    fn spectrum() -> (Vec<f64>, Vec<f64>) {
        let w = wave();
        let a = FLUX / (WIDTH * (2.0 * std::f64::consts::PI).sqrt());
        (w.iter().map(|&x| { let t = (x - CENTER) / WIDTH; a * (-0.5 * (t * t)).exp() }).collect(), vec![0.5; w.len()])
    }

    /// The `n` pixels closest to the centre (np.argsort of |wave - CENTER|, stable for these distinct distances).
    fn mask(n: usize) -> Vec<bool> {
        let w = wave();
        let mut idx: Vec<usize> = (0..w.len()).collect();
        idx.sort_by(|&a, &b| (w[a] - CENTER).abs().partial_cmp(&(w[b] - CENTER).abs()).unwrap());
        let mut bad = vec![false; w.len()];
        for &i in &idx[..n] { bad[i] = true; }
        bad
    }

    fn window(half: f64) -> Vec<bool> { wave().iter().map(|&x| (x - CENTER).abs() < half).collect() }

    #[test]
    fn no_mask_gives_the_same_aperture() {
        let (gas, error) = spectrum();
        let (w, win, bad) = (wave(), window(4.0), mask(0));
        let got = fill_masked_aperture(&w, &gas, &error, &bad, &win, CENTER, WIDTH, 3.0);
        let ap = crate::recipe_ports::aperture_flux(&w, &gas, &bad, &win);
        let ae = crate::local_candidates::aperture_error::aperture_error(&w, &error, &bad, &win);
        assert_eq!(got, (ap, ae, 1.0));
    }

    #[test]
    fn masked_centre_recovers_the_flux() {
        let (gas, error) = spectrum();
        let (w, win) = (wave(), window(4.0));
        let mut errors = Vec::new();
        let mut visible = 1.0;
        for n in 0..4 {
            let (f, s, v) = fill_masked_aperture(&w, &gas, &error, &mask(n), &win, CENTER, WIDTH, 3.0);
            assert!((f / FLUX - 1.0).abs() <= 0.01, "n={n} flux {f}");
            errors.push(s);
            visible = v;
        }
        assert!(visible < 0.4);
        assert!(errors.windows(2).all(|p| p[1] - p[0] > 0.0));
        assert!(crate::recipe_ports::aperture_flux(&w, &gas, &mask(3), &win) < 0.4 * FLUX);
    }

    #[test]
    fn fully_masked_line() {
        let (gas, error) = spectrum();
        let w = wave();
        let bad: Vec<bool> = w.iter().map(|&x| (x - CENTER).abs() < 3.0).collect();
        assert_eq!(fill_masked_aperture(&w, &gas, &error, &bad, &window(6.0), CENTER, WIDTH, 3.0).2, 0.0);
    }

    fn replaced(n: usize) -> (i64, Tab) {
        let (gas, error) = spectrum();
        let w = wave();
        let mut t = Tab { names: vec![], cols: vec![], len: 1 };
        for (key, flux) in KEYS.iter().zip([-100.0, 290.0]) {
            for (field, value) in [("flux", flux), ("e_flux", 1.0), ("vel", 0.0), ("disp", WIDTH)] {
                t.set(&format!("{field}_{key}_best"), TabCol::Num(vec![value], None));
            }
        }
        let keys: Vec<String> = KEYS.iter().map(|s| s.to_string()).collect();
        let count = correct_degenerate_best_groups(&mut t, &keys, &w, &[gas], &[error], &[mask(n)], &[vec![WIDTH; w.len()]],
                                                   &[0.0], (30.0, Some(0.8)), 3.0, 3.0, 2.0, 0.1).unwrap();
        (count, t)
    }

    fn cell(t: &Tab, name: &str) -> f64 {
        match t.col(name).unwrap() { TabCol::Num(v, _) => v[0], TabCol::Int(v, _) => v[0] as f64, _ => panic!() }
    }

    #[test]
    fn best_table() {
        // Python cdb6bfa: (0, 1, (2, 1), FLUX), (2, 1, (2, 3), FLUX), (3, 1, (2, 3), FLUX), (6, 0, (4, 4), nan)
        for (n, count, flags) in [(0usize, 1i64, (2.0, 1.0)), (2, 1, (2.0, 3.0)), (3, 1, (2.0, 3.0)), (6, 0, (4.0, 4.0))] {
            let (done, t) = replaced(n);
            assert_eq!(done, count, "masked={n}");
            assert_eq!((cell(&t, &format!("degen_{}_best", KEYS[0])), cell(&t, &format!("degen_{}_best", KEYS[1]))), flags, "masked={n}");
            assert!(cell(&t, &format!("flux_{}_best", KEYS[0])).is_nan(), "masked={n}");
            if done > 0 {
                assert!((cell(&t, &format!("flux_{}_best", KEYS[1])) / FLUX - 1.0).abs() <= 0.01, "masked={n}");
            } else {
                assert!(cell(&t, &format!("flux_{}_best", KEYS[1])).is_nan(), "masked={n}");
            }
        }
    }

    #[test]
    fn flag_is_in_the_compact_products() {
        assert!(crate::recipe_ports::compact_measurement("degen_Hbeta_4861.36_best"));
    }

    /// Replay of the Python reference (`degen_mask_ref`, 49 apertures), exported to raw arrays by
    /// analysis/degen_mask_ref_export.py; run with LVMDAP_DEGEN_REF=<dir> cargo test ... -- --ignored.
    #[test]
    #[ignore]
    fn replay_python_reference() {
        let dir = std::env::var("LVMDAP_DEGEN_REF").expect("LVMDAP_DEGEN_REF");
        let rd = |n: &str| -> Vec<f64> {
            std::fs::read(format!("{dir}/{n}.f64")).unwrap().chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let lines = |n: &str| -> Vec<String> { std::fs::read_to_string(format!("{dir}/{n}.txt")).unwrap().lines().map(|s| s.to_string()).collect() };
        let p = rd("params"); // nrow, nw, sigma0, sigma1, n_res, n_width, n_sigma
        let (nrow, nw) = (p[0] as usize, p[1] as usize);
        let wave = rd("wave");
        let rows = |v: Vec<f64>| -> Vec<Vec<f64>> { v.chunks(nw).map(|c| c.to_vec()).collect() };
        let (gas, error, lsf) = (rows(rd("gas")), rows(rd("error")), rows(rd("lsf")));
        let bad: Vec<Vec<bool>> = rd("bad").chunks(nw).map(|c| c.iter().map(|&x| x != 0.0).collect()).collect();
        let anchor = rd("anchor");
        let names = lines("before_names");
        let before = rd("before");
        let mut t = Tab { names: vec![], cols: vec![], len: nrow };
        for (k, n) in names.iter().enumerate() { t.set(n, TabCol::Num(before[k * nrow..(k + 1) * nrow].to_vec(), None)); }
        let keys = lines("keys");
        let n = correct_degenerate_best_groups(&mut t, &keys, &wave, &gas, &error, &bad, &lsf, &anchor, (p[2], Some(p[3])), p[4], p[5], p[6], 0.1).unwrap();
        let mut out = Vec::new();
        let mut onames = String::new();
        for (name, c) in t.names.iter().zip(&t.cols) {
            let v: Vec<f64> = match c { TabCol::Num(v, _) => v.clone(), TabCol::Int(v, _) => v.iter().map(|&x| x as f64).collect(), _ => continue };
            onames.push_str(name); onames.push('\n');
            for x in v { out.extend_from_slice(&x.to_le_bytes()); }
        }
        std::fs::write(format!("{dir}/rust_after.f64"), out).unwrap();
        std::fs::write(format!("{dir}/rust_after_names.txt"), onames).unwrap();
        println!("replaced {n}");
    }
}
