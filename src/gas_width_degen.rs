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
//!
//! Table cells follow NumPy assignment: a float into an integer column truncates, and NaN raises ValueError.
use crate::dap_models::{Tab, TabCol};

const C_KMS: f64 = 299792.458;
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

/// `correct_degenerate_best_groups(tab_best, keys, wave, gas, error, bad, lsf, anchor_velocity, sigma_limits,
/// n_resolution, n_width, n_sigma)` → number of replaced groups; `tab` is updated in place. `sigma_limits` is
/// `(sigma_max_kms, sigma_gas)`. Errors are Python `"Class: message"` texts.
#[allow(clippy::too_many_arguments)]
pub fn correct_degenerate_best_groups(tab: &mut Tab, keys: &[String], wave: &[f64], gas: &[Vec<f64>], error: &[Vec<f64>],
                                      bad: &[Vec<bool>], lsf: &[Vec<f64>], anchor_velocity: &[f64],
                                      sigma_limits: (f64, Option<f64>), n_resolution: f64, n_width: f64, n_sigma: f64)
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
            for &g in &group {
                let key = &keys[fitted[g]];
                for field in FIELDS {
                    let column = format!("{field}_{key}_best");
                    if col_idx(tab, &column).is_some() { set_f(tab, &column, i, f64::NAN)?; }
                }
                set_i(tab, &format!("degen_{key}_best"), i, 2)?;
            }
            let key = keys[fitted[carrier]].clone();
            set_f(tab, &format!("flux_{key}_best"), i, crate::recipe_ports::aperture_flux(wave, &gas[i], &bad[i], &window))?;
            set_f(tab, &format!("e_flux_{key}_best"), i, sigma)?;
            set_f(tab, &format!("vel_{key}_best"), i, v)?;
            set_f(tab, &format!("disp_{key}_best"), i, inst[carrier])?;
            set_i(tab, &format!("degen_{key}_best"), i, 1)?;
            replaced += 1;
        }
    }
    Ok(replaced)
}
