//! `_cmdline/dap_clean_st_mw.py` helpers (see also `clean_st_mw`): `mw_component` (which BEST component is the Milky Way one) and
//! `subtract_line_groups`, which builds the MW emission model from the BEST line groups that pass the aperture S/N
//! test.
use crate::dap_models::{Tab, TabCol};
use crate::pyfits::{Header, Value};

const C_KMS: f64 = 299792.458;

fn col_idx(t: &Tab, name: &str) -> Option<usize> { t.names.iter().position(|n| n == name) }

/// `np.ma.asarray(tab[name], dtype=float).filled(np.nan)`; a missing column is a KeyError.
fn as_float(t: &Tab, name: &str) -> Result<Vec<f64>, String> {
    let k = col_idx(t, name).ok_or_else(|| format!("KeyError: '{name}'"))?;
    let fill = |v: Vec<f64>, m: &Option<Vec<bool>>| match m {
        Some(m) => v.iter().zip(m).map(|(&x, &b)| if b { f64::NAN } else { x }).collect(),
        None => v,
    };
    match &t.cols[k] {
        TabCol::Num(v, m) => Ok(fill(v.clone(), m)),
        TabCol::Int(v, m) => Ok(fill(v.iter().map(|&x| x as f64).collect(), m)),
        TabCol::Text(_) => Err(format!("Unsupported: string column {name}")),
        TabCol::Other => Err(format!("Unsupported: multidimensional column {name}")),
    }
}

/// Python `int(value)` of a header value.
fn py_int(v: &Value) -> Result<i64, String> {
    match v {
        Value::Bool(b) => Ok(*b as i64),
        Value::Int(i) | Value::NpInt(i) => Ok(*i),
        Value::Float(f) | Value::NpFloat(f) => {
            if f.is_nan() { Err("ValueError: cannot convert float NaN to integer".into()) }
            else if f.is_infinite() { Err("OverflowError: cannot convert float infinity to integer".into()) }
            else { Ok(f.trunc() as i64) }
        }
        Value::Str(s) => {
            let s = s.trim_end();
            let t = s.trim();
            let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                t.parse::<i64>().map_err(|_| "Unsupported: integer out of range".into())
            } else {
                Err(format!("ValueError: invalid literal for int() with base 10: {}", py_str_repr(s)))
            }
        }
        Value::Undefined => Err("TypeError: int() argument must be a string, a bytes-like object or a real number, not 'Undefined'".into()),
    }
}

fn py_str_repr(s: &str) -> String {
    if s.contains('\'') && !s.contains('"') { format!("\"{s}\"") } else { format!("'{}'", s.replace('\'', "\\'")) }
}

/// Python truthiness of a header value.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Int(i) | Value::NpInt(i)) => *i != 0,
        Some(Value::Float(f) | Value::NpFloat(f)) => *f != 0.0,
        Some(Value::Str(s)) => !s.trim_end().is_empty(),
        Some(Value::Undefined) => true,
    }
}

/// `mw_component(header, hdus, pt, measurements)`.
/// - `hdus` holds (EXTNAME, header) for each extension, in file order.
/// - `pt_second` is `pt['second']` (None when absent).
pub fn mw_component(header: &Header, hdus: &[(String, Header)], pt_second: Option<&[f64]>, measurements: &Tab) -> Result<i64, String> {
    // astropy strips the trailing blanks of string card values
    if matches!(header.get("MWRULE"), Some(Value::Str(s)) if matches!(s.trim_end(), "LMC" | "SMC" | "MagBridge")) {
        let mut component = match header.get("MWRESULT") { None => 0, Some(v) => py_int(v)? };
        if component != 1 && component != 2 {
            let mut marked: Vec<i64> = Vec::new();
            for (name, h) in hdus {
                if name.starts_with("BEST_ELINES_") && truthy(h.get("MW")) {
                    let tail: String = name.chars().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect();
                    let v = py_int(&Value::Str(tail))?;
                    if !marked.contains(&v) { marked.push(v); }
                }
            }
            if marked.len() != 1 { return Err("ValueError: Cloud product has no unique MW component marker".into()); }
            component = marked[0];
        }
        return Ok(component);
    }
    let mut velocities: Vec<(i64, f64)> = Vec::new();
    for component in [1i64, 2] {
        let name = format!("vel_Halpha_6562.85_best_C{component:02}");
        if col_idx(measurements, &name).is_some() {
            let mut values = as_float(measurements, &name)?;
            if component == 2 {
                if let Some(second) = pt_second {
                    if second.len() != values.len() {
                        return Err(format!("IndexError: boolean index did not match indexed array along axis 0; size of axis is {} but size of corresponding boolean axis is {}", values.len(), second.len()));
                    }
                    values = values.iter().zip(second).filter(|(_, &s)| s == 1.0).map(|(&v, _)| v).collect();
                }
            }
            let finite: Vec<f64> = values.into_iter().filter(|v| v.is_finite()).collect();
            if !finite.is_empty() { velocities.push((component, crate::npcompat::np_median(&finite).abs())); }
        }
    }
    // Owner decision (31 Dec 2026, Rust 3.2.4): the Python ValueError "Cannot identify the MW component from the two
    // BEST Hα velocities" no longer stops the run. The component whose median Hα velocity is nearest the MW guess
    // (0 km/s, the |median| compared above) is chosen among those with finite velocities; a tie keeps C01, and with no
    // finite velocity C01 is used.
    if velocities.len() != 2 || velocities[0].1 == velocities[1].1 {
        let chosen = velocities.iter().fold(None::<(i64, f64)>, |b, &(c, v)| match b { Some((_, bv)) if bv <= v => b, _ => Some((c, v)) })
            .map(|(c, _)| c).unwrap_or(1);
        eprintln!("WARNING: the MW component could not be identified from two BEST Hα velocities ({} with finite values); \
using C{chosen:02}, nearest the MW velocity guess", velocities.len());
        return Ok(chosen);
    }
    Ok(if velocities[1].1 < velocities[0].1 { velocities[1].0 } else { velocities[0].0 })
}

/// `subtract_line_groups(wave, mw_model, base_error, variance, bad, measurements, component, scale, model_rows, lsf,
/// sigma_limits, n_resolution, n_width, n_sigma)` → (kept, dropped).
/// - `mw_model`, `variance` and `bad` are updated in place.
/// - `sigma_limits` is `(sigma_max_kms, sigma_gas)`.
/// - The printed lines are appended to `out`.
#[allow(clippy::too_many_arguments)]
pub fn subtract_line_groups(wave: &[f64], mw_model: &mut [Vec<f64>], base_error: &[Vec<f64>], variance: &mut [Vec<f64>],
                            bad: &mut [Vec<bool>], measurements: &Tab, component: i64, scale: f64, model_rows: &[bool],
                            lsf: &[Vec<f64>], sigma_limits: (f64, Option<f64>), n_resolution: f64, n_width: f64, n_sigma: f64,
                            out: &mut String) -> Result<(i64, i64), String> {
    let suffix = format!("_best_C{component:02}");
    struct Line { name: String, rest: f64, flux: Vec<f64>, vel: Vec<f64>, disp: Vec<f64>, err: Vec<f64> }
    let mut lines: Vec<Line> = Vec::new();
    for name in &measurements.names {
        if !(name.starts_with("flux_") && name.ends_with(&suffix)) || name.len() < 5 + suffix.len() { continue; }
        let line = name[5..name.len() - suffix.len()].to_string();
        let tail = line.rsplit('_').next().unwrap_or(&line).to_string();
        let rest = crate::dap_models::py_float(&tail).ok_or_else(|| format!("ValueError: could not convert string to float: {}", py_str_repr(&tail)))?;
        let flux = as_float(measurements, &format!("flux_{line}{suffix}"))?;
        let vel = as_float(measurements, &format!("vel_{line}{suffix}"))?;
        let disp = as_float(measurements, &format!("disp_{line}{suffix}"))?;
        let ecol = format!("e_flux_{line}{suffix}");
        let err = if col_idx(measurements, &ecol).is_some() { as_float(measurements, &ecol)? } else { vec![f64::NAN; flux.len()] };
        lines.push(Line { name: line, rest, flux, vel, disp, err });
    }
    let (smax, sgas) = sigma_limits;
    let sgas = sgas.filter(|g| g.is_finite());
    let limit_of = |center: f64, inst: f64| -> f64 {
        // In gas_sigma_max_observed, inst is a NumPy array and the intrinsic
        // width expression is a NumPy scalar. Their squares round differently.
        let intrinsic = center * smax / C_KMS;
        let l = (inst * inst + crate::redshift::np_scalar_pow(intrinsic, 2.0)).sqrt();
        match sgas { Some(g) if !l.is_nan() && l < g => g, _ => l }
    };
    let (mut kept, mut dropped) = (0i64, 0i64);
    let mut missing: Vec<(String, i64)> = Vec::new();
    let nw = wave.len();
    for i in (0..model_rows.len()).filter(|&i| model_rows[i]) {
        let mut model = vec![0.0f64; nw];
        let (mut centers, mut widths, mut fluxes, mut rests, mut velocities) = (vec![], vec![], vec![], vec![], vec![]);
        for l in &lines {
            let (f, v, d) = (l.flux[i], l.vel[i], l.disp[i]);
            if !(f.is_finite() && v.is_finite() && d.is_finite() && d > 0.0) { continue; }
            let center = l.rest * (1.0 + v / C_KMS);
            let inst = crate::npcompat::np_interp(&[center], wave, &lsf[i])[0];
            let g = limit_of(center, inst);
            let width = if g < d { g } else { d }; // builtin min(a, b)
            let e = l.err[i];
            if !(e.is_finite() && e >= 0.0) {
                for k in 0..nw { if (wave[k] - center).abs() <= 3.0 * width { bad[i][k] = true; } }
                crate::elines::eline_add(&mut model, wave, l.rest, f / scale, width, v, 1.0);
                match missing.iter_mut().find(|(n, _)| *n == l.name) { Some(m) => m.1 += 1, None => missing.push((l.name.clone(), 1)) }
                continue;
            }
            centers.push(center); widths.push(width); fluxes.push(f); rests.push(l.rest); velocities.push(v);
        }
        if !centers.is_empty() {
            let inst = crate::npcompat::np_interp(&centers, wave, &lsf[i]);
            let (idx, lengths) = crate::local_candidates::blend_groups::blend_groups(&centers, &inst, n_resolution);
            let mut start = 0usize;
            for &len in &lengths {
                let group: Vec<usize> = idx[start..start + len as usize].iter().map(|&g| g as usize).collect();
                start += len as usize;
                let mut profile = vec![0.0f64; nw];
                for &k in &group { crate::elines::eline_add(&mut profile, wave, rests[k], fluxes[k] / scale, widths[k], velocities[k], 1.0); }
                let gc: Vec<f64> = group.iter().map(|&k| centers[k]).collect();
                let gw: Vec<f64> = group.iter().map(|&k| widths[k]).collect();
                let window: Vec<bool> = crate::local_candidates::group_window::group_window(wave, &gc, &gw, n_width).iter().map(|&b| b != 0).collect();
                let group_flux = crate::recipe_ports::aperture_flux(wave, &profile, &vec![false; nw], &window);
                let group_error = crate::local_candidates::aperture_error::aperture_error(wave, &base_error[i], &bad[i], &window);
                if group_flux.is_finite() && group_error.is_finite() && group_flux > n_sigma * group_error {
                    for k in 0..nw {
                        model[k] += profile[k];
                        let q = profile[k] / group_flux * group_error;
                        variance[i][k] += q * q;
                    }
                    kept += 1;
                } else {
                    dropped += 1;
                }
            }
        }
        mw_model[i] = model;
    }
    for (line, count) in &missing {
        out.push_str(&format!("# LV refit: masked {line} in {count} fibers with missing BEST flux uncertainty\n"));
    }
    Ok((kept, dropped))
}
