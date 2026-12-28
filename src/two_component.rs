//! `lvmdap.two_component` (pinned reference 8d55494): the self-contained helpers
//! `keep_preliminary_primary`, `component_bad`, `_linfit` and `mw_result`.
use crate::linked_lines::{fit_linked_lines, LinkedError, LinkedOptions, LinkedResult};
use crate::multicomp::{line_windows, line_windows_f32};
use crate::npcompat::np_interp;
use crate::recipe_ports::gas_sigma_max_intrinsic_kms;

const C_KMS: f64 = 299792.458;

/// `keep_preliminary_primary(primary, pair, fallback)`: `not isfinite(primary) or (fallback and not pair)`.
pub fn keep_preliminary_primary(primary: f64, pair: bool, fallback: bool) -> bool {
    !primary.is_finite() || (fallback && !pair)
}

/// `component_bad(wave, lsf, strong, velocity)` for float64 rest wavelengths.
pub fn component_bad(wave: &[f64], lsf: &[f64], strong: &[f64], velocity: f64) -> Vec<bool> {
    if !velocity.is_finite() { return vec![false; wave.len()]; }
    let f = 1.0 + velocity / C_KMS;
    let centers: Vec<f64> = strong.iter().map(|s| s * f).collect();
    line_windows(wave, lsf, &centers, 3.0, 30.0)
}

/// `component_bad` for float32 rest wavelengths: `np.asarray(strong) * (1 + velocity / C_KMS)` stays float32
/// (the Python float is a weak scalar cast to float32 before the multiply).
pub fn component_bad_f32(wave: &[f64], lsf: &[f64], strong: &[f32], velocity: f64) -> Vec<bool> {
    if !velocity.is_finite() { return vec![false; wave.len()]; }
    let f = (1.0 + velocity / C_KMS) as f32;
    let centers: Vec<f32> = strong.iter().map(|s| s * f).collect();
    line_windows_f32(wave, lsf, &centers, 3.0, 30.0)
}

/// `mw_result(source)`.
pub fn mw_result(source: &str) -> i64 {
    match source {
        "gaia" | "gaia-mixed" => 1,
        "LMC" | "SMC" | "MagBridge" | "LV" => 2,
        _ => 0,
    }
}

/// Python `max(a, b)` / `min(a, b)` on floats.
fn py_max(a: f64, b: f64) -> f64 { if b > a { b } else { a } }
fn py_min(a: f64, b: f64) -> f64 { if b < a { b } else { a } }

/// `_linfit(wave, gas, err, bad, lsf, rest, starts, labels, fixed, primary_bounds, flux_lower_nsigma=,
/// sigma_limits=)`. `fixed` maps a component label to (velocity, intrinsic sigma); `sigma_limits` is
/// (sigma_max_kms, sigma_gas).
#[allow(clippy::too_many_arguments)]
pub fn linfit(wave: &[f64], gas: &[f64], err: &[f64], bad: &[bool], lsf: &[f64], rest: &[f64], starts: &[f64],
              labels: &[i64], fixed: &[(i64, (f64, f64))], primary_bounds: Option<(f64, f64)>,
              flux_lower_nsigma: Option<f64>, sigma_limits: Option<(f64, f64)>) -> Result<LinkedResult, LinkedError> {
    let start: Vec<(i64, f64)> = starts.iter().enumerate().map(|(k, &v)| (k as i64, v)).collect();
    let mut bounds: Vec<(i64, (f64, f64))> = start.iter().map(|&(k, v)| (k, (v - 33.0, v + 33.0))).collect();
    if let Some((p0, p1)) = primary_bounds {
        let (lo, hi) = bounds[0].1;
        bounds[0].1 = (py_max(lo, p0), py_min(hi, p1));
    }
    let mut sigma_bounds = None;
    if let Some((sigma_max_kms, sigma_gas)) = sigma_limits {
        let f = 1.0 + starts[0] / C_KMS;
        let centers: Vec<f64> = rest.iter().map(|r| r * f).collect();
        let inst = np_interp(&centers, wave, lsf);
        let lim = gas_sigma_max_intrinsic_kms(&centers, &inst, sigma_max_kms, Some(sigma_gas));
        if lim.is_empty() {
            return Err(LinkedError::Value("zero-size array to reduction operation fmax which has no identity".into()));
        }
        // np.nanmax: NaN only when every entry is NaN
        let cap = lim.iter().copied().filter(|v| !v.is_nan()).fold(f64::NAN, |m, v| if m.is_nan() || v > m { v } else { m });
        if cap.is_finite() && cap > 0.0 { sigma_bounds = Some((0.0, cap)); }
    }
    let mut o = LinkedOptions::new(starts[0]);
    o.velocity_groups = Some(labels.to_vec());
    o.dispersion_groups = Some(labels.to_vec());
    o.bad_pixel_mask = Some(bad.to_vec());
    o.flux_lower_nsigma = flux_lower_nsigma;
    o.sigma_kms_bounds = sigma_bounds;
    o.component_velocity_starts = start;
    o.component_velocity_bounds = bounds;
    o.fixed_velocities = fixed.iter().map(|&(k, v)| (k, v.0)).collect();
    o.fixed_sigmas_kms = fixed.iter().map(|&(k, v)| (k, v.1)).collect();
    fit_linked_lines(wave, gas, err, rest, lsf, &o)
}

// ---------------------------------------------------------------------------------------------------------------
// Table helpers on the astropy-like `MTable` (`_store`, `blank_row`, `lock_halpha_only`, `_remove_outside_prior`,
// `_copy_primary_best`, `_as_best_model`).
// ---------------------------------------------------------------------------------------------------------------
use crate::strong_priority::{clear_lines, MCol, MData, MTable};

const C_KMS_TC: f64 = 299792.458;

#[derive(Debug, Clone, PartialEq)]
pub enum TableError {
    /// KeyError (message as `str(KeyError(...))`).
    Key(String),
    Unsupported(String),
}

fn key_err(name: &str) -> TableError { TableError::Key(format!("'{name}'")) }

/// `row[name][0] = value` (float64/float32 columns; masked entries are unmasked).
fn set_first(row: &mut MTable, name: &str, value: f64) -> Result<(), TableError> {
    let n = row.len;
    let c = row.cols.iter_mut().find(|c| c.name == name).ok_or_else(|| key_err(name))?;
    if n == 0 { return Err(TableError::Unsupported("empty row table".into())); }
    match &mut c.data {
        MData::F64(v) => v[0] = value,
        MData::F32(v) => v[0] = value as f32,
        _ => return Err(TableError::Unsupported(format!("float assignment into column {name}"))),
    }
    if let Some(m) = &mut c.mask { m[0] = false; }
    Ok(())
}

/// The `data` dictionary of `_store`: per-line arrays aligned with `columns`.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreData {
    pub flux: Vec<f64>,
    pub e_flux: Vec<f64>,
    pub vel: Vec<f64>,
    pub e_vel: Vec<f64>,
    pub disp: Vec<f64>,
    pub e_disp: Vec<f64>,
    pub fbound: Option<Vec<i8>>,
}

/// `_store(row, suffix, keys, data, columns, continuum, wave)`.
pub fn store(row: &mut MTable, suffix: &str, keys: &[String], data: &StoreData, columns: &[usize], continuum: &[f64],
             wave: &[f64]) -> Result<(), TableError> {
    for (i, &j) in columns.iter().enumerate() {
        let key = &keys[j];
        if let Some(fb) = &data.fbound {
            row.set_column(&format!("fbound_{key}{suffix}"), MData::I64(vec![fb[i] as i64]));
        }
        for (field, arr) in [("flux", &data.flux), ("e_flux", &data.e_flux), ("vel", &data.vel), ("e_vel", &data.e_vel),
                             ("disp", &data.disp), ("e_disp", &data.e_disp)] {
            set_first(row, &format!("{field}_{key}{suffix}"), arr[i])?;
        }
        if data.vel[i].is_finite() {
            let rest: f64 = key.rsplit('_').next().unwrap_or("").parse()
                .map_err(|_| TableError::Unsupported(format!("unparsable key {key}")))?;
            let center = rest * (1.0 + data.vel[i] / C_KMS_TC);
            if wave.is_empty() { return Err(TableError::Unsupported("array of sample points is empty".into())); }
            let level = np_interp(&[center], wave, continuum)[0];
            if level.is_finite() && level.abs() > 1e-20 {
                set_first(row, &format!("EW_{key}{suffix}"), -data.flux[i] / level.abs())?;
                set_first(row, &format!("e_EW_{key}{suffix}"), data.e_flux[i] / level.abs())?;
            }
        }
    }
    Ok(())
}

/// `blank_row(pt, index, keys, suffix)`: `id`/`fiberid` (when present) copied from row `index` with their dtype,
/// `id_fib = [index]` (int64) and NaN float64 columns for the eight fields of every key.
pub fn blank_row(pt: &MTable, index: usize, keys: &[String], suffix: &str) -> Result<MTable, TableError> {
    let mut row = MTable { len: 1, cols: vec![] };
    for name in ["id", "fiberid"] {
        if let Some(c) = pt.get(name) {
            if c.mask.as_ref().map_or(false, |m| m[index]) {
                return Err(TableError::Unsupported(format!("masked {name} entry")));
            }
            let data = match &c.data {
                MData::F64(v) => MData::F64(vec![v[index]]),
                MData::F32(v) => MData::F32(vec![v[index]]),
                MData::I64(v) => MData::I64(vec![v[index]]),
                MData::Bool(v) => MData::Bool(vec![v[index]]),
                MData::Str(v) => MData::Str(vec![v[index].clone()]),
            };
            row.cols.push(MCol { name: name.into(), data, mask: None });
        }
    }
    row.cols.push(MCol { name: "id_fib".into(), data: MData::I64(vec![index as i64]), mask: None });
    for key in keys {
        for field in ["flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW"] {
            row.set_column(&format!("{field}_{key}{suffix}"), MData::F64(vec![f64::NAN]));
        }
    }
    Ok(row)
}

/// `lock_halpha_only(np_row, pek, keys, strong)`: copies the `_pek` columns of strong lines other than Halpha
/// into the NP row (`np_row[name] = pek[name + '_pek']`: replaced in place or appended, dtype and mask kept).
pub fn lock_halpha_only(np_row: &mut MTable, pek: &MTable, keys: &[String], strong: &[bool]) -> Result<(), TableError> {
    for (key, &is_strong) in keys.iter().zip(strong) {
        if !is_strong || key == "Halpha_6562.85" { continue; }
        for field in ["flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW"] {
            let name = format!("{field}_{key}");
            let src = pek.get(&format!("{name}_pek")).ok_or_else(|| key_err(&format!("{name}_pek")))?;
            if pek.len != np_row.len { return Err(TableError::Unsupported("row length mismatch".into())); }
            let col = MCol { name: name.clone(), data: src.data.clone(), mask: src.mask.clone() };
            match np_row.cols.iter_mut().find(|c| c.name == name) {
                Some(c) => *c = col,
                None => np_row.cols.push(col),
            }
        }
    }
    Ok(())
}

/// `_remove_outside_prior(table, keys, suffix, bounds)`: clears lines whose first-row velocity is finite and
/// outside `bounds` (float32 columns compare in float32, NumPy 2 weak Python scalars); returns whether any was.
pub fn remove_outside_prior(table: &mut MTable, keys: &[String], suffix: &str, bounds: (f64, f64)) -> Result<bool, TableError> {
    let mut outside = vec![false; keys.len()];
    for (j, key) in keys.iter().enumerate() {
        let name = format!("vel_{key}{suffix}");
        if let Some(c) = table.get(&name) {
            if table.len == 0 { return Err(TableError::Unsupported("empty table".into())); }
            if c.mask.as_ref().map_or(false, |m| m[0]) { continue; }
            outside[j] = match &c.data {
                MData::F32(v) => { let x = v[0]; x.is_finite() && !((bounds.0 as f32) <= x && x <= (bounds.1 as f32)) }
                MData::Str(_) => return Err(TableError::Unsupported(format!("text velocity column {name}"))),
                _ => { let x = c.as_float().map_err(TableError::Unsupported)?[0]; x.is_finite() && !(bounds.0 <= x && x <= bounds.1) }
            };
        }
    }
    let any = outside.iter().any(|&b| b);
    if any { clear_lines(table, keys, &outside, 1, keys.len(), suffix); }
    Ok(any)
}

/// `_copy_primary_best(target, index, row)`: missing columns are created as zeros of the row column's dtype,
/// then `target[name][index] = row[name][0]` with NumPy casting (float -> float32, float -> int truncation).
/// Text width truncation and masked sources into unmasked targets are not modelled (Unsupported).
pub fn copy_primary_best(target: &mut MTable, index: usize, row: &MTable) -> Result<(), TableError> {
    let n = target.len;
    for c in &row.cols {
        let created = target.get(&c.name).is_none();
        if created {
            let data = match &c.data {
                MData::F64(_) => MData::F64(vec![0.0; n]), MData::F32(_) => MData::F32(vec![0.0; n]),
                MData::I64(_) => MData::I64(vec![0; n]), MData::Bool(_) => MData::Bool(vec![false; n]),
                MData::Str(_) => MData::Str(vec![String::new(); n]),
            };
            target.cols.push(MCol { name: c.name.clone(), data, mask: None });
        }
        let masked = c.mask.as_ref().map_or(false, |m| m[0]);
        let t = target.cols.iter_mut().find(|x| x.name == c.name).unwrap();
        if masked {
            match &mut t.mask { Some(m) => { m[index] = true; continue; }
                                None => return Err(TableError::Unsupported(format!("masked value into unmasked {}", c.name))) }
        }
        match (&mut t.data, &c.data) {
            (MData::F64(d), MData::F64(s)) => d[index] = s[0],
            (MData::F64(d), MData::F32(s)) => d[index] = s[0] as f64,
            (MData::F64(d), MData::I64(s)) => d[index] = s[0] as f64,
            (MData::F64(d), MData::Bool(s)) => d[index] = s[0] as i32 as f64,
            (MData::F32(d), MData::F64(s)) => d[index] = s[0] as f32,
            (MData::F32(d), MData::F32(s)) => d[index] = s[0],
            (MData::I64(d), MData::I64(s)) => d[index] = s[0],
            (MData::I64(d), MData::Bool(s)) => d[index] = s[0] as i64,
            (MData::Bool(d), MData::Bool(s)) => d[index] = s[0],
            (MData::Str(d), MData::Str(s)) => {
                // NumPy truncates to the column's itemsize, which MTable does not record. BEST `best_method_*_best`
                // columns are always 'U3' (select_best_emission_lines); elsewhere refuse when truncation could apply.
                if c.name.starts_with("best_method_") && c.name.ends_with("_best") {
                    d[index] = s[0].chars().take(3).collect();
                } else {
                    let widest = d.iter().map(|x| x.chars().count()).max().unwrap_or(0);
                    if !created && s[0].chars().count() > widest {
                        return Err(TableError::Unsupported(format!("possible text truncation into {}", c.name)));
                    }
                    d[index] = s[0].clone()
                }
            }
            _ => return Err(TableError::Unsupported(format!("cast into column {}", c.name))),
        }
        if let Some(m) = &mut t.mask { m[index] = false; }
    }
    Ok(())
}

/// `_as_best_model(table, suffix)`: a copy whose columns ending in `suffix` are renamed to `..._best`, in column
/// order; a rename onto an existing name raises astropy's `KeyError("Column <name> already exists")`.
pub fn as_best_model(table: &MTable, suffix: &str) -> Result<MTable, TableError> {
    let mut out = table.clone();
    let names: Vec<String> = out.cols.iter().map(|c| c.name.clone()).collect();
    for key in names {
        if key.ends_with(suffix) {
            let new = format!("{}_best", key.strip_suffix(suffix).unwrap_or(&key));
            if new == key { continue; }
            if out.get(&new).is_some() {
                return Err(TableError::Key(format!("'Column {new} already exists'")));
            }
            out.cols.iter_mut().find(|c| c.name == key).unwrap().name = new;
        }
    }
    Ok(out)
}

/// `_np_measure(wave, gas, err, bad, lsf, catalog, velocity, stellar, hdr, args, halfwidth, mc_lines, direct_names)`
/// -> the one-row measurement Table. Calls `flux_elines_RSS_EW_cl(gas[None], hdr, max(30, int(args.N_MC)),
/// catalog, [velocity], 0.8, ...)` with `template_velocity_range = min(60, halfwidth)`, `_mc_lines` and
/// `_direct_names`. The `w_range` and `sigma_we` keywords and `lsf` are not used numerically by the pinned
/// measurement. The header only supplies CRVAL1/CDELT1 (and the NAXIS2 = 1 copy affects no column).
/// `random_state` is None: the run-wide seed resolver is consumed once (`run.resolve(None)`) when
/// `mc_lines.any() or not direct_names`, as in the pinned `flux_elines_RSS_EW_tab`.
/// Column names are the direct names, or `f"{NAME}_{WAVE}".replace(' ', '_')` from the metadata cards.
#[cfg(feature = "openblas64")]
#[allow(clippy::too_many_arguments)]
pub fn np_measure(crval: f64, cdelt: f64, gas: &[f64], err: &[f64], bad: &[bool], stellar: &[f64], ids: &[String], wl: &[f64],
                  blended: Option<&[bool]>, velocity: f64, n_mc: i64, halfwidth: f64, mc_lines: &[bool], direct_names: bool,
                  strip_header_whitespace: bool, run: &mut crate::rng::RunSeed)
                  -> Result<crate::strong_priority::MTable, crate::strong_priority::MeasureError> {
    use crate::flux_elines::{flux_elines_rss_ew_cl, FluxElinesError, NpMetadata, TabOpts};
    use crate::strong_priority::{MCol, MData, MTable, MeasureError::*};
    let nw = gas.len();
    let n_mc_used = if n_mc > 30 { n_mc } else { 30 };
    let tvr = if halfwidth < 60.0 { halfwidth } else { 60.0 };
    // resolve_random_seed(None) is evaluated only when `mc_lines.any() or not _direct_names` (pinned _tab)
    let seed = if mc_lines.iter().any(|&b| b) || !direct_names { run.resolve(None) } else { None };
    let o = TabOpts { random_state: seed, template_velocity_range: tvr, direct_names, mc_lines: mc_lines.to_vec(),
                      strip_header_whitespace, ..Default::default() };
    let (data, meta) = flux_elines_rss_ew_cl(gas, 1, nw, crval, cdelt, n_mc_used as f64, wl, ids, blended, &[velocity], &[0.8],
                                             Some(err), Some(stellar), None, Some(bad), 0, &o)
        .map_err(|e| match e {
            FluxElinesError::Value(s) => Value(s),
            FluxElinesError::LinAlg(s) => LinAlg(s),
            FluxElinesError::Unsupported(s) => Unsupported(s),
        })?;
    let cols: Vec<String> = match meta {
        NpMetadata::Names(v) => v,
        NpMetadata::Cards(c) => {
            let get = |k: &str| c.iter().rev().find(|(kk, _)| kk == k).map(|(_, v)| v.clone());
            let mut out = Vec::with_capacity(data.len());
            for q in 0..data.len() {
                let mut name = get(&format!("NAME{q}")).ok_or_else(|| Value(format!("KeyError: NAME{q}")))?;
                if strip_header_whitespace {
                    name = name.trim_end_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)).to_string();
                }
                let wave = get(&format!("WAVE{q}")).ok_or_else(|| Value(format!("KeyError: WAVE{q}")))?;
                out.push(format!("{name}_{wave}").replace(' ', "_"));
            }
            out
        }
    };
    let mut seen = std::collections::HashSet::new();
    if !cols.iter().all(|k| seen.insert(k.clone())) {
        return Err(Value("Duplicate column names".into()));
    }
    Ok(MTable { len: 1, cols: cols.into_iter().zip(data).map(|(name, v)| MCol { name, data: MData::F64(vec![v]), mask: None }).collect() })
}

/// QA counters of `subtract_component` (`qa['lines_missing_errors']`, `qa['pek_diagonal_groups']`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubtractQa { pub lines_missing_errors: i64, pub pek_diagonal_groups: i64 }

/// `subtract_component(wave, observed, error, bad, row, keys, groups, qa=)` on a one-row BEST table:
/// (residual, propagated error). Masked elements in the row are refused.
#[allow(clippy::too_many_arguments)]
pub fn subtract_component(wave: &[f64], observed: &[f64], error: &[f64], bad: &[bool], row: &MTable, keys: &[String],
                          groups: &[Vec<usize>], mut qa: Option<&mut SubtractQa>) -> Result<(Vec<f64>, Vec<f64>), String> {
    if row.cols.iter().any(|c| c.mask.as_ref().is_some_and(|m| m.first().copied().unwrap_or(false))) {
        return Err("Unsupported: masked BEST row element".into());
    }
    let names: Vec<String> = row.cols.iter().map(|c| c.name.clone()).collect();
    let cols: Vec<Vec<f64>> = row.cols.iter().map(|c| match &c.data {
        MData::F64(v) => v.clone(), MData::F32(v) => v.iter().map(|&x| x as f64).collect(),
        MData::I64(v) => v.iter().map(|&x| x as f64).collect(), MData::Bool(v) => v.iter().map(|&x| x as i64 as f64).collect(),
        MData::Str(v) => vec![f64::NAN; v.len()],
    }).collect();
    let model = crate::dap_models::create_best_emission_model(wave, &names, &cols, row.len).map_err(|e| match e {
        crate::dap_models::ModelError::Value(s) | crate::dap_models::ModelError::Key(s) => s,
    })?;
    let n = wave.len();
    let residual: Vec<f64> = (0..n).map(|i| observed[i] - model[0][i] as f64).collect();
    let mut variance: Vec<f64> = error.iter().map(|&e| e * e).collect();
    let valid: Vec<bool> = (0..n).map(|i| !bad[i] && error[i].is_finite() && error[i] > 0.0 && observed[i].is_finite()).collect();
    let number = |field: &str, key: &str| -> f64 {
        let name = format!("{field}_{key}_best");
        match row.get(&name) {
            None => f64::NAN,
            Some(c) => match &c.data {
                MData::F64(v) => v[0], MData::F32(v) => v[0] as f64, MData::I64(v) => v[0] as f64, MData::Bool(v) => v[0] as i64 as f64,
                MData::Str(v) => v[0].trim().parse().unwrap_or(f64::NAN),
            },
        }
    };
    let root2pi = (2.0 * std::f64::consts::PI).sqrt();
    for group in groups {
        let mut pek_columns: Vec<Vec<f64>> = Vec::new();
        let mut pek_diagonal = vec![0.0f64; n];
        for &index in group {
            let key = keys.get(index).ok_or(format!("IndexError: list index out of range"))?;
            let (flux, velocity, width) = (number("flux", key), number("vel", key), number("disp", key));
            if !(flux.is_finite() && velocity.is_finite() && width.is_finite()) || width <= 0.0 { continue; }
            let mname = format!("best_method_{key}_best");
            let method = match row.get(&mname) {
                None => String::new(),
                Some(c) => match &c.data { MData::Str(v) => v[0].to_uppercase(), _ => return Err(format!("Unsupported: non-text {mname}")) },
            };
            let errors = [number("e_flux", key), number("e_vel", key), number("e_disp", key)];
            let available: Vec<bool> = errors.iter().map(|&x| x.is_finite() && x >= 0.0).collect();
            if let Some(q) = qa.as_deref_mut() { if !available.iter().all(|&a| a) { q.lines_missing_errors += 1; } }
            let rest: f64 = key.rsplit('_').next().unwrap_or("").trim().parse()
                .map_err(|_| format!("ValueError: could not convert string to float: '{key}'"))?;
            let fitted: Vec<usize> = (0..3).filter(|&q| available[q] && errors[q] > 0.0).collect();
            let mut jac = vec![[0.0f64; 3]; n];
            let mut diagonal = vec![0.0f64; n];
            for i in 0..n {
                let delta = (wave[i] - rest * (1.0 + velocity / C_KMS)) / width;
                let profile = (-0.5 * (delta * delta)).exp() / (root2pi * width);
                let model = flux * profile;
                jac[i] = [profile, model * delta * rest / (width * C_KMS), model * (delta * delta - 1.0) / width];
                let mut s = 0.0f64;
                for (t, &q) in fitted.iter().enumerate() {
                    let x = jac[i][q] * errors[q];
                    s = if t == 0 { x * x } else { s + x * x };
                }
                diagonal[i] = s;
            }
            if method == "PEK" && !fitted.is_empty() {
                for &q in &fitted { pek_columns.push(jac.iter().map(|r| r[q]).collect()); }
                for i in 0..n { pek_diagonal[i] += diagonal[i]; }
            } else {
                for i in 0..n { variance[i] += diagonal[i]; }
            }
        }
        if !pek_columns.is_empty() {
            let m = pek_columns.len();
            let rows: Vec<usize> = (0..n).filter(|&i| valid[i]).collect();
            let mut scaled = Vec::with_capacity(rows.len() * m);
            for &i in &rows { for c in &pek_columns { scaled.push(c[i] / error[i]); } }
            let covariance = if rows.is_empty() { None } else {
                crate::flux_lower_bound::coefficient_covariance(&scaled, rows.len(), m).map_err(|e| format!("{e:?}"))?
            };
            match covariance {
                None => {
                    if let Some(q) = qa.as_deref_mut() { q.pek_diagonal_groups += 1; }
                    for i in 0..n { variance[i] += pek_diagonal[i]; }
                }
                Some(cov) => {
                    // np.einsum('ij,jk,ik->i', J, cov, J): out = (J[i,j]*cov[j,k])*J[i,k] + out, k innermost
                    for i in 0..n {
                        let mut out = 0.0f64;
                        for j in 0..m { for k in 0..m { out = pek_columns[j][i] * cov[j * m + k] * pek_columns[k][i] + out; } }
                        let v = if out.is_nan() || out >= 0.0 { out } else { 0.0 };
                        variance[i] += v;
                    }
                }
            }
        }
    }
    Ok((residual, variance.iter().map(|v| v.sqrt()).collect()))
}

/// MTable -> dap_models::Tab (float32 values widened, bool as 0/1 integers, text kept).
fn mtable_to_tab(t: &MTable) -> crate::dap_models::Tab {
    use crate::dap_models::{Tab, TabCol};
    let cols = t.cols.iter().map(|c| match &c.data {
        MData::F64(v) => TabCol::Num(v.clone(), c.mask.clone()),
        MData::F32(v) => TabCol::Num(v.iter().map(|&x| x as f64).collect(), c.mask.clone()),
        MData::I64(v) => TabCol::Int(v.clone(), c.mask.clone()),
        MData::Bool(v) => TabCol::Int(v.iter().map(|&b| b as i64).collect(), c.mask.clone()),
        MData::Str(v) => TabCol::Text(v.clone()),
    }).collect();
    Tab { names: t.cols.iter().map(|c| c.name.clone()).collect(), cols, len: t.len }
}

/// `two_component._best(wave, gas, error, bad, catalog, groups, flag, rows, ratio, priority, retain_partial=)` for
/// one fibre: clear flagged lines in the NP/PM/PEK rows, HeII ratio limits when `priority`, then
/// `select_best_emission_lines`. Rows are mutated as in Python (cleared lines; X_sq_* columns become float64).
#[allow(clippy::too_many_arguments)]
pub fn best(wave: &[f64], gas: &[f64], error: &[f64], bad: &[bool], catalog: &[crate::dap_models::LineRef], groups: &[Vec<usize>],
            flag: &[bool], rows: [Option<&mut MTable>; 3], ratio: f64, priority: bool, retain_partial: bool)
            -> Result<crate::dap_models::BestTable, String> {
    use crate::dap_models::{select_best_emission_lines, BestArgs, ModelError, TabCol};
    let ids: Vec<String> = catalog.iter().map(|l| l.id.clone()).collect();
    let wls: Vec<f64> = catalog.iter().map(|l| l.wl).collect();
    let keys = crate::strong_priority::line_keys(&ids, &wls);
    let mut limits: Vec<((String, String), Vec<bool>)> = Vec::new();
    let mut rows = rows;
    for (k, (name, suffix)) in [("NP", ""), ("PM", "_pm"), ("PEK", "_pek")].into_iter().enumerate() {
        let Some(table) = rows[k].as_deref_mut() else { continue };
        // column[mask] with a length-1 boolean mask on a longer column raises IndexError
        if table.len != 1 {
            for (j, key) in keys.iter().enumerate().take(flag.len()) {
                if !flag[j] { continue; }
                let ending = format!("_{key}{suffix}");
                if table.cols.iter().any(|c| c.name.ends_with(&ending) && !matches!(c.data, MData::I64(_))) {
                    return Err(format!("IndexError: boolean index did not match indexed array along axis 0; size of axis is {} but size of corresponding boolean axis is 1", table.len));
                }
            }
        }
        clear_lines(table, &keys, flag, 1, flag.len(), suffix);
        if priority {
            let lim = crate::strong_priority::set_ratio_flag(table, suffix, ratio)?;
            let key = (name.to_string(), "HeII_6560.10".to_string());
            match limits.iter_mut().find(|l| l.0 == key) { Some(l) => l.1 = lim, None => limits.push((key, lim)) }
        }
    }
    let mut tabs: [Option<crate::dap_models::Tab>; 3] = std::array::from_fn(|k| rows[k].as_deref().map(mtable_to_tab));
    let clusters: Vec<Vec<crate::dap_models::LineRef>> = groups.iter().map(|g| g.iter().map(|&i| catalog[i].clone()).collect()).collect();
    let gas2 = vec![gas.to_vec()];
    let err2 = vec![error.to_vec()];
    let bad2 = vec![bad.to_vec()];
    let excl = vec![flag.to_vec()];
    let args = BestArgs { wl: wave, gas: &gas2, err: &err2, bad: Some(&bad2), clusters: Some(&clusters), excluded: Some(&excl),
                          limits: &limits, retain_partial };
    let out = select_best_emission_lines(catalog, &mut tabs, &args).map_err(|e| match e { ModelError::Value(s) | ModelError::Key(s) => s })?;
    // write back the replaced X_sq_<key><suffix> columns (float64, unmasked)
    for (k, suffix) in ["", "_pm", "_pek"].into_iter().enumerate() {
        let (Some(table), Some(tab)) = (rows[k].as_deref_mut(), tabs[k].as_ref()) else { continue };
        for key in &keys {
            let name = format!("X_sq_{key}{suffix}");
            let Some(pos) = tab.names.iter().position(|n| *n == name) else { continue };
            if let TabCol::Num(v, None) = &tab.cols[pos] {
                if let Some(col) = table.cols.iter_mut().find(|c| c.name == name) { col.data = MData::F64(v.clone()); col.mask = None; }
            }
        }
    }
    Ok(out)
}

const HALPHA_TC: f64 = 6562.85;

fn linked_err(e: LinkedError) -> String {
    match e { LinkedError::Value(s) => format!("ValueError: {s}"), LinkedError::Index(s) => format!("IndexError: {s}"),
              LinkedError::Unsupported(s) => format!("Unsupported: {s}") }
}

fn table_err(e: TableError) -> String {
    match e { TableError::Key(s) => format!("KeyError: {s}"), TableError::Unsupported(s) => format!("Unsupported: {s}") }
}

/// `np.setdiff1d(a, b)`: sorted unique values of `a` not in `b`.
fn setdiff1d(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut u: Vec<usize> = a.iter().copied().filter(|x| !b.contains(x)).collect();
    u.sort_unstable();
    u.dedup();
    u
}

fn store_slice(row: &mut MTable, suffix: &str, keys: &[String], fit: &LinkedResult, lo: usize, hi: usize, columns: &[usize],
               stellar: &[f64], wave: &[f64]) -> Result<(), String> {
    let data = StoreData { flux: fit.flux[lo..hi].to_vec(), e_flux: fit.e_flux[lo..hi].to_vec(), vel: fit.vel[lo..hi].to_vec(),
                           e_vel: fit.e_vel[lo..hi].to_vec(), disp: fit.disp[lo..hi].to_vec(), e_disp: fit.e_disp[lo..hi].to_vec(), fbound: None };
    store(row, suffix, keys, &data, columns, stellar, wave).map_err(table_err)
}

/// `linked_clusters(wave, gas, err, bad, lsf, stellar, catalog, groups, strong, flag, velocities, rows, suffix,
/// ha_only, bounds, elapsed, sigma_limits=)` with `catalog` = (ids, wl). `flag` is the (2, n_lines) mask by rows;
/// the `elapsed` wall-clock accumulators are not reproduced.
#[allow(clippy::too_many_arguments)]
pub fn linked_clusters(wave: &[f64], gas: &[f64], err: &[f64], bad: &[bool], lsf: &[f64], stellar: &[f64], ids: &[String], wl: &[f64],
                       groups: &[Vec<usize>], strong: &[bool], flag: [&[bool]; 2], velocities: &[f64], rows: [&mut MTable; 2],
                       suffix: &str, ha_only: bool, bounds: Option<(f64, f64)>, sigma_limits: Option<(f64, f64)>) -> Result<(), String> {
    let started = std::time::Instant::now();
    let rest = wl;
    let keys = crate::strong_priority::line_keys(ids, wl);
    let [row0, row1] = rows;
    let mut rows: [&mut MTable; 2] = [row0, row1];
    let ha: Vec<usize> = (0..rest.len()).filter(|&k| (rest[k] - HALPHA_TC).abs() < 0.05).collect();
    let mut global_anchor: Option<(f64, f64)> = None;
    if ha_only && !ha.is_empty() {
        let j = ha[0];
        let fit = linfit(wave, gas, err, bad, lsf, &[rest[j], rest[j]], velocities, &[0, 1], &[], bounds, None, sigma_limits).map_err(linked_err)?;
        global_anchor = crate::recipe_ports::kinematics(wave, lsf, &fit.vel, &fit.disp, 1, rest[j])?;
    }
    for group in groups {
        let primary: Vec<usize> = group.iter().copied().filter(|&k| !flag[0][k]).collect();
        let mut secondary: Vec<usize> = group.iter().copied().filter(|&k| !flag[1][k]).collect();
        if ha_only {
            secondary = if global_anchor.is_some() { secondary.into_iter().filter(|&k| strong[k]).collect() } else { vec![] };
        }
        let active = [primary, secondary];
        let first: Vec<Vec<usize>> = active.iter().map(|m| {
            let s: Vec<usize> = m.iter().copied().filter(|&k| strong[k]).collect();
            if s.is_empty() { m.clone() } else { s }
        }).collect();
        let (k0, k1) = (&first[0], &first[1]);
        let fitting: Vec<usize> = k0.iter().chain(k1.iter()).copied().collect();
        if fitting.is_empty() { continue; }
        let label: Vec<i64> = std::iter::repeat_n(0i64, k0.len()).chain(std::iter::repeat_n(1i64, k1.len())).collect();
        let fixed: Vec<(i64, (f64, f64))> = match global_anchor { Some(a) if !k1.is_empty() => vec![(1, a)], _ => vec![] };
        let rf: Vec<f64> = fitting.iter().map(|&k| rest[k]).collect();
        let solution = linfit(wave, gas, err, bad, lsf, &rf, velocities, &label, &fixed, bounds, None, sigma_limits).map_err(linked_err)?;
        for (comp, k) in first.iter().enumerate() {
            let (lo, hi) = if comp == 0 { (0, k0.len()) } else { (k0.len(), fitting.len()) };
            store_slice(rows[comp], suffix, &keys, &solution, lo, hi, k, stellar, wave)?;
        }
        let mut fixed2: Vec<(i64, (f64, f64))> = Vec::new();
        let mut weak: Vec<Vec<usize>> = Vec::new();
        for (comp, k) in first.iter().enumerate() {
            let anchor = if !k.is_empty() {
                crate::recipe_ports::kinematics(wave, lsf, &solution.vel, &solution.disp, if comp == 0 { 0 } else { k0.len() }, rest[k[0]])?
            } else { None };
            let use_ = if anchor.is_some() { setdiff1d(&active[comp], k) } else { vec![] };
            if !use_.is_empty() { fixed2.push((comp as i64, anchor.unwrap())); }
            weak.push(use_);
        }
        if weak.iter().map(|w| w.len()).sum::<usize>() == 0 { continue; }
        let cols: Vec<usize> = weak.concat();
        let model_residual: Vec<f64> = (0..gas.len()).map(|i| gas[i] - solution.model[i]).collect();
        let labels2: Vec<i64> = std::iter::repeat_n(0i64, weak[0].len()).chain(std::iter::repeat_n(1i64, weak[1].len())).collect();
        let rc: Vec<f64> = cols.iter().map(|&k| rest[k]).collect();
        let b3_started = std::time::Instant::now();
        let second = linfit(wave, &model_residual, err, bad, lsf, &rc, velocities, &labels2, &fixed2, None, None, sigma_limits).map_err(linked_err)?;
        for (comp, k) in weak.iter().enumerate() {
            let (lo, hi) = if comp == 0 { (0, weak[0].len()) } else { (weak[0].len(), cols.len()) };
            store_slice(rows[comp], suffix, &keys, &second, lo, hi, k, stellar, wave)?;
        }
        crate::stage_timing::fiber_add("joint_B3_subset", b3_started);
    }
    // elapsed['joint_' + suffix[1:]]
    crate::stage_timing::fiber_add(match suffix { "_pm" => "joint_pm", "_pek" => "joint_pek", "" => "joint_", _ => "joint_other" }, started);
    Ok(())
}

/// `table[idx]` (row selection, columns in order).
fn take_rows(t: &MTable, idx: &[usize]) -> MTable {
    let pick = |c: &MCol| -> MCol {
        let data = match &c.data {
            MData::F64(v) => MData::F64(idx.iter().map(|&k| v[k]).collect()),
            MData::F32(v) => MData::F32(idx.iter().map(|&k| v[k]).collect()),
            MData::I64(v) => MData::I64(idx.iter().map(|&k| v[k]).collect()),
            MData::Bool(v) => MData::Bool(idx.iter().map(|&k| v[k]).collect()),
            MData::Str(v) => MData::Str(idx.iter().map(|&k| v[k].clone()).collect()),
        };
        MCol { name: c.name.clone(), data, mask: c.mask.as_ref().map(|m| idx.iter().map(|&k| m[k]).collect()) }
    };
    MTable { len: idx.len(), cols: t.cols.iter().map(pick).collect() }
}

/// `table[name] = column` (replace in place or append).
fn put_column(t: &mut MTable, col: &MCol) {
    match t.cols.iter_mut().find(|c| c.name == col.name) { Some(c) => *c = col.clone(), None => t.cols.push(col.clone()) }
}

/// `args` fields read by `_fit_sequential_secondary`.
#[derive(Clone, Debug)]
pub struct SequentialArgs {
    pub pek_flux_lower_nsigma: Option<f64>,
    /// `float(args.sigma[3])` and `float(args.sigma_gas)`.
    pub sigma3: f64,
    pub sigma_gas: f64,
    pub pek_max_cluster_span: f64,
    pub pek_max_adjacent_distance: f64,
    pub n_mc: i64,
    pub pek_velocity_tolerance: Option<f64>,
    pub pek_dispersion_tolerance: Option<f64>,
    pub pek_velocity_start: String,
    pub pek_np_weighted_halfwidth: f64,
    pub line_group_window_n_sigma: f64,
    pub best_degenerate_n_sigma: f64,
}

/// `_fit_sequential_secondary(wave, gas, err, bad, lsf, stellar, catalog, strong, flag, v, pt, i, hdr, args, only,
/// bounds, intermediate=, direct_names=, skip_intermediate_mc=)` -> (row, pek, printed text). `hdr` supplies
/// CRVAL1/CDELT1 and astropy's strip_header_whitespace; `run` is the run-wide seed resolver.
#[allow(clippy::too_many_arguments)]
pub fn fit_sequential_secondary(wave: &[f64], gas: &[f64], err: &[f64], bad: &[bool], lsf: &[f64], stellar: &[f64], catalog: &MTable,
                                strong: &[bool], flag: &[bool], v: f64, pt: &MTable, i: usize, crval: f64, cdelt: f64,
                                strip_header_whitespace: bool, args: &SequentialArgs, only: bool, bounds: Option<(f64, f64)>,
                                intermediate: bool, direct_names: bool, skip_intermediate_mc: bool, run: &mut crate::rng::RunSeed)
                                -> Result<(MTable, MTable, Vec<String>), String> {
    let ids: Vec<String> = match &catalog.get("id").ok_or("KeyError: 'id'")?.data { MData::Str(v) => v.clone(), _ => return Err("Unsupported: non-text ids".into()) };
    let rest = catalog.get("wl").ok_or("KeyError: 'wl'")?.as_float()?;
    let keys = crate::strong_priority::line_keys(&ids, &rest);
    let blended: Option<Vec<bool>> = match catalog.get("blended") {
        None => None,
        Some(c) => Some(match &c.data { MData::Bool(b) => b.clone(), _ => c.as_float()?.iter().map(|&x| x != 0.0).collect() }),
    };
    let idx: Vec<usize> = (0..rest.len()).filter(|&k| !flag[k] && (!only || strong[k])).collect();
    let mut row = blank_row(pt, i, &keys, "").map_err(table_err)?;
    let mut pek = blank_row(pt, i, &keys, "_pek").map_err(table_err)?;
    let mut printed: Vec<String> = Vec::new();
    if idx.is_empty() { return Ok((row, pek, printed)); }
    let nsig = args.pek_flux_lower_nsigma;
    let cat = take_rows(catalog, &idx);
    let cat_ids: Vec<String> = idx.iter().map(|&k| ids[k].clone()).collect();
    let cat_wl: Vec<f64> = idx.iter().map(|&k| rest[k]).collect();
    let cat_bl: Option<Vec<bool>> = blended.as_ref().map(|b| idx.iter().map(|&k| b[k]).collect());
    let mut window = (v - 33.0, v + 33.0);
    if let Some(b) = bounds { window = (py_max(window.0, b.0), py_min(window.1, b.1)); }
    let sigma_limits = Some((args.sigma3, args.sigma_gas));
    let measure_err = |e: crate::strong_priority::MeasureError| match e {
        crate::strong_priority::MeasureError::Value(s) => format!("ValueError: {s}"),
        crate::strong_priority::MeasureError::LinAlg(s) => format!("LinAlgError: {s}"),
        crate::strong_priority::MeasureError::Unsupported(s) => format!("Unsupported: {s}"),
    };
    let store_fit = |t: &mut MTable, fit: &LinkedResult, columns: &[usize]| -> Result<(), String> {
        let data = StoreData { flux: fit.flux.clone(), e_flux: fit.e_flux.clone(), vel: fit.vel.clone(), e_vel: fit.e_vel.clone(),
                               disp: fit.disp.clone(), e_disp: fit.e_disp.clone(), fbound: fit.fbound.clone() };
        store(t, "_pek", &keys, &data, columns, stellar, wave).map_err(table_err)
    };
    let active: MTable;
    if only {
        let ha: Vec<usize> = (0..rest.len()).filter(|&k| (rest[k] - HALPHA_TC).abs() < 0.05).collect();
        if ha.is_empty() { return Ok((row, pek, printed)); }
        let rha: Vec<f64> = ha.iter().map(|&k| rest[k]).collect();
        let h = linfit(wave, gas, err, bad, lsf, &rha, &[v], &[0], &[], bounds, nsig, sigma_limits).map_err(linked_err)?;
        let Some(anchor) = crate::recipe_ports::kinematics(wave, lsf, &h.vel, &h.disp, 0, rest[ha[0]])? else {
            return Ok((row, pek, printed));
        };
        store_fit(&mut pek, &h, &ha)?;
        let other: Vec<usize> = idx.iter().copied().filter(|&k| (rest[k] - HALPHA_TC).abs() >= 0.05).collect();
        let groups = crate::pek_tools::clusters(&rest, args.pek_max_cluster_span, args.pek_max_adjacent_distance).map_err(|e| format!("{e:?}"))?;
        let residual: Vec<f64> = (0..gas.len()).map(|k| gas[k] - h.model[k]).collect();
        for group in &groups {
            let mut subset: Vec<usize> = other.iter().copied().filter(|k| group.contains(k)).collect();
            subset.sort_unstable();
            subset.dedup();
            if subset.is_empty() { continue; }
            let rs: Vec<f64> = subset.iter().map(|&k| rest[k]).collect();
            let f = linfit(wave, &residual, err, bad, lsf, &rs, &[v], &vec![0; subset.len()], &[(0, anchor)], None, nsig, sigma_limits)
                .map_err(linked_err)?;
            store_fit(&mut pek, &f, &subset)?;
        }
        let mc_lines: Vec<bool> = if skip_intermediate_mc && !intermediate {
            crate::strong_priority::line_keys(&cat_ids, &cat_wl).iter().map(|k| k == "Halpha_6562.85").collect()
        } else { vec![!intermediate] };
        active = np_measure(crval, cdelt, gas, err, bad, stellar, &cat_ids, &cat_wl, cat_bl.as_deref(), anchor.0, args.n_mc, 33.0,
                            &mc_lines, direct_names, strip_header_whitespace, run).map_err(measure_err)?;
    } else {
        active = np_measure(crval, cdelt, gas, err, bad, stellar, &cat_ids, &cat_wl, cat_bl.as_deref(), v, args.n_mc, 33.0,
                            &[!intermediate], direct_names, strip_header_whitespace, run).map_err(measure_err)?;
        let no_pm = blank_row(pt, i, &keys, "_pm").map_err(table_err)?;
        let o = crate::pek_tools::PekOptions {
            lsf_spectrum: Some(vec![lsf.to_vec()]), bad_pixel_mask: Some(vec![bad.to_vec()]),
            velocity_tolerance: args.pek_velocity_tolerance, dispersion_tolerance: args.pek_dispersion_tolerance,
            velocity_start: args.pek_velocity_start.clone(), map_velocity_bounds: Some(vec![[window.0, window.1]]),
            np_weighted_halfwidth: args.pek_np_weighted_halfwidth, max_cluster_span: args.pek_max_cluster_span,
            max_adjacent_distance: args.pek_max_adjacent_distance, strong_members: Some(idx.iter().map(|&k| strong[k]).collect()),
            show_progress: false, flux_lower_nsigma: nsig, sigma_max_kms: Some(args.sigma3), sigma_gas: Some(args.sigma_gas),
            line_window_n_sigma: args.line_group_window_n_sigma, fit_validity_n_sigma: args.best_degenerate_n_sigma,
            ..Default::default()
        };
        let out = crate::pek_tools::fit_pek_rss(&[gas.to_vec()], &[err.to_vec()], &[v], &[0.8], &cat, &no_pm, &active, wave, &o)
            .map_err(|e| format!("{e:?}"))?;
        printed.extend(out.printed);
        for c in &out.result.cols {
            if pek.get(&c.name).is_some() || c.name.starts_with("fbound_") { put_column(&mut pek, c); }
        }
        let groups = crate::pek_tools::clusters(&cat_wl, args.pek_max_cluster_span, args.pek_max_adjacent_distance).map_err(|e| format!("{e:?}"))?;
        for group in &groups {
            let member: Vec<usize> = group.iter().map(|&g| idx[g]).collect();
            let any = member.iter().any(|&k| strong[k]);
            let all = member.iter().all(|&k| strong[k]);
            if any && !all {
                let gids: Vec<String> = member.iter().map(|&k| ids[k].clone()).collect();
                let gwl: Vec<f64> = member.iter().map(|&k| rest[k]).collect();
                let strong_m: Vec<usize> = member.iter().copied().filter(|&k| strong[k]).collect();
                let akeys = crate::strong_priority::line_keys(&strong_m.iter().map(|&k| ids[k].clone()).collect::<Vec<_>>(),
                                                              &strong_m.iter().map(|&k| rest[k]).collect::<Vec<_>>());
                crate::strong_priority::fixed_group_amplitudes(wave, gas, err, lsf, bad, stellar, &gids, &gwl, &akeys, &mut pek, "_pek", nsig)
                    .map_err(|e| format!("{e:?}"))?;
            }
        }
    }
    for c in &active.cols { if row.get(&c.name).is_some() { put_column(&mut row, c); } }
    if only { lock_halpha_only(&mut row, &pek, &keys, strong).map_err(table_err)?; }
    Ok((row, pek, printed))
}

/// `_primary_sequential(wave, gas, error, lsf, stellar, bad, catalog, groups, pm_groups, strong, flag, v, pt, index,
/// hdr, args, old, bounds, elapsed, direct_names=, skip_intermediate_mc=)` -> (row, pm, pek, printed text).
/// `hdr` supplies CRVAL1/CDELT1/CRPIX1 and astropy's strip_header_whitespace; `run` is the run-wide seed resolver
/// and `rng` NumPy's legacy global RandomState (FIT3D). The `elapsed` timers are not reproduced.
#[allow(clippy::too_many_arguments)]
pub fn primary_sequential(wave: &[f64], gas: &[f64], error: &[f64], lsf: &[f64], stellar: &[f64], bad: &[bool], catalog: &MTable,
                          groups: &[Vec<usize>], pm_groups: &[Vec<usize>], strong: &[bool], flag: &[bool], v: f64, index: usize, crval: f64, cdelt: f64,
                          crpix: Option<f64>, strip_header_whitespace: bool, args: &SequentialArgs, pm_args: &crate::pm_clusters::PmClusterArgs,
                          old: (&MTable, &MTable, &MTable), bounds: (f64, f64), direct_names: bool, skip_intermediate_mc: bool,
                          run: &mut crate::rng::RunSeed, rng: &mut crate::rng::LegacyRandomState)
                          -> Result<(MTable, MTable, MTable, Vec<String>), String> {
    let ids: Vec<String> = match &catalog.get("id").ok_or("KeyError: 'id'")?.data { MData::Str(v) => v.clone(), _ => return Err("Unsupported: non-text ids".into()) };
    let wl = catalog.get("wl").ok_or("KeyError: 'wl'")?.as_float()?;
    let blended: Option<Vec<bool>> = match catalog.get("blended") {
        None => None,
        Some(c) => Some(match &c.data { MData::Bool(b) => b.clone(), _ => c.as_float()?.iter().map(|&x| x != 0.0).collect() }),
    };
    let keys = crate::strong_priority::line_keys(&ids, &wl);
    let _ = &keys;
    let (mut row, mut pm, mut pek) = (old.0.clone(), old.1.clone(), old.2.clone());
    let lo = py_max(v - 33.0, bounds.0);
    let hi = py_min(v + 33.0, bounds.1);
    let center = (lo + hi) / 2.0;
    let halfwidth = (hi - lo) / 2.0;
    let mut started = std::time::Instant::now();
    let eligible: Vec<usize> = (0..wl.len()).filter(|&k| !flag[k]).collect();
    let mut mc_lines = vec![true; wl.len()];
    if skip_intermediate_mc {
        for group in groups {
            let s: Vec<bool> = group.iter().map(|&k| strong[k]).collect();
            let f: Vec<bool> = group.iter().map(|&k| flag[k]).collect();
            if crate::local_candidates::np_group_seed::np_group_seed(&s, &f).iter().any(|&x| x != 0) {
                for &k in group { mc_lines[k] = false; }
            }
        }
    }
    let sub_ids: Vec<String> = eligible.iter().map(|&k| ids[k].clone()).collect();
    let sub_wl: Vec<f64> = eligible.iter().map(|&k| wl[k]).collect();
    let sub_bl: Option<Vec<bool>> = blended.as_ref().map(|b| eligible.iter().map(|&k| b[k]).collect());
    let sub_mc: Vec<bool> = eligible.iter().map(|&k| mc_lines[k]).collect();
    let measure_err = |e: crate::strong_priority::MeasureError| match e {
        crate::strong_priority::MeasureError::Value(s) => format!("ValueError: {s}"),
        crate::strong_priority::MeasureError::LinAlg(s) => format!("LinAlgError: {s}"),
        crate::strong_priority::MeasureError::Unsupported(s) => format!("Unsupported: {s}"),
    };
    let active = np_measure(crval, cdelt, gas, error, bad, stellar, &sub_ids, &sub_wl, sub_bl.as_deref(), v, args.n_mc, halfwidth, &sub_mc,
                            direct_names, strip_header_whitespace, run).map_err(measure_err)?;
    for c in &active.cols { if row.get(&c.name).is_some() { put_column(&mut row, c); } }
    crate::stage_timing::fiber_add("primary_NP", started);
    started = std::time::Instant::now();
    crate::strong_priority::measure_np(crval, cdelt, crpix, gas, error, stellar, bad, &ids, &wl, blended.as_deref(), groups, strong, flag, v,
                                       halfwidth, args.n_mc, &mut row, direct_names, strip_header_whitespace, run).map_err(measure_err)?;
    crate::stage_timing::fiber_add("primary_B3", started);
    started = std::time::Instant::now();
    let as_cat = |g: &Vec<usize>| -> (Vec<String>, Vec<f64>) { (g.iter().map(|&k| ids[k].clone()).collect(), g.iter().map(|&k| wl[k]).collect()) };
    let pm_catalog: Vec<(Vec<String>, Vec<f64>)> = pm_groups.iter().map(as_cat).collect();
    let strong_groups: Vec<(Vec<String>, Vec<f64>)> = pm_groups.iter().filter(|g| g.iter().all(|&k| strong[k])).map(as_cat).collect();
    let pmc_err = |e: crate::pm_clusters::PmcError| format!("{e:?}");
    let mut printed: Vec<String> = Vec::new();
    if !strong_groups.is_empty() {
        crate::pm_clusters::fit_rss_pm_clusters_log(wave, gas, error, lsf, stellar, &strong_groups, &mut pm, center / C_KMS, pm_args, Some(halfwidth),
                                                    false, Some(center / C_KMS), Some(bad), None, true, rng, index as i64, &mut printed)
            .map_err(pmc_err)?;
    }
    crate::stage_timing::fiber_add("primary_PM", started);
    started = std::time::Instant::now();
    crate::pm_clusters::fit_primary_pm_log(wave, gas, error, lsf, stellar, bad, &ids, &wl, &pm_catalog, strong, flag, center, halfwidth, pm_args,
                                           args.pek_flux_lower_nsigma, &mut pm, false, rng, index as i64, &mut printed).map_err(pmc_err)?;
    crate::stage_timing::fiber_add("primary_B3", started);
    started = std::time::Instant::now();
    let o = crate::pek_tools::PekOptions {
        lsf_spectrum: Some(vec![lsf.to_vec()]), bad_pixel_mask: Some(vec![bad.to_vec()]),
        velocity_tolerance: args.pek_velocity_tolerance, dispersion_tolerance: args.pek_dispersion_tolerance,
        velocity_start: args.pek_velocity_start.clone(), map_velocity_bounds: Some(vec![[lo, hi]]),
        np_weighted_halfwidth: args.pek_np_weighted_halfwidth, max_cluster_span: args.pek_max_cluster_span,
        max_adjacent_distance: args.pek_max_adjacent_distance, strong_members: Some(strong.to_vec()), excluded_lines: Some(vec![flag.to_vec()]),
        show_progress: false, flux_lower_nsigma: args.pek_flux_lower_nsigma, sigma_max_kms: Some(args.sigma3), sigma_gas: Some(args.sigma_gas),
        line_window_n_sigma: args.line_group_window_n_sigma, fit_validity_n_sigma: args.best_degenerate_n_sigma,
        ..Default::default()
    };
    let fit = crate::pek_tools::fit_pek_rss(&[gas.to_vec()], &[error.to_vec()], &[v], &[0.8], catalog, &pm, &row, wave, &o)
        .map_err(|e| format!("{e:?}"))?;
    printed.extend(fit.printed.iter().cloned());
    for c in &fit.result.cols {
        if pek.get(&c.name).is_some() || c.name.starts_with("fbound_") { put_column(&mut pek, c); }
    }
    crate::stage_timing::fiber_add("primary_PEK", started);
    started = std::time::Instant::now();
    for group in groups {
        let any = group.iter().any(|&k| strong[k]);
        let all = group.iter().all(|&k| strong[k]);
        if any && !all {
            let members: Vec<usize> = group.iter().copied().filter(|&k| !flag[k]).collect();
            let anchors: Vec<usize> = group.iter().copied().filter(|&k| strong[k]).collect();
            let gids: Vec<String> = members.iter().map(|&k| ids[k].clone()).collect();
            let gwl: Vec<f64> = members.iter().map(|&k| wl[k]).collect();
            let akeys = crate::strong_priority::line_keys(&anchors.iter().map(|&k| ids[k].clone()).collect::<Vec<_>>(),
                                                          &anchors.iter().map(|&k| wl[k]).collect::<Vec<_>>());
            crate::strong_priority::fixed_group_amplitudes(wave, gas, error, lsf, bad, stellar, &gids, &gwl, &akeys, &mut pek, "_pek",
                                                           args.pek_flux_lower_nsigma).map_err(|e| format!("{e:?}"))?;
        }
    }
    crate::stage_timing::fiber_add("primary_B3", started);
    Ok((row, pm, pek, printed))
}

/// `args` fields read by `run_two_component` (besides those of `_fit_sequential_secondary`/`fit_rss_pm_clusters`).
#[derive(Clone, Debug)]
pub struct RunTwoArgs<'a> {
    pub seq: SequentialArgs,
    pub pm: crate::pm_clusters::PmClusterArgs,
    /// `args.multicomp_fit_mode`.
    pub multicomp_fit_mode: String,
    /// `args.secondary` and `args.strong_priority` (truth values).
    pub secondary: bool,
    pub strong_priority: bool,
    /// `getattr(args, 'do_pilot_fit', False)`.
    pub do_pilot_fit: Option<crate::dap_models::BoolArg<'a>>,
    /// `str(getattr(args, 'retain_partial', True))`.
    pub retain_partial: String,
    /// `float(args.heii6560_max_ratio)`.
    pub heii6560_max_ratio: f64,
}

/// What `run_two_component` returns, plus its printed text and the `pilot_qa['count']` value.
#[derive(Clone, Debug)]
pub struct RunTwoOut {
    /// `primary_best` ({fibre: BEST row}, insertion order) when no `best_table` is given.
    pub primary_best: Option<Vec<(usize, MTable)>>,
    /// The number of changed primaries when a `best_table` is given.
    pub n_changed: usize,
    /// `{name: rows.finish()}` in insertion order (NP, PM, PEK, BEST).
    pub secondary: Vec<(String, MTable)>,
    pub model: Option<Vec<Vec<f32>>>,
    pub totals: Vec<i64>,
    pub keys: Vec<String>,
    pub pilot_count: i64,
    pub printed: Vec<String>,
}

/// `BestCol` -> MCol; copied `id`/`id_fib` keep the dtype of their source column (the first of NP/PM/PEK
/// that has it); the generated `id_fib` is int64; int8 `fbound_` columns are held as int64.
pub(crate) fn best_to_mtable(b: &crate::dap_models::BestTable, rows: [Option<&MTable>; 3], len: usize) -> MTable {
    use crate::dap_models::BestCol;
    let cols = b.names.iter().zip(&b.cols).map(|(name, c)| {
        let (data, mask) = match c {
            BestCol::Copy(v, m) => {
                let src = rows.iter().flatten().find_map(|t| t.get(name)).map(|c| &c.data);
                let data = match src {
                    Some(MData::F64(_)) => MData::F64(v.clone()),
                    Some(MData::F32(_)) => MData::F32(v.iter().map(|&x| x as f32).collect()),
                    Some(MData::Bool(_)) => MData::Bool(v.iter().map(|&x| x != 0.0).collect()),
                    _ => MData::I64(v.iter().map(|&x| x as i64).collect()),
                };
                (data, m.clone())
            }
            BestCol::CopyText(s) | BestCol::S(s) => (MData::Str(s.clone()), None),
            BestCol::F(v) => (MData::F64(v.clone()), None),
            BestCol::I8(v) => (MData::I64(v.iter().map(|&x| x as i64).collect()), None),
            BestCol::B(v) => (MData::Bool(v.clone()), None),
        };
        MCol { name: name.clone(), data, mask }
    }).collect();
    MTable { len, cols }
}

/// `create_best_emission_model(wave, table)[0]` on an MTable (`np.asarray(column, float)` reads masked data).
fn row_model(wave: &[f64], t: &MTable) -> Result<Vec<f32>, String> {
    let names: Vec<String> = t.cols.iter().map(|c| c.name.clone()).collect();
    let cols: Vec<Vec<f64>> = t.cols.iter().map(|c| match &c.data {
        MData::F64(v) => v.clone(), MData::F32(v) => v.iter().map(|&x| x as f64).collect(),
        MData::I64(v) => v.iter().map(|&x| x as f64).collect(), MData::Bool(v) => v.iter().map(|&x| x as i64 as f64).collect(),
        MData::Str(v) => vec![f64::NAN; v.len()],
    }).collect();
    let mut m = crate::dap_models::create_best_emission_model(wave, &names, &cols, t.len).map_err(|e| match e {
        crate::dap_models::ModelError::Value(s) | crate::dap_models::ModelError::Key(s) => s,
    })?;
    Ok(m.swap_remove(0))
}

fn set_bool(t: &mut MTable, name: &str, v: bool) {
    put_column(t, &MCol { name: name.to_string(), data: MData::Bool(vec![v]), mask: None });
}

/// `dst[key][i] = src[key][0]` (numpy assignment casting into the destination dtype).
fn assign_elem(dst: &mut MCol, i: usize, src: &MCol, fresh: bool) -> Result<(), String> {
    if src.mask.as_ref().is_some_and(|m| m[0]) {
        return match &mut dst.mask {
            Some(m) => { m[i] = true; Ok(()) }
            None => Err(format!("Unsupported: masked element assigned into unmasked column {}", dst.name)),
        };
    }
    let num = |d: &MData| -> Option<f64> {
        match d { MData::F64(v) => Some(v[0]), MData::F32(v) => Some(v[0] as f64), MData::I64(v) => Some(v[0] as f64),
                  MData::Bool(v) => Some(v[0] as i64 as f64), MData::Str(_) => None }
    };
    match (&mut dst.data, &src.data) {
        (MData::I64(o), MData::I64(v)) => o[i] = v[0],
        (MData::I64(o), MData::Bool(v)) => o[i] = v[0] as i64,
        (MData::I64(o), d) => {
            let x = num(d).ok_or("Unsupported: text assigned into a numeric column")?;
            if !x.is_finite() { return Err(format!("Unsupported: non-finite value cast into integer column {}", dst.name)); }
            o[i] = x.trunc() as i64;
        }
        (MData::F64(o), d) => o[i] = num(d).ok_or("Unsupported: text assigned into a numeric column")?,
        (MData::F32(o), d) => o[i] = num(d).ok_or("Unsupported: text assigned into a numeric column")? as f32,
        (MData::Bool(o), d) => o[i] = num(d).ok_or("Unsupported: text assigned into a boolean column")? != 0.0,
        (MData::Str(o), MData::Str(v)) => {
            let w = o.iter().map(|s| s.chars().count()).max().unwrap_or(0);
            if !fresh && v[0].chars().count() > w {
                return Err(format!("Unsupported: text wider than the destination column {}", dst.name));
            }
            o[i] = v[0].clone();
        }
        _ => return Err(format!("Unsupported: number assigned into text column {}", dst.name)),
    }
    if let Some(m) = &mut dst.mask { m[i] = false; }
    Ok(())
}

type FiberResult = (Option<[MTable; 3]>, Option<MTable>, Option<([Option<MTable>; 4], Vec<f32>, f64, bool, i64)>, bool, i64,
                    Option<Vec<i64>>, SubtractQa, bool);

/// `run_two_component(wave, gas, error, lsf, stellar, bad, catalog, strong_cat, pt, hdr, args, primary_tables,
/// velocities, kinds, scores, seeds, el_clusters, bounds, elapsed, best_table=, pilot_qa=, mw_bounds=, fiber_np=,
/// fiber_workers=)`. `pt` and the primary tables are updated in place, as in Python. `el_clusters` are the
/// (ids, wl) of each cluster table. `run` is the run-wide seed resolver and `rng` NumPy's legacy global
/// RandomState. `mem_profile` is `memory_diagnostics.every()` when `memory_diagnostics.enabled()`: the
/// `after_secondary_fiber_{i+1}` reports (Rust buffers, Python line formats) and the `component_loop` pool line.
/// With `fiber_workers > 1` (and at least two fibres) the fibres are fitted in order with their printed text
/// discarded, which equals the forked pool only when every fibre owns its random stream (`fiber_np` with a run
/// seed); otherwise the Python result depends on the scheduling and the call is refused. Timers are not reproduced.
#[allow(clippy::too_many_arguments)]
pub fn run_two_component(wave: &[f64], gas: &[Vec<f64>], error: &[Vec<f64>], lsf: &[Vec<f64>], stellar: &[Vec<f64>], bad: &[Vec<bool>],
                         catalog: &MTable, strong_cat: &MTable, pt: &mut MTable, crval: f64, cdelt: f64, crpix: Option<f64>,
                         strip_header_whitespace: bool, args: &RunTwoArgs, primary_tables: [&mut MTable; 3], velocities: &[Vec<f64>],
                         kinds: &[Vec<bool>], scores: &[Vec<f64>], seeds: &[f64], el_clusters: &[(Vec<String>, Vec<f64>)],
                         bounds: (f64, f64), mut best_table: Option<&mut MTable>, mw_bounds: Option<(f64, f64)>, fiber_np: bool,
                         fiber_workers: i64, mem_profile: Option<usize>, run: &mut crate::rng::RunSeed,
                         rng: &mut crate::rng::LegacyRandomState) -> Result<RunTwoOut, String> {
    use crate::dap_models::LineRef;
    let mut printed: Vec<String> = Vec::new();
    let mut subtraction_qa = SubtractQa::default();
    let ids: Vec<String> = match &catalog.get("id").ok_or("KeyError: 'id'")?.data { MData::Str(v) => v.clone(), _ => return Err("Unsupported: non-text ids".into()) };
    let wl_col = catalog.get("wl").ok_or("KeyError: 'wl'")?;
    let rest = wl_col.as_float()?;
    let keys = crate::strong_priority::line_keys(&ids, &rest);
    let scol = strong_cat.get("wl").ok_or("KeyError: 'wl'")?;
    let strong_wl = scol.as_float()?;
    let strong: Vec<bool> = match (&wl_col.data, &scol.data) {
        (MData::F32(a), MData::F32(b)) => crate::strong_priority::catalog_membership_f32(a, b),
        _ => crate::strong_priority::catalog_membership(&rest, &strong_wl),
    };
    let blended: Option<Vec<bool>> = match catalog.get("blended") {
        None => None,
        Some(c) => Some(match &c.data { MData::Bool(b) => b.clone(), _ => c.as_float()?.iter().map(|&x| x != 0.0).collect() }),
    };
    let lines: Vec<LineRef> = ids.iter().zip(&rest).map(|(id, &wl)| LineRef { id: id.clone(), wl }).collect();
    let groups = crate::pek_tools::clusters(&rest, args.seq.pek_max_cluster_span, args.seq.pek_max_adjacent_distance)
        .map_err(|e| format!("{e:?}"))?;
    let mut index = std::collections::HashMap::new();
    for (k, key) in keys.iter().enumerate() { index.insert(key.clone(), k); }
    let mut pm_groups: Vec<Vec<usize>> = Vec::new();
    for (gid, gwl) in el_clusters {
        let mut g = Vec::new();
        for key in crate::strong_priority::line_keys(gid, gwl) { g.push(*index.get(&key).ok_or(format!("KeyError: '{key}'"))?); }
        pm_groups.push(g);
    }
    let joint = args.multicomp_fit_mode == "joint";
    let skip_intermediate_mc = fiber_np && args.secondary && !joint;
    let do_pilot_fit = crate::dap_models::resolve_pilot_fit(args.do_pilot_fit.clone())?;
    let mut pilot_count = 0i64;
    let retain_partial = args.retain_partial.to_lowercase() == "true";
    let ratio = args.heii6560_max_ratio;
    let priority = args.strong_priority || args.secondary;
    let nf = pt.len;
    let nl = rest.len();
    let mut detected = vec![false; nf];
    let mut second_velocity = vec![f64::NAN; nf];
    let mut second_only = vec![false; nf];
    let mut nlines = vec![0i64; nf];
    let mut fallback_rows = vec![false; nf];
    let mut mw_component = vec![0i64; nf];
    let mut primary_best: Option<Vec<(usize, MTable)>> = if best_table.is_none() { Some(Vec::new()) } else { None };
    let mut n_changed = 0usize;
    let mut secondary_tables: Vec<(String, crate::table_accumulator::TableAccumulator)> = Vec::new();
    let mut model: Option<Vec<Vec<f32>>> = if args.secondary { Some(vec![vec![0.0f32; wave.len()]; gas.len()]) } else { None };
    let mut totals = vec![0i64; nl];
    let suffixes = ["", "_pm", "_pek"];
    let sigma_limits = (args.seq.sigma3, args.seq.sigma_gas);
    let [pt0, pt1, pt2] = primary_tables;
    let mut primary_tables: [&mut MTable; 3] = [pt0, pt1, pt2];
    let c_kms = C_KMS;
    let k_window = (-2.0 * 0.1f64.ln()).sqrt();

    if fiber_workers != 1 && nf >= 2 {
        if fiber_workers < 1 { return Err("ValueError: max_workers must be greater than 0".into()); }
        if !(fiber_np && run.0.is_some()) {
            return Err("Unsupported: fiber_workers > 1 without per-fibre random streams (schedule-dependent in Python)".into());
        }
    }
    let quiet = fiber_workers != 1 && nf >= 2;

    // fit_seeded_fiber(i): reads row i of the primary tables and the fibre's own random stream; returns the result,
    // the fibre's printed lines and its `timing` dictionary
    let fit_seeded = |i: usize, tables: [&MTable; 3], run: &mut crate::rng::RunSeed, rng: &mut crate::rng::LegacyRandomState|
        -> (Result<FiberResult, String>, Vec<String>, Vec<(&'static str, f64)>) {
        let saved = if fiber_np { run.enter_fiber(3, i as u32, rng) } else { None };
        let mut fprinted: Vec<String> = Vec::new();
        crate::stage_timing::fiber_begin();
        let result: Result<FiberResult, String> = (|| {
            let mut counts = SubtractQa::default();
            let inst = &lsf[i];
            let (p, s, only, fallback, identity, fit_bounds) = crate::component_pairs::primary_component_choice(
                &velocities[i], &kinds[i], &scores[i], seeds[i], wave, inst, bounds, mw_bounds)?;
            let pair = args.secondary && s.is_finite();
            let secondary_bounds = if identity == 2 { mw_bounds } else { None };
            if keep_preliminary_primary(p, pair, fallback) {
                let mut rows: [MTable; 3] = std::array::from_fn(|k| take_rows(tables[k], &[i]));
                let flag = vec![false; nl];
                let started = std::time::Instant::now();
                let mut changed = false;
                for (k, suffix) in suffixes.iter().enumerate() {
                    changed |= crate::strong_priority::heii_ratio_limit(&rows[k], suffix, ratio)?.iter().any(|&b| b);
                    changed |= remove_outside_prior(&mut rows[k], &keys, suffix, fit_bounds).map_err(table_err)?;
                }
                let best0 = if changed {
                    let [r0, r1, r2] = &mut rows;
                    let b = best(wave, &gas[i], &error[i], &bad[i], &lines, &pm_groups, &flag, [Some(r0), Some(r1), Some(r2)], ratio, priority, retain_partial)?;
                    Some(best_to_mtable(&b, [Some(&rows[0]), Some(&rows[1]), Some(&rows[2])], 1))
                } else { None };
                crate::stage_timing::fiber_add("fallback_BEST_and_limits", started);
                return Ok((if changed { Some(rows) } else { None }, best0, None, fallback, identity, None, counts, false));
            }
            let mut flags: [Vec<bool>; 2] = [vec![false; nl], vec![false; nl]];
            let weak_idx: Vec<usize> = (0..nl).filter(|&k| !strong[k]).collect();
            let weak_rest: Vec<f64> = weak_idx.iter().map(|&k| rest[k]).collect();
            for (c, &v) in [p, s].iter().enumerate() {
                let f = crate::local_candidates::blend_flags::blend_flags(wave, inst, &weak_rest, &strong_wl, v, &velocities[i]);
                for (q, &k) in weak_idx.iter().enumerate() { flags[c][k] = f[q] != 0; }
            }
            let mut blend_counts: Vec<i64> = flags[0].iter().map(|&b| b as i64).collect();
            if pair { for k in 0..nl { blend_counts[k] += flags[1][k] as i64; } }
            let joint_pair = pair && joint && !fallback;
            let p_bad = &bad[i];
            let s_bad = &bad[i];
            let mut p_error: Vec<f64> = error[i].clone();
            let mut s_error: Vec<f64> = error[i].clone();
            let mut overlap: Option<Vec<bool>> = None;
            let mut pilot = false;
            let best0_input: Vec<f64>;
            let mut best1_input: Vec<f64> = Vec::new();
            let mut rows0: [MTable; 3];
            let mut rows1: [Option<MTable>; 3] = [None, None, None];
            if joint_pair {
                let mut dr: Vec<[MTable; 2]> = Vec::new();
                for suffix in suffixes { dr.push([blank_row(pt, i, &keys, suffix).map_err(table_err)?, blank_row(pt, i, &keys, suffix).map_err(table_err)?]); }
                {
                    let [a, b] = &mut dr[1];
                    linked_clusters(wave, &gas[i], &error[i], &bad[i], inst, &stellar[i], &ids, &rest, &pm_groups, &strong, [&flags[0], &flags[1]],
                                    &[p, s], [a, b], "_pm", only, Some(bounds), Some(sigma_limits))?;
                }
                {
                    let [a, b] = &mut dr[2];
                    linked_clusters(wave, &gas[i], &error[i], &bad[i], inst, &stellar[i], &ids, &rest, &groups, &strong, [&flags[0], &flags[1]],
                                    &[p, s], [a, b], "_pek", only, Some(bounds), Some(sigma_limits))?;
                }
                let joint_started = std::time::Instant::now();
                let mut ov = vec![false; keys.len()];
                for (c, &v) in [p, s].iter().enumerate() {
                    let other = 1 - c;
                    let mut other_pek = dr[2][other].clone();
                    for col in other_pek.cols.iter_mut() {
                        if col.name.ends_with("_pek") { col.name = format!("{}_best", &col.name[..col.name.len() - 4]); }
                    }
                    let om = row_model(wave, &other_pek)?;
                    let residual: Vec<f64> = gas[i].iter().zip(&om).map(|(&g, &m)| g - m as f64).collect();
                    for group in &groups {
                        for &j in group {
                            if flags[c][j] || (c == 1 && only && !strong[j]) { continue; }
                            let center = rest[j] * (1.0 + v / c_kms);
                            let other_v = [s, p][c];
                            let other_c = rest[j] * (1.0 + other_v / c_kms);
                            let own_masks: Vec<bool> = wave.iter().map(|&w| (w - center).abs() > (w - other_c).abs()).collect();
                            let width = crate::npcompat::np_interp(&[center], wave, inst)[0].hypot(center * 30.0 / c_kms);
                            let other_w = crate::npcompat::np_interp(&[other_c], wave, inst)[0].hypot(other_c * 30.0 / c_kms);
                            let any = wave.iter().enumerate().any(|(k, &w)| (w - center).abs() < k_window * width
                                                                  && (w - other_c).abs() < k_window * other_w && !bad[i][k]);
                            ov[j] |= any;
                            let mut v_window = v;
                            if group.iter().any(|&k| strong[k]) && !strong[j] {
                                let names: Vec<String> = group.iter().filter(|&&k| strong[k]).map(|&k| keys[k].clone()).collect();
                                let (w, _) = crate::pek_tools::weighted_np_velocity(&dr[0][c], &names, None).map_err(|e| format!("{e:?}"))?;
                                if w[0].is_finite() { v_window = w[0]; }
                            }
                            let mbad: Vec<bool> = bad[i].iter().zip(&own_masks).map(|(&a, &b)| a | b).collect();
                            let bl = blended.as_ref().map(|b| vec![b[j]]);
                            let np_one = np_measure(crval, cdelt, &residual, &error[i], &mbad, &stellar[i], &ids[j..j + 1], &rest[j..j + 1],
                                                    bl.as_deref(), v_window, args.seq.n_mc, 33.0, &[true], fiber_np, strip_header_whitespace, run)
                                .map_err(|e| match e {
                                    crate::strong_priority::MeasureError::Value(s) => format!("ValueError: {s}"),
                                    crate::strong_priority::MeasureError::LinAlg(s) => format!("LinAlgError: {s}"),
                                    crate::strong_priority::MeasureError::Unsupported(s) => format!("Unsupported: {s}"),
                                })?;
                            for col in &np_one.cols { put_column(&mut dr[0][c], col); }
                        }
                    }
                }
                crate::stage_timing::fiber_add("joint_NP", joint_started);
                overlap = Some(ov);
                let [d0, d1, d2] = <[[MTable; 2]; 3]>::try_from(dr).map_err(|_| "internal")?;
                let [n0, n1] = d0; let [m0, m1] = d1; let [k0, k1] = d2;
                rows0 = [n0, m0, k0];
                let (mut np1, pm1, pek1) = (n1, m1, k1);
                if only { lock_halpha_only(&mut np1, &pek1, &keys, &strong).map_err(table_err)?; }
                let m_a = row_model(wave, &as_best_model(&rows0[2], "_pek").map_err(table_err)?)?;
                best1_input = gas[i].iter().zip(&m_a).map(|(&g, &m)| g - m as f64).collect();
                let m_b = row_model(wave, &as_best_model(&pek1, "_pek").map_err(table_err)?)?;
                best0_input = gas[i].iter().zip(&m_b).map(|(&g, &m)| g - m as f64).collect();
                rows1 = [Some(np1), Some(pm1), Some(pek1)];
            } else {
                let mut b0 = gas[i].clone();
                if pair && do_pilot_fit {
                    pilot = true;
                    let (mut initial_np, mut initial_pek, pr) = fit_sequential_secondary(
                        wave, &gas[i], &error[i], s_bad, inst, &stellar[i], catalog, &strong, &flags[1], s, pt, i, crval, cdelt,
                        strip_header_whitespace, &args.seq, only, secondary_bounds, skip_intermediate_mc, fiber_np, false, run)?;
                    fprinted.extend(pr);
                    if let Some(sb) = secondary_bounds {
                        remove_outside_prior(&mut initial_np, &keys, "", sb).map_err(table_err)?;
                        remove_outside_prior(&mut initial_pek, &keys, "_pek", sb).map_err(table_err)?;
                    }
                    let excluded: Vec<bool> = (0..nl).map(|k| flags[1][k] | (only && !strong[k])).collect();
                    let ib = best(wave, &gas[i], &error[i], s_bad, &lines, &pm_groups, &excluded, [Some(&mut initial_np), None, Some(&mut initial_pek)],
                                  ratio, priority, retain_partial)?;
                    let initial_best = best_to_mtable(&ib, [Some(&initial_np), None, Some(&initial_pek)], 1);
                    let (r, e) = subtract_component(wave, &gas[i], &error[i], p_bad, &initial_best, &keys, &groups, Some(&mut counts))?;
                    b0 = r;
                    p_error = e;
                }
                best0_input = b0;
                let old: [MTable; 3] = std::array::from_fn(|k| take_rows(tables[k], &[i]));
                let (r, m, k, pr) = primary_sequential(wave, &best0_input, &p_error, inst, &stellar[i], p_bad, catalog, &groups, &pm_groups, &strong,
                                                       &flags[0], p, i, crval, cdelt, crpix, strip_header_whitespace, &args.seq, &args.pm,
                                                       (&old[0], &old[1], &old[2]), fit_bounds, fiber_np, skip_intermediate_mc, run, rng)?;
                fprinted.extend(pr);
                rows0 = [r, m, k];
            }
            let best_started = std::time::Instant::now();
            for (k, suffix) in suffixes.iter().enumerate() {
                remove_outside_prior(&mut rows0[k], &keys, suffix, fit_bounds).map_err(table_err)?;
            }
            let b0 = {
                let [r0, r1, r2] = &mut rows0;
                best(wave, &best0_input, &p_error, p_bad, &lines, &pm_groups, &flags[0], [Some(r0), Some(r1), Some(r2)], ratio, priority, retain_partial)?
            };
            crate::stage_timing::fiber_add("primary_BEST", best_started);
            let mut best0 = best_to_mtable(&b0, [Some(&rows0[0]), Some(&rows0[1]), Some(&rows0[2])], 1);
            for j in (0..nl).filter(|&j| !strong[j]) { set_bool(&mut best0, &format!("blend_{}", keys[j]), flags[0][j]); }
            if !pair {
                return Ok((Some(rows0), Some(best0), None, fallback, identity, Some(blend_counts), counts, pilot));
            }
            let secondary_started = std::time::Instant::now();
            if !joint_pair {
                let (r, e) = subtract_component(wave, &gas[i], &error[i], s_bad, &best0, &keys, &groups, Some(&mut counts))?;
                best1_input = r;
                s_error = e;
                let (np_second, pek_second, pr) = fit_sequential_secondary(
                    wave, &best1_input, &s_error, s_bad, inst, &stellar[i], catalog, &strong, &flags[1], s, pt, i, crval, cdelt,
                    strip_header_whitespace, &args.seq, only, secondary_bounds, false, fiber_np, skip_intermediate_mc, run)?;
                fprinted.extend(pr);
                let pm_second = if joint { Some(blank_row(pt, i, &keys, "_pm").map_err(table_err)?) } else { None };
                rows1 = [Some(np_second), pm_second, Some(pek_second)];
            }
            if let Some(sb) = secondary_bounds {
                for (k, suffix) in suffixes.iter().enumerate() {
                    if let Some(t) = rows1[k].as_mut() { remove_outside_prior(t, &keys, suffix, sb).map_err(table_err)?; }
                }
            }
            let suppressed: Vec<bool> = (0..nl).map(|k| flags[1][k] | (only && !strong[k])).collect();
            let mut b1 = {
                let [r0, r1, r2] = &mut rows1;
                best(wave, &best1_input, &s_error, s_bad, &lines, &pm_groups, &suppressed, [r0.as_mut(), r1.as_mut(), r2.as_mut()], ratio, priority, retain_partial)?
            };
            let ha = b1.names.iter().position(|n| n == "flux_Halpha_6562.85_best");
            if only {
                if let Some(pos) = ha {
                    let v = match &b1.cols[pos] {
                        crate::dap_models::BestCol::F(v) | crate::dap_models::BestCol::Copy(v, _) => v[0],
                        _ => f64::NAN,
                    };
                    if !v.is_finite() {
                        let singles: Vec<Vec<usize>> = (0..keys.len()).map(|k| vec![k]).collect();
                        let [r0, r1, r2] = &mut rows1;
                        b1 = best(wave, &best1_input, &s_error, s_bad, &lines, &singles, &suppressed, [r0.as_mut(), r1.as_mut(), r2.as_mut()], ratio, priority, false)?;
                    }
                }
            }
            let mut best1 = best_to_mtable(&b1, [rows1[0].as_ref(), rows1[1].as_ref(), rows1[2].as_ref()], 1);
            let fitted_model = row_model(wave, &best1)?;
            let mut detected_lines = 0i64;
            for (j, key) in keys.iter().enumerate() {
                if !strong[j] { set_bool(&mut best1, &format!("blend_{key}"), flags[1][j]); }
                let get0 = |name: &str| -> Result<f64, String> {
                    let c = best1.get(name).ok_or(format!("KeyError: '{name}'"))?;
                    Ok(match &c.data { MData::F64(v) => v[0], MData::F32(v) => v[0] as f64, MData::I64(v) => v[0] as f64,
                                       MData::Bool(v) => v[0] as i64 as f64, MData::Str(_) => return Err("Unsupported: text flux".into()) })
                };
                let (f, e) = (get0(&format!("flux_{key}_best"))?, get0(&format!("e_flux_{key}_best"))?);
                detected_lines += (strong[j] && f.is_finite() && e.is_finite() && e > 0.0 && f >= 3.0 * e) as i64;
                if let (Some(ov), Some(np1)) = (overlap.as_ref(), rows1[0].as_mut()) { set_bool(np1, &format!("np_overlap_{key}"), ov[j]); }
            }
            let [a, b, c] = rows1;
            crate::stage_timing::fiber_add("secondary_loop", secondary_started);
            Ok((Some(rows0), Some(best0), Some(([a, b, c, Some(best1)], fitted_model, s, only, detected_lines)), fallback, identity,
                Some(blend_counts), counts, pilot))
        })();
        if fiber_np { run.exit_fiber(saved, rng); }
        (result, fprinted, crate::stage_timing::fiber_take())
    };
    // ordered pool (quiet): every fibre is fitted from the tables as they were when the pool started, like the
    // forked workers; serially each fibre sees the rows merged before it
    let mut pool_peak_kib = 0i64;
    let mut pooled = if quiet {
        let (run0, rng0) = (run.clone(), rng.clone());
        let tables = [&*primary_tables[0], &*primary_tables[1], &*primary_tables[2]];
        let (rows, peak) = crate::fiber_parallel::ordered_parallel_profiled(nf, fiber_workers as usize, |i| {
            let (mut r, mut g) = (run0.clone(), rng0.clone());
            fit_seeded(i, tables, &mut r, &mut g)
        }, mem_profile.is_some());
        pool_peak_kib = peak;
        Some(rows.into_iter())
    } else { None };
    for i in 0..nf {
        let (result, fprinted, timing) = match pooled.as_mut() {
            Some(it) => it.next().unwrap(),
            None => fit_seeded(i, [&*primary_tables[0], &*primary_tables[1], &*primary_tables[2]], run, rng),
        };
        let (rows, best_row, secondary_result, fallback, identity, blend_counts, counts, pilot) = result?;
        crate::stage_timing::fiber_merge_from(timing);
        if !quiet { printed.extend(fprinted); }
        if let Some((text, end)) = crate::pek_tools::print_progress_bar(i as i64, nf as i64, "Stage 1 gas-component fits", 40) {
            printed.push(format!("{text}{end}"));
        }
        fallback_rows[i] = fallback;
        mw_component[i] = identity;
        pilot_count += pilot as i64;
        subtraction_qa.lines_missing_errors += counts.lines_missing_errors;
        subtraction_qa.pek_diagonal_groups += counts.pek_diagonal_groups;
        if let Some(bc) = blend_counts { for k in 0..nl { totals[k] += bc[k]; } }
        if let Some(rows) = rows {
            for (dst, src) in primary_tables.iter_mut().zip(rows.iter()) {
                for col in &src.cols {
                    let fresh = dst.get(&col.name).is_none();
                    if fresh {
                        let n = dst.len;
                        let data = match &col.data {
                            MData::F64(_) => MData::F64(vec![0.0; n]), MData::F32(_) => MData::F32(vec![0.0; n]),
                            MData::I64(_) => MData::I64(vec![0; n]), MData::Bool(_) => MData::Bool(vec![false; n]),
                            MData::Str(_) => MData::Str(vec![String::new(); n]),
                        };
                        dst.cols.push(MCol { name: col.name.clone(), data, mask: None });
                    }
                    let d = dst.cols.iter_mut().find(|c| c.name == col.name).unwrap();
                    assign_elem(d, i, col, fresh)?;
                }
            }
            let row = best_row.ok_or("internal: missing BEST row")?;
            match best_table.as_deref_mut() {
                None => primary_best.as_mut().unwrap().push((i, row)),
                Some(t) => copy_primary_best(t, i, &row).map_err(table_err)?,
            }
            n_changed += 1;
        }
        let Some((srows, fitted_model, second, only, detected_lines)) = secondary_result else { continue };
        detected[i] = true;
        second_velocity[i] = second;
        second_only[i] = only;
        if let Some(m) = model.as_mut() { m[i] = fitted_model; }
        nlines[i] = detected_lines;
        for (name, row) in ["NP", "PM", "PEK", "BEST"].iter().zip(srows) {
            let Some(mut row) = row else { continue };
            if let Some(fc) = pt.get("fiberid") {
                if row.get("fiberid").is_none() {
                    let one = take_rows(&MTable { len: pt.len, cols: vec![fc.clone()] }, &[i]);
                    row.cols.push(one.cols[0].clone());
                }
            }
            if !secondary_tables.iter().any(|(n, _)| n == name) {
                secondary_tables.push((name.to_string(), crate::table_accumulator::TableAccumulator::new(8)?));
            }
            secondary_tables.iter_mut().find(|(n, _)| n == name).unwrap().1.append(row)?;
        }
        if let Some(every) = mem_profile {
            let rows_now = secondary_tables.iter().find(|(n, _)| n == "BEST").ok_or("KeyError: 'BEST'")?.1.memory_summary().rows;
            if rows_now % every == 0 {
                use crate::memory_diagnostics::{report_lines, Obj, Proc, Seq};
                let sm = match &model { Some(m) => Obj::array(&[m.len(), m.first().map_or(0, |r| r.len())], "float32"), None => Obj::Opaque };
                let lists: Vec<(&str, Seq)> = secondary_tables.iter().map(|(n, acc)| (n.as_str(), Seq::Acc(acc))).collect();
                for l in report_lines(&format!("after_secondary_fiber_{}", i + 1), &Proc::now()?, &[("secondary_model", sm)], &lists, None) {
                    printed.push(format!("{l}\n"));
                }
            }
        }
    }
    if mem_profile.is_some() && quiet {
        printed.push(format!("# MEM component_loop: sampled parent + worker peak PSS={:.1} MiB\n", pool_peak_kib as f64 / 1024.0));
    }
    if args.secondary && !joint {
        printed.push(format!("# Component subtraction: {} line uses with incomplete errors; {} PEK group uses with diagonal covariance fallback\n",
                             subtraction_qa.lines_missing_errors, subtraction_qa.pek_diagonal_groups));
    }
    let col = |name: &str, data: MData| MCol { name: name.to_string(), data, mask: None };
    if mw_bounds.is_some() { put_column(pt, &col("MWCOMP", MData::I64(mw_component))); }
    put_column(pt, &col("primary_seed_fallback", MData::Bool(fallback_rows)));
    if args.secondary {
        put_column(pt, &col("second", MData::Bool(detected)));
        put_column(pt, &col("second_vel_det", MData::F64(second_velocity)));
        put_column(pt, &col("second_halpha_only", MData::Bool(second_only)));
        put_column(pt, &col("second_nlines", MData::I64(nlines)));
    }
    let mut secondary = Vec::new();
    for (name, mut acc) in secondary_tables { secondary.push((name, acc.finish()?)); }
    Ok(RunTwoOut { primary_best, n_changed, secondary, model, totals, keys, pilot_count, printed })
}


/// Result of `mw_lsr_outside`: `np.nan` (no finite heliocentric correction) or an integer count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MwLsr { NaN, Count(i64) }

/// NumPy `np.floor_divide` for float64 (`npy_divmod`: fmod, the sign fix-up, then floor with the 0.5 guard).
fn np_floor_divide(a: f64, b: f64) -> f64 {
    if b == 0.0 { return a / b; }
    let mut m = a % b;
    let mut div = (a - m) / b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) { m += b; div -= 1.0; }
    }
    let _ = m;
    if div != 0.0 {
        let mut f = div.floor();
        if div - f > 0.5 { f += 1.0; }
        f
    } else {
        (0.0f64).copysign(a / b)
    }
}

/// astropy `Angle._wrap_at` (in place) for a wrap angle of 360 degrees expressed as `a360` in the angle's unit.
pub(crate) fn wrap_at_360(a: &mut [f64], a360: f64) {
    let wrap_angle = a360;
    let floor = wrap_angle - a360;
    if !a.iter().any(|&x| x < floor || x >= wrap_angle) { return; }
    for x in a.iter_mut() {
        let wraps = np_floor_divide(*x - floor, a360);
        *x -= wraps * a360;
    }
    for x in a.iter_mut() { if *x >= wrap_angle { *x -= a360; } }
    for x in a.iter_mut() { if *x < floor { *x += a360; } }
}

/// astropy 7.2 `SkyCoord(ra, dec, distance=1 kpc, pm=0, radial_velocity=rv).transform_to(LSRK()).radial_velocity`
/// in km/s, reproduced operation by operation: Longitude/Latitude validation, erfa s2p positions, the radial
/// velocity carried in kpc mas / (rad yr) through the unit-vector differential, the hard-coded LSRK velocity
/// offset, erfa p2s for the new base (Longitude wrapped to [0, 2 pi)), the erfa pdp projection and the
/// conversion back to km/s.
pub fn lsrk_radial_velocity(ra: &[f64], dec: &[f64], rv: &[f64]) -> Result<Vec<f64>, String> {
    // astropy unit scales (u.deg -> u.rad; km/s <-> kpc mas / (rad yr)) and the LSRK offset (km/s)
    const DEG: f64 = 0.017453292519943295;
    const F: f64 = 0.2109495265696987;
    const G: f64 = 4.740470463533348;
    const V_OFFSET: [f64; 3] = [0.28999706839034606, -17.317264789717928, 10.00141199546947];
    let mut lon_deg = ra.to_vec();
    wrap_at_360(&mut lon_deg, 360.0);
    if dec.iter().any(|&b| !(-90.0..=90.0).contains(&b)) {
        return Err("ValueError: Latitude angle(s) must be within -90 deg <= angle <= 90 deg".into());
    }
    let n = ra.len();
    let mut lon2 = Vec::with_capacity(n);
    let mut vel = Vec::with_capacity(n);
    let mut pos = Vec::with_capacity(n);
    for q in 0..n {
        let (lon, lat) = (lon_deg[q] * DEG, dec[q] * DEG);
        // erfa s2p(lon, lat, 1 kpc): s2c then r * c
        let cp = lat.cos();
        let p = [1.0 * (lon.cos() * cp), 1.0 * (lon.sin() * cp), 1.0 * lat.sin()];
        // r^ of the input base; (d_distance * 1.0) * r^ converted to kpc mas/(rad yr), then the converted offset
        let (sl, cl, sb, cb) = (lon.sin(), lon.cos(), lat.sin(), lat.cos());
        let e = [cb * cl, cb * sl, sb];
        let v: [f64; 3] = std::array::from_fn(|i| (0.0 + ((rv[q] * 1.0) * e[i]) * F) + V_OFFSET[i] * F);
        // position + 0 au; erfa c2s
        let (x, y, z) = (p[0] + 0.0, p[1] + 0.0, p[2] + 0.0);
        let d2 = x * x + y * y;
        lon2.push(if d2 == 0.0 { 0.0 } else { y.atan2(x) });
        pos.push((z, d2));
        vel.push(v);
    }
    wrap_at_360(&mut lon2, 360.0 * DEG);
    Ok((0..n).map(|q| {
        let (z, d2) = pos[q];
        let lat2 = if z == 0.0 { 0.0 } else { z.atan2(d2.sqrt()) };
        let (s2, c2, so2, co2) = (lat2.sin(), lat2.cos(), lon2[q].sin(), lon2[q].cos());
        let e2 = [c2 * co2 / 1.0, c2 * so2 / 1.0, s2 / 1.0];
        let v = vel[q];
        (v[0] * e2[0] + v[1] * e2[1] + v[2] * e2[2]) * G
    }).collect())
}

/// `mw_lsr_outside(pt, header, velocity)`: the number of valid fibres whose LSRK radial velocity exceeds 100 km/s
/// in absolute value. The heliocentric correction is the first of the header cards 'WAVE HELIORV_SCI', 'HELIORV_SCI', 'HVCOR'
/// (NaN when none is present), looked up in `header` (numeric cards as (keyword, value)); non-numeric cards are not
/// representable.
pub fn mw_lsr_outside(ra: &[f64], dec: &[f64], header: &[(String, f64)], velocity: &[f64]) -> Result<MwLsr, String> {
    let correction = ["WAVE HELIORV_SCI", "HELIORV_SCI", "HVCOR"].iter()
        .find_map(|key| header.iter().find(|(k, _)| k == key).map(|(_, v)| *v)).unwrap_or(f64::NAN);
    let valid: Vec<usize> = (0..velocity.len()).filter(|&k| velocity[k].is_finite() && ra[k].is_finite() && dec[k].is_finite()).collect();
    if !correction.is_finite() { return Ok(MwLsr::NaN); }
    if valid.is_empty() { return Ok(MwLsr::Count(0)); }
    let r: Vec<f64> = valid.iter().map(|&k| ra[k]).collect();
    let d: Vec<f64> = valid.iter().map(|&k| dec[k]).collect();
    let v: Vec<f64> = valid.iter().map(|&k| velocity[k] + correction).collect();
    let lsr = lsrk_radial_velocity(&r, &d, &v)?;
    Ok(MwLsr::Count(lsr.iter().filter(|x| x.abs() > 100.0).count() as i64))
}
