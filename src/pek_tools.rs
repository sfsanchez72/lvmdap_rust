//! `lvmdap.pek_tools` (pinned reference 8d55494), table helpers and the linear PEK solve:
//! `print_progress_bar`, `_line_key`, `_measurement_column`, `_table_value`, `_clusters`,
//! `weighted_np_velocity`, `_catalog_blended`, `add_weighted_np_velocities`, `_pek_weighted_linear_fit`.
//!
//! Tables use the astropy-like model of `crate::strong_priority` (`MTable`). Replicated details: Python
//! `str.strip()` whitespace, the `re` pattern of `_measurement_column` (`$` also matches before one trailing
//! newline), Python index wrapping in `_table_value`, NumPy row reductions (`0 + pairwise`), `np.linalg.norm`
//! (`sqrt(add.reduce(x*x))`), `np.linalg.lstsq(rcond=None)`. `np.argsort` tie order for repeated catalogue
//! wavelengths: replicated via `np_argsort` (D8; formerly refused, D7).
use crate::npcompat::{np_sum, py_format_f};
use crate::strong_priority::{MCol, MData, MTable};
use crate::synthesis::np_lstsq;

pub const C: f64 = 299792.458;
pub const FIELDS: [&str; 8] = ["flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW"];

#[derive(Debug, Clone, PartialEq)]
pub enum PekError {
    Value(String),
    LinAlg(String),
    Unsupported(String),
}
use PekError::*;

fn py_space(c: char) -> bool { c.is_whitespace() || ('\x1c'..='\x1f').contains(&c) }

/// Python `str.strip()`.
pub fn py_strip(s: &str) -> &str { s.trim_matches(py_space) }

/// Python `float(str)` for the literals the tables can hold (underscore literals refused).
fn py_float_str(s: &str) -> Result<f64, ()> {
    let t = py_strip(s);
    if t.contains('_') { return Err(()); }
    t.parse::<f64>().map_err(|_| ())
}

/// `print_progress_bar(i, total, label, bar_width)`: the printed text and its `end` (None when nothing is
/// printed).
pub fn print_progress_bar(i: i64, total: i64, label: &str, bar_width: i64) -> Option<(String, &'static str)> {
    if total <= 0 { return None; }
    let x = (i + 1) as f64 / total as f64;
    let fraction = if x < 1.0 { x } else { 1.0 };
    let percent = 100.0 * fraction;
    let filled = (bar_width as f64 * fraction).trunc() as i64;
    let bar = "█".repeat(filled.max(0) as usize) + &"░".repeat((bar_width - filled).max(0) as usize);
    let p = py_format_f(percent, 1);
    let text = format!("\r### {label}: |{bar}| {p:>5}% ({}/{total})", i + 1);
    Some((text, if i + 1 >= total { "\n" } else { "" }))
}

/// `_line_key(line)`: `f"{str(name).strip()}_{float(wl):.2f}"` (bytes names are decoded by the caller).
pub fn line_key(name: &str, wl: f64) -> String { format!("{}_{}", py_strip(name), py_format_f(wl, 2)) }

/// Match `^{field}_{prefix}_(\d+(?:\.\d+)?){suffix}$` with Python `re` semantics; returns the number text.
fn pattern_number<'a>(name: &'a str, field: &str, prefix: &str, suffix: &str) -> Result<Option<&'a str>, PekError> {
    // `$` matches at the end or before a single trailing newline
    let body = name.strip_suffix('\n').unwrap_or(name);
    for candidate in [name, body] {
        let head = format!("{field}_{prefix}_");
        let Some(rest) = candidate.strip_prefix(head.as_str()) else { continue };
        let Some(mid) = rest.strip_suffix(suffix) else { continue };
        if mid.chars().any(|c| !c.is_ascii() && c.is_numeric()) {
            return Err(Unsupported("non-ASCII digits in a measurement column name".into()));
        }
        let ok = match mid.split_once('.') {
            None => !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_digit()),
            Some((a, b)) => !a.is_empty() && !b.is_empty() && a.bytes().all(|x| x.is_ascii_digit())
                && b.bytes().all(|x| x.is_ascii_digit()),
        };
        if ok { return Ok(Some(mid)); }
    }
    Ok(None)
}

/// `_measurement_column(tab, field, linekey, suffix)`.
pub fn measurement_column<'a>(tab: Option<&'a MTable>, field: &str, linekey: &str, suffix: &str)
                              -> Result<Option<&'a MCol>, PekError> {
    let Some(tab) = tab else { return Ok(None) };
    let key = format!("{field}_{linekey}{suffix}");
    if let Some(c) = tab.get(&key) { return Ok(Some(c)); }
    let Some((prefix, w)) = linekey.rsplit_once('_') else {
        return Err(Value("not enough values to unpack (expected 2, got 1)".into()));
    };
    let mut candidates = vec![];
    for c in &tab.cols {
        if let Some(num) = pattern_number(&c.name, field, prefix, suffix)? {
            let a: f64 = num.parse().unwrap();
            let b = py_float_str(w).map_err(|_| Value(format!("could not convert string to float: {}",
                                                                crate::dap_models::py_repr_str(w))))?;
            if (a - b).abs() < 0.004 { candidates.push(c); }
        }
    }
    Ok(if candidates.len() == 1 { Some(candidates[0]) } else { None })
}

/// `_table_value(tab, i, field, linekey, suffix, default)`.
pub fn table_value(tab: Option<&MTable>, i: i64, field: &str, linekey: &str, suffix: &str, default: f64)
                   -> Result<f64, PekError> {
    let Some(col) = measurement_column(tab, field, linekey, suffix)? else { return Ok(default) };
    let n = tab.unwrap().len as i64;
    let j = if i < 0 { i + n } else { i };
    if j < 0 || j >= n { return Ok(default); }
    let j = j as usize;
    if col.mask.as_ref().is_some_and(|m| m[j]) { return Ok(default); }
    let v = match &col.data {
        MData::F64(v) => v[j],
        MData::F32(v) => v[j] as f64,
        MData::I64(v) => v[j] as f64,
        MData::Bool(v) => v[j] as i32 as f64,
        MData::Str(v) => match py_float_str(&v[j]) { Ok(x) => x, Err(()) => return Ok(default) },
    };
    Ok(if v.is_finite() { v } else { default })
}

/// `np.argsort(waves)` (default kind, float64): NumPy 2.3.5 AVX2 tie order, NaN last (D8; formerly refused, D7).
fn argsort(waves: &[f64]) -> Result<Vec<usize>, PekError> {
    Ok(crate::np_argsort::np_argsort_f64(waves))
}

/// `_clusters(tab_el, max_span, max_gap)` on the catalogue wavelengths (`np.asarray(tab_el['wl'], float)`).
pub fn clusters(waves: &[f64], max_span: f64, max_gap: f64) -> Result<Vec<Vec<usize>>, PekError> {
    let order = argsort(waves)?;
    let mut groups = vec![];
    let mut group: Vec<usize> = vec![];
    for k in order {
        if !group.is_empty() && (waves[k] - waves[group[0]] > max_span || waves[k] - waves[*group.last().unwrap()] > max_gap) {
            groups.push(std::mem::take(&mut group));
        }
        group.push(k);
    }
    if !group.is_empty() { groups.push(group); }
    Ok(groups)
}

fn column_float(col: &MCol) -> Result<Vec<f64>, PekError> { col.as_float().map_err(Unsupported) }

/// `weighted_np_velocity(tab_np, names, blended=None)` -> (mean, error) per row.
pub fn weighted_np_velocity(tab: &MTable, names: &[String], blended: Option<&[bool]>)
                            -> Result<(Vec<f64>, Vec<f64>), PekError> {
    if names.is_empty() { return Err(Value("need at least one array to concatenate".into())); }
    let n = tab.len;
    let k = names.len();
    let measurements = |field: &str| -> Result<Vec<f64>, PekError> {
        let mut m = vec![f64::NAN; n * k];
        for (j, name) in names.iter().enumerate() {
            if let Some(col) = measurement_column(Some(tab), field, name, "")? {
                let v = column_float(col)?;
                for r in 0..n { m[r * k + j] = v[r]; }
            }
        }
        Ok(m)
    };
    let flux = measurements("flux")?;
    let e_flux = measurements("e_flux")?;
    let vel = measurements("vel")?;
    let e_vel = measurements("e_vel")?;
    if let Some(b) = blended {
        if b.len() != k { return Err(Unsupported("blended flags broadcast to the line names".into())); }
    }
    let mut mean = vec![f64::NAN; n];
    let mut error = vec![f64::NAN; n];
    for r in 0..n {
        let s = r * k..(r + 1) * k;
        let eligible: Vec<bool> = s.clone().map(|q| {
            let ok = flux[q].is_finite() && e_flux[q].is_finite() && e_flux[q] > 0.0 && flux[q] >= 3.0 * e_flux[q]
                && vel[q].is_finite();
            ok && !blended.is_some_and(|b| b[q - r * k])
        }).collect();
        let weights: Vec<f64> = s.clone().zip(&eligible).map(|(q, &e)| if e { flux[q] } else { 0.0 }).collect();
        let total = np_sum(&weights);
        if !(total > 0.0) { continue; }
        let wv: Vec<f64> = s.clone().zip(&eligible).zip(&weights).map(|((q, &e), &w)| w * if e { vel[q] } else { 0.0 }).collect();
        mean[r] = np_sum(&wv) / total;
        let valid: Vec<bool> = s.clone().map(|q| e_vel[q].is_finite() && e_vel[q] >= 0.0).collect();
        let known = eligible.iter().zip(&valid).all(|(&e, &v)| !e || v);
        if known {
            let we: Vec<f64> = s.clone().zip(&valid).zip(&weights).map(|((q, &v), &w)| w * if v { e_vel[q] } else { 0.0 }).collect();
            let sq: Vec<f64> = we.iter().map(|x| x * x).collect();
            error[r] = np_sum(&sq).sqrt() / total;
        }
    }
    Ok((mean, error))
}

/// `_catalog_blended(tab_el)`.
pub fn catalog_blended(cat: &MTable) -> Result<Vec<bool>, PekError> {
    let Some(col) = cat.get("blended") else { return Ok(vec![false; cat.len]) };
    let v: Vec<bool> = match &col.data {
        MData::Bool(v) => v.clone(),
        MData::F64(v) => v.iter().map(|&x| x != 0.0).collect(),
        MData::F32(v) => v.iter().map(|&x| x != 0.0).collect(),
        MData::I64(v) => v.iter().map(|&x| x != 0).collect(),
        MData::Str(_) => return Err(Unsupported("text 'blended' column".into())),
    };
    Ok(match &col.mask { Some(m) => v.iter().zip(m).map(|(&x, &b)| x && !b).collect(), None => v })
}

/// `add_weighted_np_velocities(tab_np, tab_el, max_cluster_span, max_adjacent_distance)`; the catalogue is given
/// as its `id` strings, `wl` values (as float) and table (for `blended`).
pub fn add_weighted_np_velocities(tab_np: &mut MTable, ids: &[String], waves: &[f64], cat: &MTable, max_span: f64,
                                  max_gap: f64) -> Result<(), PekError> {
    let line_names: Vec<String> = ids.iter().zip(waves).map(|(n, &w)| line_key(n, w)).collect();
    let blended = catalog_blended(cat)?;
    for group in clusters(waves, max_span, max_gap)? {
        let names: Vec<String> = group.iter().map(|&k| line_names[k].clone()).collect();
        let b: Vec<bool> = group.iter().map(|&k| blended[k]).collect();
        let (velocity, error) = weighted_np_velocity(tab_np, &names, Some(&b))?;
        for name in &names {
            tab_np.set_column(&format!("vel_w_{name}"), MData::F64(velocity.clone()));
            tab_np.set_column(&format!("e_vel_w_{name}"), MData::F64(error.clone()));
        }
    }
    Ok(())
}

/// `_pek_weighted_linear_fit(x, y, ey, rest, inst, velocity, intrinsic_var_ref, reference_wavelength)` ->
/// (coefficients, rank, design row-major (len(x), len(rest))).
#[allow(clippy::too_many_arguments)]
pub fn pek_weighted_linear_fit(x: &[f64], y: &[f64], ey: &[f64], rest: &[f64], inst: &[f64], velocity: f64,
                               intrinsic_var_ref: f64, reference_wavelength: f64)
                               -> Result<(Vec<f64>, i64, Vec<f64>), PekError> {
    let (m, k) = (x.len(), rest.len());
    let root2pi = (2.0 * std::f64::consts::PI).sqrt();
    let sig: Vec<f64> = rest.iter().zip(inst).map(|(&r, &l)| {
        let t = r / reference_wavelength;
        (intrinsic_var_ref * (t * t) + l * l).sqrt()
    }).collect();
    let centers: Vec<f64> = rest.iter().map(|&r| r * (1.0 + velocity / C)).collect();
    let mut design = vec![0.0; m * k];
    for i in 0..m {
        for j in 0..k {
            let dx = (x[i] - centers[j]) / sig[j];
            design[i * k + j] = (-0.5 * (dx * dx)).exp() / (root2pi * sig[j]);
        }
    }
    let a: Vec<f64> = (0..m * k).map(|q| design[q] / ey[q / k]).collect();
    let b: Vec<f64> = y.iter().zip(ey).map(|(a, e)| a / e).collect();
    let rcond = f64::EPSILON * (m.max(k) as f64);
    let (coef, rank) = np_lstsq(&a, m, k, &b, rcond).ok_or_else(|| LinAlg("SVD did not converge in Linear Least Squares".into()))?;
    Ok((coef, rank, design))
}

// ---------------------------------------------------------------------------------------------------------------
// fit_pek_rss
// ---------------------------------------------------------------------------------------------------------------

/// Keyword arguments of `fit_pek_rss` (Python defaults in `Default`). Per-fibre arrays hold one value (broadcast)
/// or one per fibre, as `np.broadcast_to` accepts.
#[derive(Clone, Debug)]
pub struct PekOptions {
    pub lsf_spectrum: Option<Vec<Vec<f64>>>,
    pub bad_pixel_mask: Option<Vec<Vec<bool>>>,
    pub velocity_tolerance: Option<f64>,
    pub dispersion_tolerance: Option<f64>,
    pub fit_padding: f64,
    pub max_cluster_span: f64,
    pub max_adjacent_distance: f64,
    pub min_valid_pixels: i64,
    pub max_nfev: i64,
    pub verbose: bool,
    pub reference_line: String,
    pub fixed_velocity: Option<Vec<f64>>,
    pub map_velocity_bounds: Option<Vec<[f64; 2]>>,
    pub restart_velocity: Option<Vec<f64>>,
    pub velocity_start: String,
    pub np_weighted_halfwidth: f64,
    pub strong_members: Option<Vec<bool>>,
    pub excluded_lines: Option<Vec<Vec<bool>>>,
    pub show_progress: bool,
    pub flux_lower_nsigma: Option<f64>,
    pub fiber_workers: i64,
    pub sigma_max_kms: Option<f64>,
    pub sigma_gas: Option<f64>,
    pub line_window_n_sigma: f64,
    pub fit_validity_n_sigma: f64,
}

impl Default for PekOptions {
    fn default() -> Self {
        PekOptions { lsf_spectrum: None, bad_pixel_mask: None, velocity_tolerance: None, dispersion_tolerance: None, fit_padding: 20.0,
                     max_cluster_span: 75.0, max_adjacent_distance: 25.0, min_valid_pixels: 8, max_nfev: 120, verbose: false,
                     reference_line: "Halpha_6562.85".into(), fixed_velocity: None, map_velocity_bounds: None, restart_velocity: None,
                     velocity_start: "np_weighted".into(), np_weighted_halfwidth: 20.0, strong_members: None, excluded_lines: None,
                     show_progress: true, flux_lower_nsigma: None, fiber_workers: 1, sigma_max_kms: None, sigma_gas: None,
                     line_window_n_sigma: 3.0, fit_validity_n_sigma: 2.0 }
    }
}

/// `fit_pek_rss` output: the PEK table, the model (nf × nw) and the printed text (in print order, with line ends).
#[derive(Clone, Debug)]
pub struct PekOutput { pub result: MTable, pub model: Vec<Vec<f64>>, pub printed: Vec<String> }

fn broadcast_n<T: Clone>(v: &[T], n: usize, what: &str) -> Result<Vec<T>, PekError> {
    if v.len() == n { Ok(v.to_vec()) } else if v.len() == 1 { Ok(vec![v[0].clone(); n]) } else {
        Err(Value(format!("operands could not be broadcast together ({what})")))
    }
}

/// `np.interp(x, xp, fp, left=np.nan, right=np.nan)` for one point.
fn interp_nan(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if xp.is_empty() { return f64::NAN; }
    if x < xp[0] || x > xp[xp.len() - 1] { return f64::NAN; }
    crate::npcompat::np_interp(&[x], xp, fp)[0]
}

/// Python builtin `min(a, b)` / `max(a, b)`.
fn bmin(a: f64, b: f64) -> f64 { if b < a { b } else { a } }
fn bmax(a: f64, b: f64) -> f64 { if b > a { b } else { a } }
/// `np.clip(x, lo, hi)` = minimum(maximum(x, lo), hi) with NaN propagation.
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    let m = if x.is_nan() || lo.is_nan() { f64::NAN } else if x >= lo { x } else { lo };
    if m.is_nan() || hi.is_nan() { f64::NAN } else if m <= hi { m } else { hi }
}

fn searchsorted_left(a: &[f64], v: f64) -> usize { a.partition_point(|&x| x < v) }

const ROOT2PI: f64 = 2.5066282746310002; // np.sqrt(2 * np.pi)

/// `gaussian_model(grid, rest, fluxes, velocities, dispersions)` inside `fit_pek_rss`.
fn gaussian_model(grid: &[f64], rest: &[f64], f: &[f64], v: &[f64], d: &[f64]) -> Option<Vec<f64>> {
    let mut out = vec![0.0f64; grid.len()];
    for q in 0..rest.len() {
        let (ff, vv, dd) = (f[q], v[q], d[q]);
        if !(ff.is_finite() && vv.is_finite() && dd.is_finite() && dd > 0.0) { return None; }
        let center = rest[q] * (1.0 + vv / C);
        let s = ff / (ROOT2PI * dd);
        for (o, &x) in out.iter_mut().zip(grid) {
            let dx = (x - center) / dd;
            *o += s * (-0.5 * dx * dx).exp();
        }
    }
    Some(out)
}

fn linked_to_pek(e: crate::linked_lines::LinkedError) -> PekError {
    use crate::linked_lines::LinkedError as L;
    match e { L::Value(s) => Value(s), L::Index(s) => Value(format!("IndexError: {s}")), L::Unsupported(s) => Unsupported(s) }
}

/// `fit_pek_rss(gas_spectrum, error_spectrum, vel_interp, disp_interp, tab_el, tab_PM, tab_fe, wl=, ...)` for a
/// 2-D batch (a 1-D call is a batch of one; the caller takes `model[0]`).
#[allow(clippy::too_many_arguments)]
pub fn fit_pek_rss(gas: &[Vec<f64>], err: &[Vec<f64>], vel_interp: &[f64], disp_interp: &[f64], tab_el: &MTable, tab_pm: &MTable,
                   tab_fe: &MTable, wl: &[f64], o: &PekOptions) -> Result<PekOutput, PekError> {
    use crate::linked_lines::{dot0, fit_linked_lines, LinkedOptions};
    use crate::recipe_ports::libm_sq;
    let nf = gas.len();
    let nw = gas.first().map_or(0, |r| r.len());
    if err.len() != nf || gas.iter().chain(err.iter()).any(|r| r.len() != nw) {
        return Err(Value("gas_spectrum and error_spectrum shapes must agree".into()));
    }
    let wave = wl;
    if wave.len() != nw || !wave.iter().all(|x| x.is_finite()) || !wave.windows(2).all(|p| p[1] - p[0] > 0.0) {
        return Err(Value("wl must be a finite, strictly increasing 1D wavelength array".into()));
    }
    if tab_pm.len != nf || tab_fe.len != nf {
        return Err(Value("PM and NP tables must have exactly one row per RSS fiber in the same order".into()));
    }
    let (Some(vtol), Some(dtol)) = (o.velocity_tolerance, o.dispersion_tolerance) else {
        return Err(Value("PEK requires YAML values for pek_velocity_tolerance and pek_dispersion_tolerance".into()));
    };
    let fit_padding = o.fit_padding;
    if !vtol.is_finite() || vtol <= 0.0 || !dtol.is_finite() || dtol <= 0.0 || !fit_padding.is_finite() || fit_padding <= 0.0 {
        return Err(Value("PEK YAML tolerances and fit_padding must be positive finite values".into()));
    }
    if o.velocity_start != "pm" && o.velocity_start != "np_weighted" {
        return Err(Value("pek_velocity_start must be 'pm' or 'np_weighted'".into()));
    }
    let halfwidth = o.np_weighted_halfwidth;
    if !halfwidth.is_finite() || halfwidth <= 0.0 { return Err(Value("pek_np_weighted_halfwidth must be positive and finite".into())); }
    let mut vs = broadcast_n(vel_interp, nf, "vel_interp")?;
    let ss = broadcast_n(disp_interp, nf, "disp_interp")?;
    let fixed_vel = match &o.fixed_velocity { None => vec![f64::NAN; nf], Some(f) => broadcast_n(f, nf, "fixed_velocity")? };
    let fixed_now: Vec<bool> = fixed_vel.iter().map(|x| x.is_finite()).collect();
    let map_bounds = match &o.map_velocity_bounds { None => None, Some(m) => Some(broadcast_n(m, nf, "map_velocity_bounds")?) };
    let restart = match &o.restart_velocity { None => None, Some(r) => Some(broadcast_n(r, nf, "restart_velocity")?) };
    for i in 0..nf { if fixed_now[i] { vs[i] = fixed_vel[i]; } }
    let bad: Vec<Vec<bool>> = match &o.bad_pixel_mask {
        None => vec![vec![false; nw]; nf],
        Some(b) => {
            if b.len() != nf || b.iter().any(|r| r.len() != nw) { return Err(Value("bad_pixel_mask shape mismatch".into())); }
            b.clone()
        }
    };
    let catalog_lsf: Option<Vec<f64>>;
    let lsf: Option<Vec<Vec<f64>>>;
    match &o.lsf_spectrum {
        None => {
            let col = tab_el.get("lsf").ok_or(Value("lsf_spectrum or tab_el[\"lsf\"] is required for LSF corrections".into()))?;
            let cat_lsf = col.as_float().map_err(Unsupported)?;
            let cat_w = tab_el.get("wl").ok_or(Value("KeyError: 'wl'".into()))?.as_float().map_err(Unsupported)?;
            if cat_lsf.iter().any(|x| !x.is_finite() || *x <= 0.0) {
                return Err(Value("tab_el[\"lsf\"] must contain positive finite Gaussian sigmas (Angstrom)".into()));
            }
            let order = argsort(&cat_w)?;
            let cl: Vec<f64> = order.iter().map(|&k| cat_lsf[k]).collect();
            let cw: Vec<f64> = order.iter().map(|&k| cat_w[k]).collect();
            catalog_lsf = Some(crate::npcompat::np_interp(wave, &cw, &cl));
            lsf = None;
        }
        Some(l) => {
            let rows = if l.len() == 1 && l[0].len() == nw { vec![l[0].clone(); nf] } else { l.clone() };
            if rows.len() != nf || rows.iter().any(|r| r.len() != nw) {
                return Err(Value("lsf_spectrum must be (n_wave,) or (n_fiber,n_wave) in Gaussian sigma Angstrom".into()));
            }
            catalog_lsf = None;
            lsf = Some(rows);
        }
    }
    let tail = o.reference_line.rsplit('_').next().unwrap_or("");
    let reference_wavelength = py_float_str(tail).map_err(|_| {
        if o.reference_line.contains('\'') || o.reference_line.contains('\\') { Unsupported("repr of reference_line with quotes".into()) }
        else { Value(format!("Invalid PEK reference_line: '{}'", o.reference_line)) }
    })?;
    if !reference_wavelength.is_finite() || reference_wavelength <= 0.0 {
        return Err(Value("PEK reference_line must have a positive finite wavelength".into()));
    }
    let ids: Vec<String> = match &tab_el.get("id").ok_or(Value("KeyError: 'id'".into()))?.data {
        MData::Str(v) => v.clone(), _ => return Err(Unsupported("non-text catalogue ids".into())),
    };
    let w_lines = tab_el.get("wl").ok_or(Value("KeyError: 'wl'".into()))?.as_float().map_err(Unsupported)?;
    let line_names: Vec<String> = ids.iter().zip(&w_lines).map(|(n, &w)| line_key(n, w)).collect();
    {
        let mut u = line_names.clone(); u.sort(); u.dedup();
        if u.len() != line_names.len() { return Err(Value("Two catalog lines have the same two-decimal identifier".into())); }
    }
    let groups = clusters(&w_lines, o.max_cluster_span, o.max_adjacent_distance)?;
    let nl = line_names.len();
    if let Some(s) = &o.strong_members { if s.len() != nl { return Err(Unsupported("strong_members length".into())); } }

    let mut result = MTable { len: nf, cols: vec![] };
    for name in ["id_fib", "id"] {
        if let Some(c) = tab_pm.get(name) { result.cols.push(c.clone()); }
    }
    if result.get("id_fib").is_none() { result.cols.push(MCol { name: "id_fib".into(), data: MData::I64((0..nf as i64).collect()), mask: None }); }
    for key in &line_names {
        if o.flux_lower_nsigma.is_some() {
            result.cols.push(MCol { name: format!("fbound_{key}_pek"), data: MData::I64(vec![-1; nf]), mask: None });
        }
        for field in FIELDS { result.cols.push(MCol { name: format!("{field}_{key}_pek"), data: MData::F64(vec![f64::NAN; nf]), mask: None }); }
    }
    let mut weighted: Vec<(usize, (Vec<f64>, Vec<f64>))> = Vec::new();
    if o.velocity_start == "np_weighted" {
        let blended = catalog_blended(tab_el)?;
        for cluster in &groups {
            let mut active: Vec<usize> = cluster.clone();
            if let Some(s) = &o.strong_members { if cluster.iter().any(|&k| s[k]) { active = cluster.iter().copied().filter(|&k| s[k]).collect(); } }
            let names: Vec<String> = active.iter().map(|&k| line_names[k].clone()).collect();
            let bl: Vec<bool> = active.iter().map(|&k| blended[k]).collect();
            weighted.push((cluster[0], weighted_np_velocity(tab_fe, &names, Some(&bl))?));
        }
        for key in &line_names {
            result.cols.push(MCol { name: format!("vel_w_conflict_{key}_pek"), data: MData::Bool(vec![false; nf]), mask: None });
        }
    }
    let mut model = vec![vec![0.0f64; nw]; nf];
    let col_index: std::collections::HashMap<String, usize> = result.cols.iter().enumerate().map(|(k, c)| (c.name.clone(), k)).collect();
    let tv = |t: &MTable, i: usize, field: &str, key: &str, suffix: &str| table_value(Some(t), i as i64, field, key, suffix, f64::NAN);

    let mut printed: Vec<String> = Vec::new();
    let parallel = o.fiber_workers > 1 && nf > 1;
    // fit_fiber(i): writes row `ri` of `result` and the model row of fibre i only (worker stdout goes to /dev/null in
    // the parallel path, so `fiber_log` is printed only serially)
    let fit_fiber = |i: usize, ri: usize, result: &mut MTable, model_row: &mut [f64], fiber_log: &mut Vec<String>| -> Result<(), PekError> {
        let row_lsf: Vec<f64> = match (&lsf, &catalog_lsf) { (Some(l), _) => l[i].clone(), (None, Some(c)) => c.clone(), _ => unreachable!() };
        if row_lsf.iter().any(|x| !x.is_finite() || *x <= 0.0) { return Ok(()); }
        let setf = |result: &mut MTable, name: &str, value: f64| {
            if let MData::F64(v) = &mut result.cols[col_index[name]].data { v[ri] = value; }
        };
        for cluster0 in &groups {
            let group_start = cluster0[0];
            let mut cluster: Vec<usize> = cluster0.clone();
            if let Some(ex) = &o.excluded_lines { cluster.retain(|&k| !ex[i][k]); }
            if let Some(s) = &o.strong_members { if cluster.iter().any(|&k| s[k]) { cluster.retain(|&k| s[k]); } }
            if cluster.is_empty() { continue; }
            let rest: Vec<f64> = cluster.iter().map(|&k| w_lines[k]).collect();
            let names: Vec<String> = cluster.iter().map(|&k| line_names[k].clone()).collect();
            let pm = |field: &str| -> Result<Vec<f64>, PekError> { names.iter().map(|k| tv(tab_pm, i, field, k, "_pm")).collect() };
            let (pm_flux, pm_eflux, pm_vel, pm_evel, pm_disp, pm_edisp, pm_ew, pm_eew) =
                (pm("flux")?, pm("e_flux")?, pm("vel")?, pm("e_vel")?, pm("disp")?, pm("e_disp")?, pm("EW")?, pm("e_EW")?);
            let pm_valid = pm_flux.iter().all(|x| x.is_finite()) && pm_vel.iter().all(|x| x.is_finite())
                && pm_disp.iter().all(|x| x.is_finite()) && pm_disp.iter().all(|&x| x > 0.0);
            let store_pm = |result: &mut MTable, model: &mut [f64], a: usize, b: usize| -> bool {
                if !pm_valid { return false; }
                for (j, key) in names.iter().enumerate() {
                    for (field, arr) in [("flux", &pm_flux), ("e_flux", &pm_eflux), ("vel", &pm_vel), ("e_vel", &pm_evel), ("disp", &pm_disp),
                                         ("e_disp", &pm_edisp), ("EW", &pm_ew), ("e_EW", &pm_eew)] {
                        setf(result, &format!("{field}_{key}_pek"), arr[j]);
                    }
                }
                let (a2, b2) = (a.min(nw), b.min(nw));
                if a2 < b2 {
                    if let Some(m) = gaussian_model(&wave[a2..b2], &rest, &pm_flux, &pm_vel, &pm_disp) {
                        for (x, y) in model[a2..b2].iter_mut().zip(&m) { *x += y; }
                    }
                }
                true
            };
            let rest_min = rest.iter().copied().fold(f64::INFINITY, |m, x| if x.is_nan() || m.is_nan() { f64::NAN } else if x < m { x } else { m });
            let rest_max = rest.iter().copied().fold(f64::NEG_INFINITY, |m, x| if x.is_nan() || m.is_nan() { f64::NAN } else if x > m { x } else { m });
            let window_ab = |iv: f64| -> (usize, usize, f64, f64) {
                let low = rest_min * (1.0 + iv / C) - fit_padding;
                let high = rest_max * (1.0 + iv / C) + fit_padding;
                (searchsorted_left(wave, low), searchsorted_left(wave, high), low, high)
            };
            let finite_pm_v: Vec<f64> = pm_vel.iter().copied().filter(|x| x.is_finite()).collect();
            let mut initial_velocity = if !finite_pm_v.is_empty() { crate::npcompat::np_median(&finite_pm_v) } else { vs[i] };
            let mut local_bounds: Option<(f64, f64)> = None;
            if let Some(mb) = &map_bounds {
                if mb[i].iter().all(|x| x.is_finite()) && !fixed_now[i] {
                    local_bounds = Some((mb[i][0], mb[i][1]));
                    initial_velocity = if initial_velocity.is_finite() { np_clip(initial_velocity, mb[i][0], mb[i][1]) } else { (mb[i][0] + mb[i][1]) / 2.0 };
                }
            }
            let mut weighted_bounds: Option<(f64, f64)> = None;
            if let Some((_, (wv, we))) = weighted.iter().find(|w| w.0 == group_start) {
                if !fixed_now[i] && wv[i].is_finite() {
                    let (bnd, conflict) = crate::local_candidates::_weighted_velocity_bounds::_weighted_velocity_bounds(
                        wv[i], we[i], halfwidth, local_bounds.map(|b| b.0), local_bounds.map(|b| b.1));
                    weighted_bounds = Some((bnd[0], bnd[1]));
                    initial_velocity = np_clip(wv[i], bnd[0], bnd[1]);
                    if conflict != 0 {
                        for key in &names {
                            if let MData::Bool(v) = &mut result.cols[col_index[&format!("vel_w_conflict_{key}_pek")]].data { v[ri] = true; }
                        }
                    }
                }
            }
            if fixed_now[i] { initial_velocity = fixed_vel[i]; }
            if !initial_velocity.is_finite() { continue; }
            let iv = initial_velocity;

            let mut intrinsic_starts: Vec<f64> = Vec::new();
            for q in 0..names.len() {
                let (rw, vv, dd) = (rest[q], pm_vel[q], pm_disp[q]);
                if !(vv.is_finite() && dd.is_finite() && dd > 0.0) { continue; }
                let center = rw * (1.0 + vv / C);
                let inst = interp_nan(center, wave, &row_lsf);
                if !(inst.is_finite() && inst > 0.0 && center > 0.0) { continue; }
                intrinsic_starts.push(C * bmax(0.0, libm_sq(dd) - libm_sq(inst)).sqrt() / center);
            }
            let mut initial_sigma_kms;
            if !intrinsic_starts.is_empty() {
                initial_sigma_kms = crate::npcompat::np_median(&intrinsic_starts);
            } else if ss[i].is_finite() && ss[i] > 0.0 {
                let center = reference_wavelength * (1.0 + iv / C);
                let inst = interp_nan(center, wave, &row_lsf);
                if !(inst.is_finite() && inst > 0.0) {
                    if pm_valid { let (a, b, _, _) = window_ab(iv); store_pm(result, model_row, a, b); }
                    continue;
                }
                initial_sigma_kms = C * bmax(0.0, libm_sq(ss[i]) - libm_sq(inst)).sqrt() / center;
            } else {
                if pm_valid { let (a, b, _, _) = window_ab(iv); store_pm(result, model_row, a, b); }
                continue;
            }

            let measurement_margin = |t: &MTable, key: &str, suffix: &str, field: &str, fallback: f64| -> Result<Option<(f64, f64)>, PekError> {
                let value = tv(t, i, field, key, suffix)?;
                let error = tv(t, i, &format!("e_{field}"), key, suffix)?;
                if !value.is_finite() { return Ok(None); }
                Ok(Some((value, if error.is_finite() && error > 0.0 { error } else { fallback })))
            };
            let velocity_bounds: Option<(f64, f64)>;
            if let Some(wb) = weighted_bounds { velocity_bounds = Some(wb); }
            else if let Some(lb) = local_bounds { velocity_bounds = Some(lb); }
            else if !fixed_now[i] {
                let mut ranges: Vec<(f64, f64)> = Vec::new();
                for key in &names {
                    for (t, suffix) in [(tab_pm, "_pm"), (tab_fe, "")] {
                        if let Some((value, margin)) = measurement_margin(t, key, suffix, "vel", vtol)? { ranges.push((value - margin, value + margin)); }
                    }
                }
                if ranges.is_empty() && vs[i].is_finite() { ranges.push((vs[i] - vtol, vs[i] + vtol)); }
                if ranges.is_empty() {
                    if pm_valid { let (a, b, _, _) = window_ab(iv); store_pm(result, model_row, a, b); }
                    continue;
                }
                let lo = ranges.iter().skip(1).fold(ranges[0].0, |m, r| bmin(m, r.0));
                let hi = ranges.iter().skip(1).fold(ranges[0].1, |m, r| bmax(m, r.1));
                velocity_bounds = Some((bmin(lo, iv), bmax(hi, iv)));
            } else { velocity_bounds = None; }

            let intrinsic_sigma_interval = |obs: f64, margin: f64, center: f64, inst: f64| -> Option<(f64, f64)> {
                if !(obs.is_finite() && obs > 0.0 && margin.is_finite() && margin > 0.0 && center.is_finite() && center > 0.0
                     && inst.is_finite() && inst > 0.0) { return None; }
                let lo_obs = bmax(0.0, obs - margin);
                let hi_obs = obs + margin;
                let lo = C * bmax(0.0, libm_sq(lo_obs) - libm_sq(inst)).sqrt() / center;
                let hi = C * bmax(0.0, libm_sq(hi_obs) - libm_sq(inst)).sqrt() / center;
                if !(lo.is_finite() && hi.is_finite() && hi > lo) { return None; }
                Some((lo, hi))
            };
            let mut sigma_ranges: Vec<(f64, f64)> = Vec::new();
            for (q, key) in names.iter().enumerate() {
                for (t, suffix) in [(tab_pm, "_pm"), (tab_fe, "")] {
                    let Some((dv, dm)) = measurement_margin(t, key, suffix, "disp", dtol)? else { continue };
                    let mut vel_value = tv(t, i, "vel", key, suffix)?;
                    if !vel_value.is_finite() { vel_value = iv; }
                    let center = rest[q] * (1.0 + vel_value / C);
                    let inst = interp_nan(center, wave, &row_lsf);
                    if let Some(r) = intrinsic_sigma_interval(dv, dm, center, inst) { sigma_ranges.push(r); }
                }
            }
            if sigma_ranges.is_empty() && ss[i].is_finite() && ss[i] > 0.0 {
                let center = reference_wavelength * (1.0 + iv / C);
                let inst = interp_nan(center, wave, &row_lsf);
                if let Some(r) = intrinsic_sigma_interval(ss[i], dtol, center, inst) { sigma_ranges.push(r); }
            }
            if sigma_ranges.is_empty() {
                if pm_valid { let (a, b, _, _) = window_ab(iv); store_pm(result, model_row, a, b); }
                continue;
            }
            let lo = sigma_ranges.iter().skip(1).fold(sigma_ranges[0].0, |m, r| bmin(m, r.0));
            let hi = sigma_ranges.iter().skip(1).fold(sigma_ranges[0].1, |m, r| bmax(m, r.1));
            let mut sigma_bounds = (bmin(lo, initial_sigma_kms), bmax(hi, initial_sigma_kms));
            if let Some(smax) = o.sigma_max_kms {
                let cap_centers: Vec<f64> = rest.iter().map(|r| r * (1.0 + iv / C)).collect();
                let cap_inst = crate::npcompat::np_interp(&cap_centers, wave, &row_lsf);
                let lim = crate::recipe_ports::gas_sigma_max_intrinsic_kms(&cap_centers, &cap_inst, smax, o.sigma_gas);
                let cap = lim.iter().copied().filter(|v| !v.is_nan()).fold(f64::NAN, |m, v| if m.is_nan() || v > m { v } else { m });
                if cap.is_finite() && cap > 0.0 {
                    let upper = bmin(sigma_bounds.1, cap);
                    let lower = if sigma_bounds.0 < upper { sigma_bounds.0 } else { 0.0 };
                    sigma_bounds = (lower, upper);
                    initial_sigma_kms = bmin(initial_sigma_kms, upper);
                }
            }
            if !sigma_bounds.1.is_finite() || sigma_bounds.1 <= sigma_bounds.0 {
                if pm_valid { let (a, b, _, _) = window_ab(iv); store_pm(result, model_row, a, b); }
                continue;
            }
            let (a, b, window_low, window_high) = window_ab(iv);
            if (b as i64 - a as i64) < o.min_valid_pixels {
                if pm_valid { store_pm(result, model_row, a, b); }
                continue;
            }
            let usable: Vec<usize> = (a..b).filter(|&k| !bad[i][k] && gas[i][k].is_finite() && err[i][k].is_finite() && err[i][k] > 0.0
                                                       && row_lsf[k].is_finite() && row_lsf[k] > 0.0).collect();
            if (usable.len() as i64) < o.min_valid_pixels {
                if pm_valid { store_pm(result, model_row, a, b); }
                continue;
            }
            let grid: Vec<f64> = usable.iter().map(|&k| wave[k]).collect();
            let centers0: Vec<f64> = rest.iter().map(|r| r * (1.0 + iv / C)).collect();
            let inst0 = crate::npcompat::np_interp(&centers0, wave, &row_lsf);
            let k2 = (2.0 * 2.0f64.ln()).sqrt();
            let core_halfwidth: Vec<f64> = (0..rest.len()).map(|q| {
                let t = centers0[q] * initial_sigma_kms / C;
                k2 * (inst0[q] * inst0[q] + t * t).sqrt()
            }).collect();
            let mut has_core: Vec<bool> = (0..rest.len()).map(|q| grid.iter().any(|&g| (g - centers0[q]).abs() <= core_halfwidth[q])).collect();
            for (j, key) in names.iter().enumerate() {
                let np_v = tv(tab_fe, i, "vel", key, "")?;
                if np_v.is_finite() {
                    let npc = rest[j] * (1.0 + np_v / C);
                    has_core[j] |= grid.iter().any(|&g| (g - npc).abs() <= core_halfwidth[j]);
                }
            }
            if !has_core.iter().all(|&h| h) {
                if pm_valid { store_pm(result, model_row, a, b); }
                continue;
            }
            let mut fo = LinkedOptions::new(iv);
            if fixed_now[i] { fo.fixed_velocities = vec![(0, fixed_vel[i])]; }
            fo.initial_sigma_kms = initial_sigma_kms;
            fo.velocity_bounds = velocity_bounds;
            fo.sigma_kms_bounds = Some(sigma_bounds);
            fo.bad_pixel_mask = Some(bad[i].clone());
            fo.fit_padding = fit_padding;
            fo.max_nfev = o.max_nfev;
            fo.background_degree = -1;
            fo.flux_lower_nsigma = o.flux_lower_nsigma;
            let mut candidate = fit_linked_lines(wave, &gas[i], &err[i], &rest, &row_lsf, &fo).map_err(linked_to_pek)?;
            let valid_fit = |f: &crate::linked_lines::LinkedResult| f.success && f.flux.iter().all(|x| x.is_finite())
                && f.vel.iter().all(|x| x.is_finite()) && f.disp.iter().all(|x| x.is_finite()) && f.disp.iter().all(|&x| x > 0.0);
            let candidate_valid = valid_fit(&candidate);
            let mut candidate_chi = f64::INFINITY;
            let mut pm_chi = f64::INFINITY;
            let mut lo_score = f64::INFINITY;
            let mut hi_score = f64::NEG_INFINITY;
            let mut expand = |vels: &[f64], disps: &[f64], lo_s: &mut f64, hi_s: &mut f64| {
                for q in 0..rest.len() {
                    let (vn, dn) = (vels[q], disps[q]);
                    if !vn.is_finite() || !dn.is_finite() || dn <= 0.0 { return; }
                    let cn = rest[q] * (1.0 + vn / C);
                    *lo_s = bmin(*lo_s, cn - 3.0 * dn);
                    *hi_s = bmax(*hi_s, cn + 3.0 * dn);
                }
            };
            if pm_valid { expand(&pm_vel, &pm_disp, &mut lo_score, &mut hi_score); }
            if candidate_valid { expand(&candidate.vel.clone(), &candidate.disp.clone(), &mut lo_score, &mut hi_score); }
            let np_vel: Vec<f64> = names.iter().map(|k| tv(tab_fe, i, "vel", k, "")).collect::<Result<_, _>>()?;
            let np_disp: Vec<f64> = names.iter().map(|k| tv(tab_fe, i, "disp", k, "")).collect::<Result<_, _>>()?;
            let np_flux: Vec<f64> = names.iter().map(|k| tv(tab_fe, i, "flux", k, "")).collect::<Result<_, _>>()?;
            let np_valid = np_flux.iter().all(|x| x.is_finite()) && np_vel.iter().all(|x| x.is_finite())
                && np_disp.iter().all(|x| x.is_finite()) && np_disp.iter().all(|&x| x > 0.0);
            if np_valid { expand(&np_vel, &np_disp, &mut lo_score, &mut hi_score); }
            let common: Vec<usize> = (0..nw).filter(|&k| wave[k] >= lo_score && wave[k] <= hi_score && !bad[i][k] && gas[i][k].is_finite()
                                                       && err[i][k].is_finite() && err[i][k] > 0.0).collect();
            if candidate_valid && !common.is_empty() {
                let r: Vec<f64> = common.iter().map(|&k| (gas[i][k] - candidate.model[k]) / err[i][k]).collect();
                candidate_chi = dot0(&r, &r);
            }
            if pm_valid && !common.is_empty() {
                let wc: Vec<f64> = common.iter().map(|&k| wave[k]).collect();
                if let Some(m) = gaussian_model(&wc, &rest, &pm_flux, &pm_vel, &pm_disp) {
                    let r: Vec<f64> = common.iter().zip(&m).map(|(&k, mm)| (gas[i][k] - mm) / err[i][k]).collect();
                    pm_chi = dot0(&r, &r);
                }
            }
            let mut use_candidate = candidate_valid && (!pm_valid || candidate_chi < pm_chi);
            if let (Some(rs), Some(_)) = (&restart, local_bounds) {
                if rs[i].is_finite() {
                    let vb = velocity_bounds.expect("velocity bounds exist with local bounds");
                    let new_start = np_clip(rs[i], vb.0, vb.1);
                    if let Some(j) = names.iter().position(|n| n == "Halpha_6562.85") {
                        if (new_start - iv).abs() >= 10.0 {
                            let mut ro = fo.clone();
                            ro.initial_velocity = new_start;
                            ro.fit_window_velocity = Some(iv);
                            let retry = fit_linked_lines(wave, &gas[i], &err[i], &rest, &row_lsf, &ro).map_err(linked_to_pek)?;
                            if valid_fit(&retry) {
                                let accepted;
                                if use_candidate || pm_valid {
                                    let base_vel = if use_candidate { candidate.vel.clone() } else { pm_vel.clone() };
                                    let base_disp = if use_candidate { candidate.disp.clone() } else { pm_disp.clone() };
                                    let base_model = if use_candidate { candidate.model.clone() } else {
                                        gaussian_model(wave, &rest, &pm_flux, &pm_vel, &pm_disp).expect("valid PM model") };
                                    expand(&retry.vel, &retry.disp, &mut lo_score, &mut hi_score);
                                    let (clo, chi) = (bmax(lo_score, window_low), bmin(hi_score, window_high));
                                    let compare: Vec<usize> = (0..nw).filter(|&k| wave[k] >= clo && wave[k] <= chi && !bad[i][k] && gas[i][k].is_finite()
                                        && err[i][k].is_finite() && err[i][k] > 0.0 && row_lsf[k].is_finite() && row_lsf[k] > 0.0).collect();
                                    let improvement: Vec<f64> = compare.iter().map(|&k| {
                                        let rb = (gas[i][k] - base_model[k]) / err[i][k];
                                        let rr = (gas[i][k] - retry.model[k]) / err[i][k];
                                        rb * rb - rr * rr
                                    }).collect();
                                    let mut acc = np_sum(&improvement) > 1.0;
                                    let centers = [rest[j] * (1.0 + base_vel[j] / C), rest[j] * (1.0 + retry.vel[j] / C)];
                                    let sigmas = [base_disp[j], retry.disp[j]];
                                    let lo_l = np_min2(centers[0] - 3.0 * sigmas[0], centers[1] - 3.0 * sigmas[1]);
                                    let hi_l = np_max2(centers[0] + 3.0 * sigmas[0], centers[1] + 3.0 * sigmas[1]);
                                    let local: Vec<f64> = compare.iter().zip(&improvement).filter(|(&k, _)| wave[k] >= lo_l && wave[k] <= hi_l).map(|(_, &x)| x).collect();
                                    acc &= np_sum(&local) > 0.0;
                                    accepted = acc;
                                } else { accepted = true; }
                                if accepted {
                                    candidate = retry;
                                    use_candidate = true;
                                    if o.verbose { fiber_log.push(format!("PEK fiber {i} cluster {}..{}: accept spatial velocity restart\n", names[0], names[names.len() - 1])); }
                                }
                            }
                        }
                    }
                }
            }
            let mut invalid_lines = vec![false; names.len()];
            if use_candidate {
                let centers: Vec<f64> = (0..rest.len()).map(|q| rest[q] * (1.0 + candidate.vel[q] / C)).collect();
                let cap: Vec<f64> = match o.sigma_max_kms {
                    None => vec![f64::INFINITY],
                    Some(smax) => crate::local_candidates::gas_sigma_max_observed::gas_sigma_max_observed(
                        &centers, &crate::npcompat::np_interp(&centers, wave, &row_lsf), smax, o.sigma_gas),
                };
                let reasons = crate::pm_clusters::invalid_line_fit(wave, &gas[i], &err[i], &bad[i], &centers, &candidate.disp, &candidate.flux,
                                                                   &candidate.e_flux, &cap, o.line_window_n_sigma, o.fit_validity_n_sigma, None)
                    .map_err(Value)?;
                for (j, reason) in reasons.iter().enumerate() {
                    if !reason.is_empty() {
                        invalid_lines[j] = true;
                        fiber_log.push(format!("# PEK fiber {i} line {}: invalid fit ({reason}); PEK left undefined\n", names[j]));
                    }
                }
                if invalid_lines.iter().all(|&x| x) { continue; }
            }
            if !use_candidate {
                if pm_valid {
                    store_pm(result, model_row, a, b);
                    if o.verbose {
                        fiber_log.push(format!("PEK fiber {i} cluster {}..{}: retain PM (chi2_PM={}, chi2_SciPy={})\n", names[0], names[names.len() - 1],
                                               crate::npcompat::py_format_g(pm_chi, 4), crate::npcompat::py_format_g(candidate_chi, 4)));
                    }
                }
                continue;
            }
            for (j, key) in names.iter().enumerate() {
                if invalid_lines[j] { continue; }
                if o.flux_lower_nsigma.is_some() {
                    let fb = candidate.fbound.as_ref().ok_or(Value("KeyError: 'fbound'".into()))?[j];
                    if let MData::I64(v) = &mut result.cols[col_index[&format!("fbound_{key}_pek")]].data { v[ri] = fb as i64; }
                }
                for (field, arr) in [("flux", &candidate.flux), ("e_flux", &candidate.e_flux), ("vel", &candidate.vel), ("e_vel", &candidate.e_vel),
                                     ("disp", &candidate.disp), ("e_disp", &candidate.e_disp)] {
                    setf(result, &format!("{field}_{key}_pek"), arr[j]);
                }
                let mut continua: Vec<f64> = Vec::new();
                for (t, suff) in [(tab_pm, "_pm"), (tab_fe, "")] {
                    let of = tv(t, i, "flux", key, suff)?;
                    let oe = tv(t, i, "EW", key, suff)?;
                    if of.is_finite() && oe.is_finite() && oe.abs() > 1e-20 { continua.push(-of / oe); }
                }
                if !continua.is_empty() {
                    let continuum = crate::npcompat::np_median(&continua);
                    if continuum.abs() > 1e-20 {
                        setf(result, &format!("EW_{key}_pek"), -candidate.flux[j] / continuum.abs());
                        if candidate.e_flux[j].is_finite() { setf(result, &format!("e_EW_{key}_pek"), candidate.e_flux[j] / continuum.abs()); }
                    }
                }
            }
            let mut line_model = candidate.model.clone();
            for j in (0..names.len()).filter(|&j| invalid_lines[j]) {
                let c = rest[j] * (1.0 + candidate.vel[j] / C);
                let w = candidate.disp[j];
                let f = candidate.flux[j];
                if c.is_finite() && w.is_finite() && w > 0.0 && f.is_finite() {
                    let s = f / (ROOT2PI * w);
                    for (lm, &x) in line_model.iter_mut().zip(wave) { let t = (x - c) / w; *lm -= s * (-0.5 * (t * t)).exp(); }
                }
            }
            for (m, l) in model_row.iter_mut().zip(&line_model) { *m += l; }
            if o.verbose {
                fiber_log.push(format!("PEK fiber {i} cluster {}..{}: SciPy improves PM (chi2_PM={}, chi2_SciPy={})\n", names[0], names[names.len() - 1],
                                       crate::npcompat::py_format_g(pm_chi, 4), crate::npcompat::py_format_g(candidate_chi, 4)));
            }
        }
        Ok(())
    };
    if parallel {
        // fit_row(i) in the ordered pool: each worker fits one fibre into a one-row copy of the result table; the
        // parent copies the row values and the model row back in fibre order
        let profile = crate::memory_diagnostics::enabled(std::env::var("LVMDAP_MEM_PROFILE").ok().as_deref());
        let (rows, peak_kib) = crate::fiber_parallel::ordered_parallel_profiled(nf, o.fiber_workers as usize, |i| {
            let mut r = MTable { len: 1, cols: result.cols.iter().map(|c| MCol { name: c.name.clone(), data: row_take(&c.data, i), mask: c.mask.as_ref().map(|m| vec![m[i]]) }).collect() };
            let mut m = model[i].clone();
            let mut log = Vec::new();
            fit_fiber(i, 0, &mut r, &mut m, &mut log).map(|_| (r, m))
        }, profile);
        for (i, row) in rows.into_iter().enumerate() {
            let (r, m) = row?;
            if o.show_progress {
                if let Some((t, e)) = print_progress_bar(i as i64, nf as i64, "Fitting PEK lines", 40) { printed.push(format!("{t}{e}")); }
            }
            for (c, c1) in result.cols.iter_mut().zip(r.cols) { row_set(&mut c.data, i, &c1.data); if let (Some(mk), Some(m1)) = (c.mask.as_mut(), c1.mask) { mk[i] = m1[0]; } }
            model[i] = m;
        }
        // fiber_results(fit_row, nf, fiber_workers, 'preliminary_PEK'): the memory profile line once the pool is done
        if profile { printed.push(format!("# MEM preliminary_PEK: sampled parent + worker peak PSS={:.1} MiB\n", peak_kib as f64 / 1024.0)); }
    } else {
        for i in 0..nf {
            if o.show_progress {
                if o.verbose { printed.push(format!("\n### Fitting PEK lines {}/{nf}\n", i + 1)); }
                else if let Some((t, e)) = print_progress_bar(i as i64, nf as i64, "Fitting PEK lines", 40) { printed.push(format!("{t}{e}")); }
            }
            let mut fiber_log: Vec<String> = Vec::new();
            let mut m = std::mem::take(&mut model[i]);
            let r = fit_fiber(i, i, &mut result, &mut m, &mut fiber_log);
            model[i] = m;
            r?;
            printed.extend(fiber_log);
        }
    }
    for i in 0..nf {
        for k in 0..nw {
            if bad[i][k] || !gas[i][k].is_finite() || !err[i][k].is_finite() || err[i][k] <= 0.0 { model[i][k] = f64::NAN; }
        }
    }
    Ok(PekOutput { result, model, printed })
}

/// `np.min` / `np.max` of a two-element array (NaN propagates).
fn np_min2(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if b < a { b } else { a } }
fn np_max2(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if b > a { b } else { a } }

/// Row `i` of a column as a one-row column.
fn row_take(d: &MData, i: usize) -> MData {
    match d {
        MData::F64(v) => MData::F64(vec![v[i]]), MData::F32(v) => MData::F32(vec![v[i]]), MData::I64(v) => MData::I64(vec![v[i]]),
        MData::Bool(v) => MData::Bool(vec![v[i]]), MData::Str(v) => MData::Str(vec![v[i].clone()]),
    }
}

/// `col[i] = row[0]` for a one-row column of the same kind.
fn row_set(d: &mut MData, i: usize, row: &MData) {
    match (d, row) {
        (MData::F64(v), MData::F64(r)) => v[i] = r[0], (MData::F32(v), MData::F32(r)) => v[i] = r[0], (MData::I64(v), MData::I64(r)) => v[i] = r[0],
        (MData::Bool(v), MData::Bool(r)) => v[i] = r[0], (MData::Str(v), MData::Str(r)) => v[i] = r[0].clone(),
        _ => unreachable!("row kind changed"),
    }
}
