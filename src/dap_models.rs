//! `dap_core` MODEL-plane helpers: BEST emission model, BEST global quality, plane adoption and the
//! secondary/primary model planes.
//!
//! NumPy dtype promotion is replicated operation by operation: a binary operation whose operands are both
//! float32 is rounded to float32, otherwise it is carried out in float64. Assignments into a plane cast to the
//! plane dtype.
use crate::npcompat::{np_sum, Real};

#[derive(Debug, PartialEq)]
pub enum ModelError { Value(String), Key(String) }

fn wide<T>() -> bool { std::mem::size_of::<T>() == 8 }

/// Round `x` to the result dtype of an operation (float32 unless one operand is float64).
fn rnd(x: f64, is_wide: bool) -> f64 { if is_wide { x } else { x as f32 as f64 } }

/// `dap_core.include_secondary_model(data, secondary)` in place. `data` holds the MODEL planes (at least 9),
/// each flattened; `secondary` has the plane shape.
pub fn include_secondary_model<T: Real, S: Real>(data: &mut [Vec<T>], secondary: &[S]) {
    let wt = wide::<T>();
    let ws = wt || wide::<S>();
    for k in 0..secondary.len() {
        let se = secondary[k].to_f64();
        if !(se != 0.0 && !data[0][k].is_nan()) { continue; }
        let (st, pr, ob) = (data[1][k].to_f64(), data[8][k].to_f64(), data[0][k].to_f64());
        // total = stellar + primary + second; observed - total; observed - primary - second
        let total = rnd(rnd(st + pr, wt) + se, ws);
        let r4 = rnd(ob - total, ws);
        let r5 = rnd(rnd(ob - pr, wt) - se, ws);
        data[2][k] = T::from_f64(total);
        data[4][k] = T::from_f64(r4);
        data[5][k] = T::from_f64(r5);
    }
}

/// `dap_core.adopt_best_model_planes(planes, model, secondary=...)`. `planes` has 8 or 9 flattened planes; `gas`
/// and `secondary` have the plane length (a 2-D MODEL takes the flattened gas). An 8-plane MODEL gains a ninth.
pub fn adopt_best_model_planes<T: Real, S: Real, U: Real>(planes: &[Vec<T>], gas: &[S], secondary: Option<&[U]>)
                                                           -> Result<Vec<Vec<T>>, ModelError> {
    if !(planes.len() == 8 || planes.len() == 9) {
        return Err(ModelError::Value(format!("Unexpected MODEL shape ({}, ...)", planes.len())));
    }
    let n = planes[0].len();
    if gas.len() != n { return Err(ModelError::Value(format!("BEST gas shape ({},) != MODEL ({},)", gas.len(), n))); }
    if let Some(s) = secondary {
        if s.len() != n { return Err(ModelError::Value(format!("Secondary gas shape ({},) != MODEL ({},)", s.len(), n))); }
    }
    let mut data: Vec<Vec<T>> = planes.to_vec();
    if data.len() == 8 { data.push(vec![T::ZERO; n]); }
    let wt = wide::<T>();
    for k in 0..n {
        let g = T::from_f64(gas[k].to_f64());
        data[8][k] = g;
        let (o, s1) = (data[0][k].to_f64(), data[1][k].to_f64());
        let m2 = T::from_f64(rnd(s1 + g.to_f64(), wt));
        data[2][k] = m2;
        data[5][k] = T::from_f64(rnd(o - g.to_f64(), wt));
        data[4][k] = T::from_f64(rnd(o - m2.to_f64(), wt));
    }
    if let Some(s) = secondary { include_secondary_model(&mut data, s); }
    Ok(data)
}

/// `dap_core.append_primary_model(data, header)`: the stacked planes plus the header card it sets.
pub fn append_primary_model<T: Real>(data: &[Vec<T>]) -> (Vec<Vec<T>>, (String, String)) {
    let key = format!("NAME{}", data.len());
    let wt = wide::<T>();
    let mut out = data.to_vec();
    out.push(data[1].iter().zip(&data[8]).map(|(a, b)| T::from_f64(rnd(a.to_f64() + b.to_f64(), wt))).collect());
    (out, (key, "mod_primary_best".to_string()))
}

/// `dap_core.describe_model_gas_subtraction(header)`: the COMMENT card it adds.
pub fn describe_model_gas_subtraction() -> &'static str {
    "no_gas_spec subtracts primary and any accepted secondary BEST gas."
}

/// `dap_core.create_best_emission_model(wl, tab_best)` (float32 rows). `names`/`cols` are the table columns
/// (column-major); lines come from `flux_<key>_best` columns, with `vel_` and `disp_` read in that order.
pub fn create_best_emission_model(wl: &[f64], names: &[String], cols: &[Vec<f64>], nrows: usize)
                                  -> Result<Vec<Vec<f32>>, ModelError> {
    let mut model = vec![vec![0.0f32; wl.len()]; nrows];
    let keys: Vec<String> = names.iter().filter(|c| c.starts_with("flux_") && c.ends_with("_best")).map(|c| {
        let ch: Vec<char> = c.chars().collect();
        let end = ch.len() as i64 - 5;
        if end > 5 { ch[5..end as usize].iter().collect() } else { String::new() }
    }).collect();
    let col = |n: &str| names.iter().position(|x| x == n).ok_or_else(|| ModelError::Key(format!("KeyError: '{n}'")));
    let mut tmp = vec![0.0f64; wl.len()];
    for key in &keys {
        let tail = key.rsplit('_').next().unwrap_or("");
        let rest: f64 = tail.trim().parse().map_err(|_| ModelError::Value(format!("ValueError: could not convert string to float: '{tail}'")))?;
        let (kf, kv, kd) = (col(&format!("flux_{key}_best"))?, col(&format!("vel_{key}_best"))?, col(&format!("disp_{key}_best"))?);
        for i in 0..nrows {
            let (f, v, d) = (cols[kf][i], cols[kv][i], cols[kd][i]);
            if !(f.is_finite() && v.is_finite() && d.is_finite() && d > 0.0) { continue; }
            // model[i] += eline(...): the float64 line is added to the float32 row and cast back
            // -0.0 is the additive identity: tmp then holds the bare eline(...) value, signed zeros included
            tmp.iter_mut().for_each(|x| *x = -0.0);
            crate::elines::eline_add(&mut tmp, wl, rest, f, d, v, 1.0);
            for (m, e) in model[i].iter_mut().zip(&tmp) { *m = (*m as f64 + e) as f32; }
        }
    }
    Ok(model)
}

/// `dap_core.add_best_global_quality(...)`: the `X_sq_BEST` and `RMS_BEST` columns. `methods` are the
/// `best_method_*_best` string columns; spectra are row-major (one row per table row; a 1-D input is one row).
pub fn add_best_global_quality<M: Real, E: Real>(methods: &[Vec<String>], nrows: usize, gas: &[Vec<f64>], model: &[Vec<M>],
                                                 errors: &[Vec<E>], bad: &[Vec<bool>]) -> Result<(Vec<f64>, Vec<f64>), ModelError> {
    let shape_ok = gas.len() == model.len() && gas.len() == errors.len() && gas.len() == bad.len() && nrows == gas.len()
        && (0..gas.len()).all(|i| gas[i].len() == model[i].len() && gas[i].len() == errors[i].len() && gas[i].len() == bad[i].len());
    if !shape_ok { return Err(ModelError::Value("BEST quality spectrum/model/error/mask dimensions disagree".into())); }
    let n_measured: Vec<i64> = (0..nrows).map(|i| methods.iter().filter(|c| !c[i].is_empty()).count() as i64).collect();
    let (mut chi, mut rms) = (vec![f64::NAN; nrows], vec![f64::NAN; nrows]);
    for i in 0..nrows {
        let valid: Vec<usize> = (0..gas[i].len()).filter(|&k| {
            let (o, m, e) = (gas[i][k], model[i][k].to_f64(), errors[i][k].to_f64());
            !bad[i][k] && o.is_finite() && m.is_finite() && e.is_finite() && e > 0.0
        }).collect();
        let n = valid.len();
        if n == 0 || n_measured[i] == 0 { continue; }
        let residual: Vec<f64> = valid.iter().map(|&k| gas[i][k] - model[i][k].to_f64()).collect();
        let sq: Vec<f64> = residual.iter().map(|r| r * r).collect();
        rms[i] = (np_sum(&sq) / n as f64).sqrt();
        let dof = n as i64 - 3 * n_measured[i];
        if dof > 0 {
            let z: Vec<f64> = residual.iter().zip(&valid).map(|(r, &k)| { let q = r / errors[i][k].to_f64(); q * q }).collect();
            chi[i] = np_sum(&z) / dof as f64;
        }
    }
    Ok((chi, rms))
}

/// Python `float(str)` for decimal text: surrounding whitespace is ignored and single underscores are allowed
/// between digits; `nan`/`inf`/`infinity` in any case. Returns None where Python raises ValueError.
pub fn py_float(s: &str) -> Option<f64> {
    let t = s.trim();
    let b = t.as_bytes();
    if t.contains('_') {
        for (i, &c) in b.iter().enumerate() {
            if c == b'_' && !(i > 0 && i + 1 < b.len() && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit()) { return None; }
        }
    }
    t.replace('_', "").parse::<f64>().ok()
}

/// `np.interp(x, xp, fp, left=nan, right=nan)` for one point.
fn interp_nan(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x < xp[0] || x > xp[xp.len() - 1] { return f64::NAN; }
    crate::npcompat::np_interp(&[x], xp, fp)[0]
}

/// `dap_core.add_gas_sigma_kms(tab, wl, lsf_spectrum, suffix)`: the `sigma_kms_<key>` float32 columns it assigns,
/// in the order of the `disp_` columns. `names`/`cols` are the table columns; `lsf` is one spectrum (broadcast)
/// or one per row.
pub fn add_gas_sigma_kms(names: &[String], cols: &[Vec<f64>], n_fib: usize, wl: &[f64], lsf: &[Vec<f64>], suffix: &str)
                         -> Result<Vec<(String, Vec<f32>)>, ModelError> {
    if !matches!(suffix, "" | "_pm" | "_pek") { return Err(ModelError::Value(format!("Unknown line suffix: {suffix}"))); }
    if !wl.iter().all(|w| w.is_finite()) || !wl.windows(2).all(|p| p[1] - p[0] > 0.0) {
        return Err(ModelError::Value("wl must be a finite, strictly increasing 1D grid".into()));
    }
    let lsf_rows: Vec<&[f64]> = if lsf.len() == 1 && lsf[0].len() == wl.len() { vec![&lsf[0][..]; n_fib] }
        else if lsf.len() == n_fib && lsf.iter().all(|r| r.len() == wl.len()) { lsf.iter().map(|r| &r[..]).collect() }
        else { return Err(ModelError::Value("lsf_spectrum shape must be (n_wl,) or (n_fiber, n_wl)".into())); };
    let c_kms = 299792.458;
    let disp_names: Vec<&String> = names.iter().filter(|n| n.starts_with("disp_") &&
        if suffix.is_empty() { !(n.ends_with("_pm") || n.ends_with("_pek")) } else { n.ends_with(suffix) }).collect();
    let mut out = Vec::new();
    for dn in disp_names {
        let key: String = dn.chars().skip(5).collect();
        let wkey: String = if suffix.is_empty() { key.clone() } else {
            let ch: Vec<char> = key.chars().collect();
            let end = ch.len() as i64 - suffix.len() as i64;
            if end > 0 { ch[..end as usize].iter().collect() } else { String::new() }
        };
        let Some(wave_rest) = py_float(wkey.rsplit('_').next().unwrap_or("")) else { continue };
        let vn = format!("vel_{key}");
        let Some(kv) = names.iter().position(|n| *n == vn) else { continue };
        let kd = names.iter().position(|n| n == dn).unwrap();
        let mut result = vec![f32::NAN; n_fib];
        for i in 0..n_fib {
            let (s, v) = (cols[kd][i], cols[kv][i]);
            let center = wave_rest * (1.0 + v / c_kms);
            if !(center.is_finite() && center > 0.0 && s.is_finite() && s > 0.0) { continue; }
            let l = interp_nan(center, wl, lsf_rows[i]);
            if !(l.is_finite() && l > 0.0) { continue; }
            // `sigma_obs[i]**2 - lsf_here**2` on np.float64 scalars: npy_pow (C pow), not a product
            let is2 = np_sq(s) - np_sq(l);
            if is2 >= 0.0 { result[i] = (c_kms * is2.sqrt() / center) as f32; }
        }
        out.push((format!("sigma_kms_{key}"), result));
    }
    Ok(out)
}

/// Per-line average fit-quality table: `line`, `wl`, then X_sq_avg/RMS_avg/fr_avg for np, pm, pek and best.
#[derive(Clone, Debug, PartialEq)]
pub struct QualityTable { pub line: Vec<String>, pub wl: Vec<f64>, pub cols: Vec<(String, Vec<f64>)> }

/// NumPy `add.reduce(axis=0)` of a stack of rows: starts from row 0, then adds the others in order.
fn sum_axis0(rows: impl Iterator<Item = Vec<f64>>) -> Vec<f64> {
    let mut acc: Option<Vec<f64>> = None;
    for r in rows {
        acc = Some(match acc { None => r, Some(mut a) => { for (x, y) in a.iter_mut().zip(&r) { *x = *x + *y; } a } });
    }
    acc.unwrap_or_default()
}

fn sum_axis0_n(rows: Vec<Vec<f64>>, nw: usize) -> Vec<f64> { if rows.is_empty() { vec![0.0; nw] } else { sum_axis0(rows.into_iter()) } }

/// `np.searchsorted(a, v, side)`.
fn searchsorted(a: &[f64], v: f64, right: bool) -> usize {
    if right { a.partition_point(|&x| x <= v) } else { a.partition_point(|&x| x < v) }
}

/// `dap_core.build_average_emission_quality_table(wl, gas, err, bad, models, tab_el, reference_pm)`.
/// `models` keeps the dict order; `el_id`/`el_wl` are the `tab_el` columns (`str(id).strip()` text);
/// `ref_names`/`ref_cols`/`ref_nrows` describe `reference_pm`.
pub fn build_average_emission_quality_table(wl: &[f64], gas: &[Vec<f64>], err: &[Vec<f64>], bad: &[Vec<bool>],
                                            models: &[(String, Vec<Vec<f64>>)], el_id: &[String], el_wl: &[f64],
                                            ref_names: &[String], ref_cols: &[Vec<f64>], ref_nrows: usize)
                                            -> Result<QualityTable, ModelError> {
    let nf = gas.len();
    let nw = gas.first().map_or(0, |r| r.len());
    if err.len() != nf || bad.len() != nf || (0..nf).any(|i| gas[i].len() != nw || err[i].len() != nw || bad[i].len() != nw) {
        return Err(ModelError::Value("Average-quality spectrum, error and mask shapes must match".into()));
    }
    if wl.len() != nw { return Err(ModelError::Value("Average-quality wavelength grid size mismatch".into())); }
    let mut results: Vec<(String, (Vec<f64>, Vec<f64>, Vec<f64>))> = Vec::new();
    for (suffix, model) in models {
        if model.len() != nf || model.iter().any(|r| r.len() != nw) {
            return Err(ModelError::Value(format!("Average-quality {suffix} model shape mismatch")));
        }
        let ok = |i: usize, k: usize| !bad[i][k] && gas[i][k].is_finite() && model[i][k].is_finite() && err[i][k].is_finite() && err[i][k] > 0.0;
        let n: Vec<i64> = (0..nw).map(|k| (0..nf).filter(|&i| ok(i, k)).count() as i64).collect();
        let ds = sum_axis0_n((0..nf).map(|i| (0..nw).map(|k| if ok(i, k) { gas[i][k] } else { 0.0 }).collect()).collect(), nw);
        let ms = sum_axis0_n((0..nf).map(|i| (0..nw).map(|k| if ok(i, k) { model[i][k] } else { 0.0 }).collect()).collect(), nw);
        let es = sum_axis0_n((0..nf).map(|i| (0..nw).map(|k| if ok(i, k) { err[i][k] * err[i][k] } else { 0.0 }).collect()).collect(), nw);
        let (mut g, mut m, mut e) = (vec![f64::NAN; nw], vec![f64::NAN; nw], vec![f64::NAN; nw]);
        for k in 0..nw {
            if n[k] > 0 { let c = n[k] as f64; g[k] = ds[k] / c; m[k] = ms[k] / c; e[k] = es[k].sqrt() / c; }
        }
        if let Some(x) = results.iter_mut().find(|x| x.0 == *suffix) { x.1 = (g, m, e); } else { results.push((suffix.clone(), (g, m, e))); }
    }
    let sfx = ["np", "pm", "pek", "best"];
    let mut t = QualityTable { line: vec![], wl: vec![], cols: vec![] };
    if !el_id.is_empty() {
        for s in sfx { for p in ["X_sq_avg", "RMS_avg", "fr_avg"] { t.cols.push((format!("{p}_{s}"), vec![])); } }
    }
    let col = |n: &str| ref_names.iter().position(|x| x == n);
    for (id, &w) in el_id.iter().zip(el_wl) {
        let key = format!("{}_{:.2}", id.trim(), w);
        let (kv, kd) = (col(&format!("vel_{key}_pm")), col(&format!("disp_{key}_pm")));
        let (v, sigma) = match (kv, kd) { (Some(a), Some(b)) if ref_nrows == 1 => (ref_cols[a][0], ref_cols[b][0]), _ => (f64::NAN, f64::NAN) };
        let (lo, hi) = if v.is_finite() && sigma.is_finite() && sigma > 0.0 {
            let center = w * (1.0 + v / 299792.458);
            (searchsorted(wl, center - 3.0 * sigma, false), searchsorted(wl, center + 3.0 * sigma, true))
        } else { (0, 0) };
        t.line.push(key); t.wl.push(w);
        for (j, s) in sfx.iter().enumerate() {
            let (mut chi, mut rms, mut fr) = (f64::NAN, f64::NAN, f64::NAN);
            if let Some((_, (g, m, e))) = results.iter().find(|x| x.0 == *s) {
                if hi > lo {
                    let idx: Vec<usize> = (lo..hi).filter(|&k| g[k].is_finite() && m[k].is_finite() && e[k].is_finite() && e[k] > 0.0).collect();
                    let nn = idx.len();
                    if nn > 0 {
                        let resid: Vec<f64> = idx.iter().map(|&k| g[k] - m[k]).collect();
                        rms = (np_sum(&resid.iter().map(|r| r * r).collect::<Vec<_>>()) / nn as f64).sqrt();
                        let norm = np_sum(&idx.iter().map(|&k| g[k].abs()).collect::<Vec<_>>());
                        if norm > 0.0 && norm.is_finite() { fr = np_sum(&resid.iter().map(|r| r.abs()).collect::<Vec<_>>()) / norm; }
                        if nn > 3 {
                            chi = np_sum(&resid.iter().zip(&idx).map(|(r, &k)| { let q = r / e[k]; q * q }).collect::<Vec<_>>()) / (nn - 3) as f64;
                        }
                    }
                }
            }
            t.cols[3 * j].1.push(chi); t.cols[3 * j + 1].1.push(rms); t.cols[3 * j + 2].1.push(fr);
        }
    }
    Ok(t)
}

/// A 1-D astropy table column as seen by `np.ma.asarray(col, dtype=float).filled(nan)`: float/int/bool data with
/// an optional mask, text (converted with Python `float()`; any failure raises ValueError and the column is
/// skipped), or anything else (multi-dimensional or not convertible: skipped).
#[derive(Clone, Debug)]
pub enum TabCol { Num(Vec<f64>, Option<Vec<bool>>), Text(Vec<String>), Other,
    /// An integer-dtype column (data, mask).
    Int(Vec<i64>, Option<Vec<bool>>) }

impl TabCol {
    /// `np.ma.asarray(col, dtype=float).filled(np.nan)`; None where NumPy raises TypeError/ValueError or ndim != 1.
    pub(crate) fn as_float(&self) -> Option<Vec<f64>> {
        match self {
            TabCol::Num(v, m) => Some(match m { Some(m) => v.iter().zip(m).map(|(&x, &b)| if b { f64::NAN } else { x }).collect(), None => v.clone() }),
            TabCol::Text(v) => v.iter().map(|s| py_float(s)).collect(),
            TabCol::Int(v, m) => Some(v.iter().enumerate().map(|(i, &x)| if m.as_ref().is_some_and(|m| m[i]) { f64::NAN } else { x as f64 }).collect()),
            TabCol::Other => None,
        }
    }
}

/// An astropy table: ordered (name, column) pairs and its length.
#[derive(Clone, Debug)]
pub struct Tab { pub names: Vec<String>, pub cols: Vec<TabCol>, pub len: usize }

/// One `AVG_PARAM_STATS` row: (source, parameter, N_fibers, N_error, mean, std, error). The table is declared
/// U16/U160, but astropy `add_row` widens string columns, so values are never truncated.
pub type StatRow = (String, String, i64, i64, f64, f64, f64);

fn mean_std(x: &[f64]) -> (f64, f64) {
    let n = x.len();
    let mean = np_sum(x) / n as f64;
    let std = if n > 1 {
        let d: Vec<f64> = x.iter().map(|&v| (v - mean) * (v - mean)).collect();
        (np_sum(&d) / (n - 1) as f64).sqrt()
    } else { f64::NAN };
    (mean, std)
}

/// NumPy float `%` (np.remainder): fmod with the result taking the divisor's sign.
fn np_fmod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 && ((m < 0.0) != (b < 0.0)) { m + b } else if m == 0.0 { 0.0f64.copysign(b) } else { m }
}

/// `dap_core.build_average_measurement_statistics_table(tab_pt, measurement_tables, expnum)`.
/// `ra`/`dec` are the PT columns (None mask entries already NaN), `n_pt = len(tab_pt)`; `tables` keeps the dict
/// order with None entries skipped by the caller passing `None`.
pub fn build_average_measurement_statistics_table(ra: &[f64], dec: &[f64], n_pt: usize, tables: &[(String, Option<Tab>)],
                                                  expnum: Option<i64>) -> Result<Vec<StatRow>, ModelError> {
    if ra.len() != dec.len() { return Err(ModelError::Value("PT ra and dec must be aligned one-dimensional columns".into())); }
    let valid: Vec<usize> = (0..ra.len()).filter(|&i| ra[i].is_finite() && dec[i].is_finite()).collect();
    let n_coords = valid.len() as i64;
    let (mut ra_mean, mut dec_mean) = (f64::NAN, f64::NAN);
    if n_coords > 0 {
        let d2r = std::f64::consts::PI / 180.0;
        let theta: Vec<f64> = valid.iter().map(|&i| np_fmod(ra[i], 360.0) * d2r).collect();
        let n = theta.len() as f64;
        let sine = np_sum(&theta.iter().map(|t| t.sin()).collect::<Vec<_>>()) / n;
        let cosine = np_sum(&theta.iter().map(|t| t.cos()).collect::<Vec<_>>()) / n;
        if sine.hypot(cosine) > 1.0e-12 { ra_mean = np_fmod(sine.atan2(cosine) * (180.0 / std::f64::consts::PI), 360.0); }
        dec_mean = np_sum(&valid.iter().map(|&i| dec[i]).collect::<Vec<_>>()) / n;
    }
    let exp_mean = match expnum { Some(e) if e >= 0 => e as f64, _ => f64::NAN };
    let mut rows: Vec<StatRow> = Vec::new();
    for (p, m, n) in [("EXPNUM", exp_mean, n_pt as i64), ("RA_MEAN", ra_mean, n_coords), ("DEC_MEAN", dec_mean, n_coords)] {
        rows.push(("META".into(), p.into(), n, 0, m, f64::NAN, f64::NAN));
    }
    for (source, table) in tables {
        let Some(t) = table else { continue };
        let rsp_k = if source == "COEFFS" { t.names.iter().position(|n| n == "rsp") } else { None };
        let subgroups: Vec<(Option<i64>, Vec<bool>)> = match rsp_k {
            Some(k) => {
                let ids: Vec<i64> = match &t.cols[k] {
                    TabCol::Num(v, _) => v.iter().map(|&x| if x.is_finite() && x.abs() < 9.2e18 { x as i64 } else { i64::MIN }).collect(),
                    TabCol::Text(v) => v.iter().map(|s| s.trim().parse::<i64>().map_err(|_| ModelError::Value(format!("ValueError: invalid literal for int() with base 10: '{s}'")))).collect::<Result<_, _>>()?,
                    TabCol::Int(v, _) => v.clone(),
                    TabCol::Other => return Err(ModelError::Value("COEFFS rsp column is not one-dimensional".into())),
                };
                let mut u = ids.clone(); u.sort(); u.dedup();
                u.into_iter().map(|k| (Some(k), ids.iter().map(|&x| x == k).collect())).collect()
            }
            None => vec![(None, vec![true; t.len])],
        };
        for (ci, column) in t.names.iter().enumerate() {
            let ecol = format!("e_{column}");
            if column.starts_with("e_") { continue; }
            let Some(ei) = t.names.iter().position(|n| *n == ecol) else { continue };
            let (Some(values), Some(errors)) = (t.cols[ci].as_float(), t.cols[ei].as_float()) else { continue };
            if errors.len() != values.len() { continue; }
            for (rsp, sub) in &subgroups {
                let has_m: Vec<bool> = (0..values.len()).map(|i| sub[i] && values[i].is_finite()).collect();
                let n = has_m.iter().filter(|&&b| b).count();
                if n == 0 { continue; }
                let has_e: Vec<usize> = (0..values.len()).filter(|&i| has_m[i] && errors[i].is_finite() && errors[i] > 0.0).collect();
                let ne = has_e.len();
                let x: Vec<f64> = (0..values.len()).filter(|&i| has_m[i]).map(|i| values[i]).collect();
                let (mean, std) = mean_std(&x);
                let scatter = if n > 1 { std * std / n as f64 } else { 0.0 };
                let meas = np_sum(&has_e.iter().map(|&i| errors[i] * errors[i]).collect::<Vec<_>>()) / (n * n) as f64;
                let error = if n > 1 || ne > 0 { (scatter + meas).sqrt() } else { f64::NAN };
                let parameter = match rsp { None => column.clone(), Some(r) => format!("{column}[rsp={r}]") };
                rows.push((source.clone(), parameter, n as i64, ne as i64, mean, std, error));
            }
        }
    }
    Ok(rows)
}

/// `dap_core.add_average_xsq_statistics(tab_avg_stats, measurement_tables)`: the rows it appends.
pub fn add_average_xsq_statistics(tables: &[(String, Option<Tab>)]) -> Vec<StatRow> {
    let mut rows = Vec::new();
    for (source, table) in tables {
        let Some(t) = table else { continue };
        for (ci, name) in t.names.iter().enumerate() {
            if !(name == "X_sq" || name.starts_with("X_sq_")) { continue; }
            let Some(data) = t.cols[ci].as_float() else { continue };
            let values: Vec<f64> = data.into_iter().filter(|v| v.is_finite()).collect();
            let n = values.len();
            if n == 0 { continue; }
            let (mean, std) = mean_std(&values);
            let error = if n > 1 { std / (n as f64).sqrt() } else { f64::NAN };
            rows.push((source.clone(), name.clone(), n as i64, 0, mean, std, error));
        }
    }
    rows
}

impl TabCol {
    /// `np.asarray(col, dtype=float)` (masked entries keep their stored data).
    fn as_float_raw(&self) -> Result<Vec<f64>, ModelError> {
        match self {
            TabCol::Num(v, _) => Ok(v.clone()),
            TabCol::Text(v) => v.iter().map(|s| py_float(s).ok_or_else(|| ModelError::Value(format!("ValueError: could not convert string to float: '{s}'")))).collect(),
            TabCol::Int(v, _) => Ok(v.iter().map(|&x| x as f64).collect()),
            TabCol::Other => Err(ModelError::Value("column is not one-dimensional".into())),
        }
    }
}

impl Tab {
    pub fn col(&self, name: &str) -> Option<&TabCol> { self.names.iter().position(|n| n == name).map(|k| &self.cols[k]) }
    /// `tab[name] = values`: replaces an existing column in place, otherwise appends.
    pub fn set(&mut self, name: &str, c: TabCol) {
        match self.names.iter().position(|n| n == name) { Some(k) => self.cols[k] = c, None => { self.names.push(name.to_string()); self.cols.push(c); } }
    }
}

fn mean_sq_sqrt(r: &[f64]) -> f64 { (np_sum(&r.iter().map(|x| x * x).collect::<Vec<_>>()) / r.len() as f64).sqrt() }
fn sum_abs(r: &[f64]) -> f64 { np_sum(&r.iter().map(|x| x.abs()).collect::<Vec<_>>()) }
fn chi_sum(r: &[f64], e: &[f64]) -> f64 { np_sum(&r.iter().zip(e).map(|(a, b)| { let q = a / b; q * q }).collect::<Vec<_>>()) }

fn parse_rest(key: &str) -> Result<f64, ModelError> {
    let tail = key.rsplit('_').next().unwrap_or("");
    py_float(tail).ok_or_else(|| ModelError::Value(format!("ValueError: could not convert string to float: '{tail}'")))
}

/// Python slice `s[a:len(s)-b]` on characters.
fn mid(s: &str, a: usize, b: usize) -> String {
    let ch: Vec<char> = s.chars().collect();
    let end = ch.len().saturating_sub(b);
    if a < end { ch[a..end].iter().collect() } else { String::new() }
}

fn check_spectra(gas: &[Vec<f64>], err: &[Vec<f64>]) -> bool {
    let nw = gas.first().map_or(0, |r| r.len());
    err.len() == gas.len() && gas.iter().zip(err).all(|(g, e)| g.len() == nw && e.len() == nw)
}

/// `dap_core.add_emission_fit_quality(tab, wl, gas, model, err, bad_pixel_mask, suffix)` in place on `tab`.
pub fn add_emission_fit_quality(tab: &mut Tab, wl: &[f64], gas: &[Vec<f64>], model: &[Vec<f64>], err: &[Vec<f64>],
                                bad: Option<&[Vec<bool>]>, suffix: &str) -> Result<(), ModelError> {
    if !check_spectra(gas, err) || !check_spectra(gas, model) {
        return Err(ModelError::Value("Gas data, emission model and errors must share a spectrum/RSS shape".into()));
    }
    let nw = gas.first().map_or(0, |r| r.len());
    if wl.len() != nw && !gas.is_empty() { return Err(ModelError::Value("Wavelength grid must match the spectrum pixel dimension".into())); }
    if !wl.windows(2).all(|p| p[1] - p[0] > 0.0) { return Err(ModelError::Value("Fit-quality wavelength grid must be strictly increasing".into())); }
    if tab.len != gas.len() { return Err(ModelError::Value("Table must contain one row per model spectrum".into())); }
    if !matches!(suffix, "" | "_pm" | "_pek") { return Err(ModelError::Value("Only NP, PM and PEK suffix conventions are supported".into())); }
    if let Some(b) = bad { if !check_spectra(gas, &b.iter().map(|r| vec![0.0; r.len()]).collect::<Vec<_>>()) || b.len() != gas.len() {
        return Err(ModelError::Value("Original bad-pixel mask must match the spectral data".into())); } }
    let n = tab.len;
    let valid: Vec<Vec<bool>> = (0..n).map(|i| (0..nw).map(|k| !bad.is_some_and(|b| b[i][k]) && wl[k].is_finite() && gas[i][k].is_finite()
        && model[i][k].is_finite() && err[i][k].is_finite() && err[i][k] > 0.0).collect()).collect();
    let delta: Vec<Vec<f64>> = (0..n).map(|i| (0..nw).map(|k| gas[i][k] - model[i][k]).collect()).collect();
    let keys: Vec<String> = tab.names.iter().filter(|c| c.starts_with("flux_") &&
        if suffix.is_empty() { !(c.ends_with("_pm") || c.ends_with("_pek")) } else { c.ends_with(suffix) })
        .map(|c| mid(c, 5, suffix.len())).collect();
    let mut counts = vec![0i64; n];
    let mut metrics: Vec<(String, Vec<f64>)> = Vec::new();
    for key in &keys {
        let cols: Vec<String> = ["flux", "vel", "disp"].iter().map(|f| format!("{f}_{key}{suffix}")).collect();
        if !cols.iter().all(|c| tab.col(c).is_some()) { return Err(ModelError::Key(format!("Missing fit-parameter columns for {key}{suffix}"))); }
        let fl = tab.col(&cols[0]).unwrap().as_float_raw()?;
        let ve = tab.col(&cols[1]).unwrap().as_float_raw()?;
        let wd = tab.col(&cols[2]).unwrap().as_float_raw()?;
        let measurable: Vec<bool> = (0..n).map(|i| fl[i].is_finite() && ve[i].is_finite() && wd[i].is_finite() && wd[i] > 0.0).collect();
        for i in 0..n { counts[i] += measurable[i] as i64; }
        let rest = parse_rest(key)?;
        let (mut lc, mut lr, mut lf) = (vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n]);
        for i in (0..n).filter(|&i| measurable[i]) {
            let center = rest * (1.0 + ve[i] / 299792.458);
            let lo = searchsorted(wl, center - 3.0 * wd[i], false);
            let hi = searchsorted(wl, center + 3.0 * wd[i], true);
            if hi <= lo { continue; }
            let idx: Vec<usize> = (lo..hi).filter(|&k| valid[i][k]).collect();
            if idx.is_empty() { continue; }
            let r: Vec<f64> = idx.iter().map(|&k| delta[i][k]).collect();
            lr[i] = mean_sq_sqrt(&r);
            let den = sum_abs(&idx.iter().map(|&k| gas[i][k]).collect::<Vec<_>>());
            if den.is_finite() && den > 0.0 { lf[i] = sum_abs(&r) / den; }
            if idx.len() > 3 { lc[i] = chi_sum(&r, &idx.iter().map(|&k| err[i][k]).collect::<Vec<_>>()) / (idx.len() - 3) as f64; }
        }
        for (p, v) in [("X_sq", lc), ("RMS", lr), ("fr", lf)] {
            let name = format!("{p}_{key}{suffix}");
            match metrics.iter_mut().find(|m| m.0 == name) { Some(m) => m.1 = v, None => metrics.push((name, v)) }
        }
    }
    let (mut gc, mut gr) = (vec![f64::NAN; n], vec![f64::NAN; n]);
    for i in 0..n {
        let idx: Vec<usize> = (0..nw).filter(|&k| valid[i][k]).collect();
        if idx.is_empty() || counts[i] == 0 { continue; }
        let r: Vec<f64> = idx.iter().map(|&k| delta[i][k]).collect();
        gr[i] = mean_sq_sqrt(&r);
        let dof = idx.len() as i64 - 3 * counts[i];
        if dof > 0 { gc[i] = chi_sum(&r, &idx.iter().map(|&k| err[i][k]).collect::<Vec<_>>()) / dof as f64; }
    }
    let gs = match suffix { "_pm" => "_pm", "_pek" => "_PEK", _ => "" };
    tab.set(&format!("X_sq{gs}"), TabCol::Num(gc, None));
    tab.set(&format!("RMS{gs}"), TabCol::Num(gr, None));
    for (k, v) in metrics { tab.set(&k, TabCol::Num(v, None)); }
    Ok(())
}

/// A catalogue line: raw `id` text (bytes already decoded) and rest wavelength.
#[derive(Clone, Debug)]
pub struct LineRef { pub id: String, pub wl: f64 }

fn line_key(l: &LineRef) -> String { format!("{}_{:.2}", l.id.trim(), l.wl) }

/// Column of the BEST table.
#[derive(Clone, Debug, PartialEq)]
pub enum BestCol { Copy(Vec<f64>, Option<Vec<bool>>), CopyText(Vec<String>), F(Vec<f64>), I8(Vec<i8>), B(Vec<bool>), S(Vec<String>) }

#[derive(Clone, Debug, Default)]
pub struct BestTable { pub names: Vec<String>, pub cols: Vec<BestCol> }

impl BestTable {
    fn set(&mut self, name: &str, c: BestCol) {
        match self.names.iter().position(|n| n == name) { Some(k) => self.cols[k] = c, None => { self.names.push(name.to_string()); self.cols.push(c); } }
    }
    fn get(&mut self, name: &str) -> &mut BestCol { let k = self.names.iter().position(|n| n == name).unwrap(); &mut self.cols[k] }
    fn put_f(&mut self, name: &str, i: usize, v: f64) { if let BestCol::F(c) = self.get(name) { c[i] = v; } }
}

/// Arguments of `select_best_emission_lines` after the tables.
pub struct BestArgs<'a> {
    pub wl: &'a [f64],
    pub gas: &'a [Vec<f64>],
    pub err: &'a [Vec<f64>],
    pub bad: Option<&'a [Vec<bool>]>,
    pub clusters: Option<&'a [Vec<LineRef>]>,
    /// `excluded_lines`, shape (n_fiber, n_lines).
    pub excluded: Option<&'a [Vec<bool>]>,
    /// `method_limits` in dict order: ((method, key), mask).
    pub limits: &'a [((String, String), Vec<bool>)],
    pub retain_partial: bool,
}

/// `fetch(tab, field, key, suffix)` inside `select_best_emission_lines`.
fn fetch(tab: &Tab, field: &str, key: &str, suffix: &str, nf: usize) -> Result<Vec<f64>, ModelError> {
    let conv = |c: &TabCol| c.as_float().ok_or_else(|| ModelError::Value("ValueError: could not convert column to float".into()));
    let name = format!("{field}_{key}{suffix}");
    if let Some(c) = tab.col(&name) { return conv(c); }
    let (prefix, number) = key.rsplit_once('_').unwrap();
    let head = format!("{field}_{prefix}_");
    let num = py_float(number).ok_or_else(|| ModelError::Value(format!("ValueError: could not convert string to float: '{number}'")))?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let alts: Vec<usize> = tab.names.iter().enumerate().filter(|(_, col)| {
        let Some(rest) = col.strip_prefix(&head) else { return false };
        let Some(m) = rest.strip_suffix(suffix) else { return false };
        let ok = match m.split_once('.') { Some((a, b)) => digits(a) && digits(b), None => digits(m) };
        ok && (m.parse::<f64>().unwrap() - num).abs() < 0.004
    }).map(|(k, _)| k).collect();
    if alts.len() > 1 { return Err(ModelError::Value(format!("Ambiguous {field} columns for {key}{suffix}"))); }
    if let Some(&k) = alts.first() { return conv(&tab.cols[k]); }
    Ok(vec![f64::NAN; nf])
}

fn pmin(a: f64, b: f64) -> f64 { if b < a { b } else { a } }
fn pmax(a: f64, b: f64) -> f64 { if b > a { b } else { a } }

/// `dap_core.select_best_emission_lines(tab_el, tab_fe, tab_PM, tab_PEK, ...)`. `tabs` are the NP, PM and PEK
/// tables (None when not supplied); their `X_sq_<key><suffix>` columns are updated in place as in Python.
pub fn select_best_emission_lines(tab_el: &[LineRef], tabs: &mut [Option<Tab>; 3], a: &BestArgs) -> Result<BestTable, ModelError> {
    let (wave, gas, errors) = (a.wl, a.gas, a.err);
    if !check_spectra(gas, errors) { return Err(ModelError::Value("BEST gas and error spectra must have matching shapes".into())); }
    let nw = gas.first().map_or(0, |r| r.len());
    if wave.len() != nw || !wave.windows(2).all(|p| p[1] - p[0] > 0.0) {
        return Err(ModelError::Value("BEST wavelength grid must be increasing and match spectra".into()));
    }
    let nf = gas.len();
    if let Some(b) = a.bad { if b.len() != nf || b.iter().any(|r| r.len() != nw) { return Err(ModelError::Value("BEST bad-pixel mask must match spectra".into())); } }
    let meta = [("NP", ""), ("PM", "_pm"), ("PEK", "_pek")];
    let avail: Vec<usize> = (0..3).filter(|&k| tabs[k].is_some()).collect();
    if avail.is_empty() { return Err(ModelError::Value("No emission-line tables supplied for BEST selection".into())); }
    for &k in &avail { if tabs[k].as_ref().unwrap().len != nf { return Err(ModelError::Value(format!("{} table fiber count does not agree", meta[k].0))); } }
    let keys: Vec<String> = tab_el.iter().map(line_key).collect();
    let mut excluded: Vec<(String, Vec<bool>)> = Vec::new();
    if let Some(ex) = a.excluded {
        for (j, key) in keys.iter().enumerate() {
            let col: Vec<bool> = ex.iter().map(|r| r[j]).collect();
            match excluded.iter_mut().find(|e| e.0 == *key) { Some(e) => e.1 = col, None => excluded.push((key.clone(), col)) }
        }
    }
    let excl = |key: &str| excluded.iter().find(|e| e.0 == key).map(|e| &e.1);
    let limit = |m: &str, key: &str| a.limits.iter().find(|l| l.0 .0 == m && l.0 .1 == key).map(|l| &l.1);
    // score_source[method][key] = (flux, vel, disp)
    let mut score: Vec<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>> = Vec::new();
    for &k in &avail {
        let t = tabs[k].as_ref().unwrap();
        let mut per = Vec::new();
        for key in &keys {
            per.push((fetch(t, "flux", key, meta[k].1, nf)?, fetch(t, "vel", key, meta[k].1, nf)?, fetch(t, "disp", key, meta[k].1, nf)?));
        }
        score.push(per);
    }
    let kidx = |key: &str| keys.iter().rposition(|k| k == key).unwrap();
    let mut groups: Vec<Vec<String>> = Vec::new();
    let mut assigned: Vec<String> = Vec::new();
    if let Some(cl) = a.clusters {
        for c in cl {
            let mut g: Vec<String> = Vec::new();
            for l in c { let key = line_key(l); if keys.contains(&key) && !assigned.contains(&key) { g.push(key); } }
            if !g.is_empty() { assigned.extend(g.iter().cloned()); groups.push(g); }
        }
    }
    for key in &keys { if !assigned.contains(key) { groups.push(vec![key.clone()]); } }
    let mut best = BestTable::default();
    for col in ["id", "id_fib"] {
        if let Some(c) = avail.iter().find_map(|&k| tabs[k].as_ref().unwrap().col(col)) {
            best.set(col, match c { TabCol::Num(v, m) => BestCol::Copy(v.clone(), m.clone()), TabCol::Text(s) => BestCol::CopyText(s.clone()),
                                    TabCol::Int(v, m) => BestCol::Copy(v.iter().map(|&x| x as f64).collect(), m.clone()),
                                    TabCol::Other => return Err(ModelError::Value("multi-dimensional id column".into())) });
        }
    }
    if !best.names.iter().any(|n| n == "id_fib") { best.set("id_fib", BestCol::Copy((0..nf).map(|i| i as f64).collect(), None)); }
    let copied = ["flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW", "sigma_kms"];
    let has_flags = avail.iter().any(|&k| tabs[k].as_ref().unwrap().names.iter().any(|c| c.starts_with("fbound_")));
    for key in &keys {
        if has_flags { best.set(&format!("fbound_{key}_best"), BestCol::I8(vec![-1; nf])); }
        for f in copied.iter().chain(["X_sq", "RMS", "fr"].iter()) { best.set(&format!("{f}_{key}_best"), BestCol::F(vec![f64::NAN; nf])); }
        best.set(&format!("best_method_{key}_best"), BestCol::S(vec![String::new(); nf]));
    }
    let c_kms = 299792.458;
    let base_valid: Vec<Vec<bool>> = (0..nf).map(|i| (0..nw).map(|k| !a.bad.is_some_and(|b| b[i][k]) && gas[i][k].is_finite()
        && errors[i][k].is_finite() && errors[i][k] > 0.0).collect()).collect();
    let na = avail.len();
    for group in &groups {
        let mut selected = vec![-1i64; nf];
        let mut sel_chi = vec![f64::INFINITY; nf];
        let mut sel_rms = vec![f64::NAN; nf];
        let mut sel_fr = vec![f64::NAN; nf];
        let mut line_chi: Vec<Vec<Vec<f64>>> = vec![vec![vec![f64::NAN; nf]; group.len()]; na];
        let mut mvalid: Vec<Vec<bool>> = Vec::new();
        for (m, &k) in avail.iter().enumerate() {
            let mut v = vec![true; nf];
            for key in group {
                let (fl, ve, di) = &score[m][kidx(key)];
                let ex = excl(key); let li = limit(meta[k].0, key);
                for i in 0..nf {
                    let c = (fl[i].is_finite() && ve[i].is_finite() && di[i].is_finite() && di[i] > 0.0)
                        || ex.is_some_and(|e| e[i]) || li.is_some_and(|l| l[i]);
                    v[i] = v[i] && c;
                }
            }
            mvalid.push(v);
        }
        let limited_at = |m: usize, key: &str, i: usize| limit(meta[avail[m]].0, key).is_some_and(|l| l[i]);
        // eline sum of the active keys for one method over `x`
        let model_of = |m: usize, active: &[String], i: usize, x: &[f64]| -> Result<Vec<f64>, ModelError> {
            let mut model = vec![0.0; x.len()];
            for key in active {
                if limited_at(m, key, i) { continue; }
                let rest = parse_rest(key)?;
                let (fl, ve, di) = &score[m][kidx(key)];
                crate::elines::eline_add(&mut model, x, rest, fl[i], di[i], ve[i], 1.0);
            }
            Ok(model)
        };
        for i in 0..nf {
            let active: Vec<String> = group.iter().filter(|key| excl(key).map_or(true, |e| !e[i])).cloned().collect();
            if active.is_empty() { continue; }
            let (mut lo_w, mut hi_w) = (f64::INFINITY, f64::NEG_INFINITY);
            for m in 0..na {
                if !mvalid[m][i] { continue; }
                for key in &active {
                    if limited_at(m, key, i) { continue; }
                    let rest = parse_rest(key)?;
                    let (_, ve, di) = &score[m][kidx(key)];
                    let center = rest * (1.0 + ve[i] / c_kms);
                    lo_w = pmin(lo_w, center - 3.0 * di[i]);
                    hi_w = pmax(hi_w, center + 3.0 * di[i]);
                }
            }
            if lo_w.is_finite() && hi_w.is_finite() && hi_w > lo_w {
                let lo = searchsorted(wave, lo_w, false);
                let hi = searchsorted(wave, hi_w, true).max(lo);
                let common: Vec<usize> = (lo..hi).filter(|&k| base_valid[i][k]).collect();
                let dof = common.len() as i64 - 3 * active.len() as i64;
                if dof > 0 {
                    let x = &wave[lo..hi];
                    for m in 0..na {
                        if !mvalid[m][i] { continue; }
                        let model = model_of(m, &active, i, x)?;
                        let res: Vec<f64> = common.iter().map(|&k| gas[i][k] - model[k - lo]).collect();
                        let chi = chi_sum(&res, &common.iter().map(|&k| errors[i][k]).collect::<Vec<_>>()) / dof as f64;
                        if !chi.is_finite() { continue; }
                        // method_cluster_chi is never read
                        if chi >= sel_chi[i] { continue; }
                        sel_chi[i] = chi;
                        selected[i] = m as i64;
                        sel_rms[i] = mean_sq_sqrt(&res);
                        let den = sum_abs(&common.iter().map(|&k| gas[i][k]).collect::<Vec<_>>());
                        sel_fr[i] = if den.is_finite() && den > 0.0 { sum_abs(&res) / den } else { f64::NAN };
                    }
                }
            }
            for tk in &active {
                let (mut lo_w, mut hi_w) = (f64::INFINITY, f64::NEG_INFINITY);
                for m in 0..na {
                    if !mvalid[m][i] || limited_at(m, tk, i) { continue; }
                    let (_, ve, di) = &score[m][kidx(tk)];
                    let rest = parse_rest(tk)?;
                    let center = rest * (1.0 + ve[i] / c_kms);
                    lo_w = pmin(lo_w, center - 3.0 * di[i]);
                    hi_w = pmax(hi_w, center + 3.0 * di[i]);
                }
                if !(lo_w.is_finite() && hi_w.is_finite() && hi_w > lo_w) { continue; }
                let lo = searchsorted(wave, lo_w, false);
                let hi = searchsorted(wave, hi_w, true).max(lo);
                let common: Vec<usize> = (lo..hi).filter(|&k| base_valid[i][k]).collect();
                let dof = common.len() as i64 - 3;
                if dof <= 0 { continue; }
                let x = &wave[lo..hi];
                for m in 0..na {
                    if !mvalid[m][i] { continue; }
                    let model = model_of(m, &active, i, x)?;
                    let res: Vec<f64> = common.iter().map(|&k| gas[i][k] - model[k - lo]).collect();
                    let chi = chi_sum(&res, &common.iter().map(|&k| errors[i][k]).collect::<Vec<_>>()) / dof as f64;
                    if chi.is_finite() { let g = group.iter().position(|g| g == tk).unwrap(); line_chi[m][g][i] = chi; }
                }
            }
        }
        for (g, key) in group.iter().enumerate() {
            for (m, &k) in avail.iter().enumerate() {
                let t = tabs[k].as_mut().unwrap();
                let name = format!("X_sq_{key}{}", meta[k].1);
                if t.col(&name).is_some() { t.set(&name, TabCol::Num(line_chi[m][g].clone(), None)); }
            }
        }
        for key in group {
            for (m, &k) in avail.iter().enumerate() {
                let suffix = meta[k].1;
                let ex = excl(key);
                let mut choose: Vec<bool> = (0..nf).map(|i| selected[i] == m as i64 && !ex.is_some_and(|e| e[i])).collect();
                if let Some(li) = limit(meta[k].0, key) {
                    let lc = format!("limit_{key}_best");
                    if !best.names.contains(&lc) { best.set(&lc, BestCol::B(vec![false; nf])); }
                    if let BestCol::B(c) = best.get(&lc) { for i in 0..nf { if choose[i] && li[i] { c[i] = true; } } }
                    for i in 0..nf { choose[i] = choose[i] && !li[i]; }
                }
                if !choose.iter().any(|&b| b) { continue; }
                let t = tabs[k].as_ref().unwrap();
                for f in copied {
                    let v = fetch(t, f, key, suffix, nf)?;
                    for i in (0..nf).filter(|&i| choose[i]) { best.put_f(&format!("{f}_{key}_best"), i, v[i]); }
                }
                let flag = format!("fbound_{key}{suffix}");
                if has_flags {
                    if let Some(c) = t.col(&flag) {
                        let v = c.as_float_raw()?;
                        if let BestCol::I8(b) = best.get(&format!("fbound_{key}_best")) { for i in (0..nf).filter(|&i| choose[i]) { b[i] = v[i] as i64 as i8; } }
                    }
                }
                let xs = fetch(t, "X_sq", key, suffix, nf)?;
                for i in (0..nf).filter(|&i| choose[i]) { best.put_f(&format!("X_sq_{key}_best"), i, xs[i]); }
                if let BestCol::S(s) = best.get(&format!("best_method_{key}_best")) { for i in (0..nf).filter(|&i| choose[i]) { s[i] = meta[k].0.to_string(); } }
            }
            let ex = excl(key);
            for i in (0..nf).filter(|&i| selected[i] >= 0 && !ex.is_some_and(|e| e[i])) {
                best.put_f(&format!("RMS_{key}_best"), i, sel_rms[i]);
                best.put_f(&format!("fr_{key}_best"), i, sel_fr[i]);
            }
        }
        if a.retain_partial {
            for i in (0..nf).filter(|&i| selected[i] < 0) {
                let active: Vec<String> = group.iter().filter(|key| !excl(key).is_some_and(|e| e[i])).cloned().collect();
                // candidates[method] = (model, profiles in insertion order)
                let mut cands: Vec<(usize, Vec<f64>, Vec<(String, (f64, f64))>)> = Vec::new();
                for m in 0..na {
                    let mut model = vec![0.0; nw];
                    let mut prof: Vec<(String, (f64, f64))> = Vec::new();
                    for key in &active {
                        if limited_at(m, key, i) { continue; }
                        let (fl, ve, di) = &score[m][kidx(key)];
                        let (f, v, d) = (fl[i], ve[i], di[i]);
                        if !(f.is_finite() && v.is_finite() && d.is_finite()) || d <= 0.0 { continue; }
                        let rest = parse_rest(key)?;
                        crate::elines::eline_add(&mut model, wave, rest, f, d, v, 1.0);
                        let center = rest * (1.0 + v / c_kms);
                        let b = (center - 3.0 * d, center + 3.0 * d);
                        match prof.iter_mut().find(|p| p.0 == *key) { Some(p) => p.1 = b, None => prof.push((key.clone(), b)) }
                    }
                    cands.push((m, model, prof));
                }
                for key in &active {
                    let vm: Vec<&(usize, Vec<f64>, Vec<(String, (f64, f64))>)> = cands.iter().filter(|c| c.2.iter().any(|p| p.0 == *key)).collect();
                    if vm.is_empty() { continue; }
                    let bounds: Vec<(f64, f64)> = vm.iter().map(|c| c.2.iter().find(|p| p.0 == *key).unwrap().1).collect();
                    let lo_b = bounds.iter().skip(1).fold(bounds[0].0, |acc, b| pmin(acc, b.0));
                    let hi_b = bounds.iter().skip(1).fold(bounds[0].1, |acc, b| pmax(acc, b.1));
                    let pix: Vec<usize> = (0..nw).filter(|&k| base_valid[i][k] && wave[k] >= lo_b && wave[k] <= hi_b).collect();
                    let dof = pix.len() as i64 - 3;
                    if dof <= 0 { continue; }
                    let mut sc = f64::INFINITY;
                    for c in vm {
                        let (m, model) = (c.0, &c.1);
                        let k = avail[m];
                        let suffix = meta[k].1;
                        let res: Vec<f64> = pix.iter().map(|&p| gas[i][p] - model[p]).collect();
                        let q = chi_sum(&res, &pix.iter().map(|&p| errors[i][p]).collect::<Vec<_>>()) / dof as f64;
                        if !q.is_finite() || q >= sc { continue; }
                        sc = q;
                        let t = tabs[k].as_ref().unwrap();
                        for f in copied { let v = fetch(t, f, key, suffix, nf)?[i]; best.put_f(&format!("{f}_{key}_best"), i, v); }
                        if has_flags {
                            let flag = format!("fbound_{key}{suffix}");
                            let v = match t.col(&flag) { Some(c) => c.as_float_raw()?[i] as i64 as i8, None => -1 };
                            if let BestCol::I8(b) = best.get(&format!("fbound_{key}_best")) { b[i] = v; }
                        }
                        best.put_f(&format!("X_sq_{key}_best"), i, q);
                        if let BestCol::S(s) = best.get(&format!("best_method_{key}_best")) { s[i] = meta[k].0.to_string(); }
                        best.put_f(&format!("RMS_{key}_best"), i, mean_sq_sqrt(&res));
                        let den = sum_abs(&pix.iter().map(|&p| gas[i][p]).collect::<Vec<_>>());
                        best.put_f(&format!("fr_{key}_best"), i, if den > 0.0 { sum_abs(&res) / den } else { f64::NAN });
                    }
                }
            }
        }
    }
    Ok(best)
}

/// Python `int(str)` for base-10 text: whitespace trimmed, optional sign, single underscores between digits.
pub fn py_int(s: &str) -> Option<i64> {
    let t = s.trim();
    let (sign, body) = match t.as_bytes().first() { Some(b'-') => (-1i64, &t[1..]), Some(b'+') => (1, &t[1..]), _ => (1, t) };
    let b = body.as_bytes();
    if b.is_empty() || !b[0].is_ascii_digit() || !b[b.len() - 1].is_ascii_digit() { return None; }
    for (i, &c) in b.iter().enumerate() {
        if c == b'_' { if !(b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit()) { return None; } }
        else if !c.is_ascii_digit() { return None; }
    }
    body.replace('_', "").parse::<i64>().ok().map(|v| sign * v)
}

/// `dap_core.get_input_expnum(hdr_primary, hdr_flux, tab_pt)` → (expnum, printed warning if any).
pub fn get_input_expnum(headers: [Option<&crate::pyfits::Header>; 2], tab_pt: &Tab) -> (i64, Option<String>) {
    use crate::pyfits::Value;
    for h in headers.into_iter().flatten() {
        let Some(v) = h.get("EXPNUM") else { continue };
        let n = match v {
            Value::Bool(b) => Some(*b as i64),
            Value::Int(x) | Value::NpInt(x) => Some(*x),
            Value::Float(x) | Value::NpFloat(x) => if x.is_finite() { Some(x.trunc() as i64) } else { None },
            Value::Str(s) => py_int(s),
            Value::Undefined => None,
        };
        if let Some(n) = n { return (n, None); }
    }
    for name in ["EXPNUM", "exposure", "expnum"] {
        let Some(c) = tab_pt.col(name) else { continue };
        let Some(data) = c.as_float() else { continue };
        let mut u: Vec<f64> = data.into_iter().filter(|x| x.is_finite()).collect();
        u.sort_by(|a, b| a.partial_cmp(b).unwrap());
        u.dedup();
        if u.len() == 1 && u[0].fract() == 0.0 { return (u[0] as i64, None); }
    }
    (-1, Some("# WARNING: EXPNUM unavailable in input headers/PT; using -1 in AVG_PARAM_STATS".into()))
}

/// A `str_to_bool` argument: a Python bool or any other value through `str(value)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoolArg<'a> { Bool(bool), Text(&'a str) }

/// `dap_core.str_to_bool(value)`; Err carries the argparse.ArgumentTypeError message.
pub fn str_to_bool(v: BoolArg) -> Result<bool, String> {
    match v {
        BoolArg::Bool(b) => Ok(b),
        BoolArg::Text(s) => {
            let l = s.to_lowercase();
            if ["true", "yes", "1", "on"].contains(&l.as_str()) { Ok(true) }
            else if ["false", "no", "0", "off"].contains(&l.as_str()) { Ok(false) }
            else { Err(format!("Invalid Boolean value: {s}")) }
        }
    }
}

/// `dap_core.gas_velocity_reference_lines(catalog)`: the kept-row mask.
pub fn gas_velocity_reference_lines(wl: &[f64]) -> Vec<bool> {
    wl.iter().map(|&w| w.is_finite() && (w - 6560.10).abs() > 0.05 && (w - 6300.30).abs() > 0.05).collect()
}

/// `dap_core.select_tab_el_strong(tab_el, tab_m_PM, sn_min, max_lines, min_separation)`: selected row indices of
/// `tab_el` (ascending). `ids` are `str(line['id'])` (not stripped), `pm` the one-row PM table.
pub fn select_tab_el_strong(ids: &[String], waves: &[f64], pm: &Tab, sn_min: f64, max_lines: i64, min_separation: f64)
                            -> Result<Vec<usize>, ModelError> {
    if !sn_min.is_finite() { return Err(ModelError::Value("pm_strong_sn_min must be finite".into())); }
    if max_lines < 1 { return Err(ModelError::Value("pm_strong_max_lines must be at least 1".into())); }
    if !min_separation.is_finite() || min_separation < 0.0 { return Err(ModelError::Value("pm_strong_min_separation must be nonnegative and finite".into())); }
    if pm.len != 1 { return Err(ModelError::Value("Integrated tab_m_PM must have exactly one row".into())); }
    let n = waves.len();
    if n == 0 { return Ok(vec![]); }
    if !waves.iter().all(|w| w.is_finite()) { return Err(ModelError::Value("tab_el contains nonfinite line wavelengths".into())); }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| waves[a].partial_cmp(&waves[b]).unwrap());  // stable
    let mut too_close = vec![false; n];
    for p in 0..n.saturating_sub(1) {
        if waves[order[p + 1]] - waves[order[p]] < min_separation { too_close[order[p]] = true; too_close[order[p + 1]] = true; }
    }
    let mut cands: Vec<(usize, f64)> = Vec::new();
    for i in 0..n {
        if too_close[i] { continue; }
        let key = format!("{}_{:.2}", ids[i], waves[i]);
        let (Some(fc), Some(ec)) = (pm.col(&format!("flux_{key}_pm")), pm.col(&format!("e_flux_{key}_pm"))) else { continue };
        let val = |c: &TabCol| -> Option<f64> {
            match c {
                TabCol::Num(v, m) => if m.as_ref().is_some_and(|m| m[0]) { None } else { Some(v[0]) },
                TabCol::Text(v) => py_float(&v[0]),
                TabCol::Int(v, m) => if m.as_ref().is_some_and(|m| m[0]) { None } else { Some(v[0] as f64) },
                TabCol::Other => None,
            }
        };
        let (Some(f), Some(ef)) = (val(fc), val(ec)) else { continue };
        if !ef.is_finite() || ef <= 0.0 { continue; }
        let sn = f / ef;
        if sn.is_finite() && sn > sn_min { cands.push((i, sn)); }
    }
    cands.sort_by(|a, b| (-a.1).partial_cmp(&-b.1).unwrap().then(waves[a.0].partial_cmp(&waves[b.0]).unwrap()).then(a.0.cmp(&b.0)));
    let mut sel: Vec<usize> = cands.iter().take(max_lines as usize).map(|c| c.0).collect();
    sel.sort();
    Ok(sel)
}

pub const FIT_QUALITY_W_BR: f64 = 4940.0;
pub const FIT_QUALITY_W_RI: f64 = 7350.0;

/// Python `repr(str)` for printable text: single quotes unless the text holds `'` and no `"`.
pub fn py_repr_str(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::new();
    o.push(q);
    for ch in s.chars() {
        match ch {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == q => { o.push('\\'); o.push(c); }
            c => o.push(c),
        }
    }
    o.push(q);
    o
}

fn band(wave: f64, w_br: f64, w_ri: f64) -> usize { if wave < w_br { 0 } else if wave < w_ri { 1 } else { 2 } }

/// `dap_core.split_fe_table_org(tab_fe, w_br, w_ri)`: the B, R and I column-name lists (common columns first).
pub fn split_fe_table_org(colnames: &[String], w_br: f64, w_ri: f64) -> [Vec<String>; 3] {
    let mut common = Vec::new();
    let mut parts: [Vec<String>; 3] = Default::default();
    for c in colnames {
        match py_float(c.rsplit('_').next().unwrap_or("")) {
            None => common.push(c.clone()),
            Some(w) => parts[band(w, w_br, w_ri)].push(c.clone()),
        }
    }
    parts.map(|p| common.iter().cloned().chain(p).collect())
}

/// The wavelength group of `re.search(r'_(\d+(?:\.\d+)?)(?:_pm|_pek|_best)?(?:_seq|_raw|_analytic_seq)?$', name)`.
fn trailing_wave(name: &str) -> Option<&str> {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    for (p, _) in name.match_indices('_') {
        let rest = &name[p + 1..];
        let (num, tail) = match rest.find('_') { Some(q) => (&rest[..q], &rest[q..]), None => (rest, "") };
        let num_ok = match num.split_once('.') { Some((a, b)) => digits(a) && digits(b), None => digits(num) };
        if !num_ok { continue; }
        let s1 = ["", "_pm", "_pek", "_best"];
        let s2 = ["", "_seq", "_raw", "_analytic_seq"];
        if s1.iter().any(|a| s2.iter().any(|b| tail == format!("{a}{b}"))) { return Some(num); }
    }
    None
}

/// `dap_core.split_fe_table(tab_fe, w_br, w_ri)`: the B, R and I column-name lists (identity columns first).
pub fn split_fe_table(colnames: &[String], w_br: f64, w_ri: f64) -> Result<[Vec<String>; 3], ModelError> {
    const IDS: [&str; 12] = ["id", "id_fib", "fiberid", "ID", "X_sq", "RMS", "X_sq_pm", "RMS_pm", "X_sq_PEK", "RMS_PEK", "X_sq_BEST", "RMS_BEST"];
    let ids: Vec<String> = colnames.iter().filter(|c| IDS.contains(&c.as_str())).cloned().collect();
    let mut parts: [Vec<String>; 3] = Default::default();
    let mut unknown: Vec<String> = Vec::new();
    for c in colnames {
        if ids.contains(c) { continue; }
        match trailing_wave(c) {
            None => unknown.push(c.clone()),
            Some(num) => parts[band(num.parse::<f64>().unwrap(), w_br, w_ri)].push(c.clone()),
        }
    }
    if !unknown.is_empty() {
        let l: Vec<String> = unknown.iter().take(20).map(|s| py_repr_str(s)).collect();
        return Err(ModelError::Value(format!("Cannot classify columns without wavelength: [{}]", l.join(", "))));
    }
    Ok(parts.map(|p| ids.iter().cloned().chain(p).collect()))
}

/// `np.nan_to_num` for float64: NaN → 0, ±inf → ±f64::MAX.
fn nan_to_num(x: f64) -> f64 { if x.is_nan() { 0.0 } else if x == f64::INFINITY { f64::MAX } else if x == f64::NEG_INFINITY { f64::MIN } else { x } }

/// `dap_core._pm_fit3d_background(wl, params, n_lines)`: None when params has no background row. `params` is
/// row-major with `ncol` columns; polyval uses NumPy's Horner order.
pub fn pm_fit3d_background(wl: &[f64], params: &[f64], ncol: usize, n_lines: usize) -> Option<Vec<f64>> {
    let nrow = if ncol == 0 { 0 } else { params.len() / ncol };
    if nrow <= n_lines || ncol == 0 { return None; }
    let c: Vec<f64> = params[n_lines * ncol..(n_lines + 1) * ncol].iter().map(|&x| nan_to_num(x)).collect();
    Some(wl.iter().map(|&x| {
        let mut c0 = c[c.len() - 1] + x * 0.0;
        for i in 2..=c.len() { c0 = c[c.len() - i] + c0 * x; }
        c0
    }).collect())
}

/// `dap_core.resolve_pilot_fit(value)`: `None` stands for Python None; Err carries the ValueError text.
pub fn resolve_pilot_fit(value: Option<BoolArg>) -> Result<bool, String> {
    let auto = "do_pilot_fit: automatic selection is not implemented; use true or false".to_string();
    let v = match value { None => return Err(auto), Some(v) => v };
    if let BoolArg::Text(s) = &v {
        if ["none", "null", "~"].contains(&s.trim().to_lowercase().as_str()) { return Err(auto); }
    }
    str_to_bool(v).map_err(|_| "do_pilot_fit must be true or false".to_string())
}

impl TabCol {
    /// `str(value)` of row `i` as Python prints a table cell (`None` for multi-dimensional columns).
    pub fn cell_str(&self, i: usize) -> Option<String> {
        match self {
            TabCol::Int(v, _) => Some(v[i].to_string()),
            TabCol::Num(v, _) => Some(crate::npcompat::py_repr_f64(v[i])),
            TabCol::Text(v) => Some(v[i].clone()),
            TabCol::Other => None,
        }
    }
    fn assign_from(&mut self, i: usize, src: &TabCol, j: usize) -> Result<(), ModelError> {
        // A masked source cell assigns np.ma.masked: the target becomes masked, its data unchanged.
        let src_masked = match src { TabCol::Num(_, Some(m)) | TabCol::Int(_, Some(m)) => m[j], _ => false };
        if src_masked {
            match self {
                TabCol::Num(_, Some(m)) | TabCol::Int(_, Some(m)) => { m[i] = true; return Ok(()); }
                _ => return Err(ModelError::Value("masked value assigned to an unmasked column".into())),
            }
        }
        match (self, src) {
            (TabCol::Num(d, m), TabCol::Num(s, _)) => { d[i] = s[j]; if let Some(m) = m { m[i] = false; } }
            (TabCol::Num(d, m), TabCol::Int(s, _)) => { d[i] = s[j] as f64; if let Some(m) = m { m[i] = false; } }
            (TabCol::Int(d, m), TabCol::Int(s, _)) => { d[i] = s[j]; if let Some(m) = m { m[i] = false; } }
            (TabCol::Int(d, m), TabCol::Num(s, _)) => {
                if !s[j].is_finite() { return Err(ModelError::Value("cannot convert float NaN to integer".into())); }
                d[i] = s[j].trunc() as i64; if let Some(m) = m { m[i] = false; }
            }
            (TabCol::Text(d), TabCol::Text(s)) => d[i] = s[j].clone(),
            _ => return Err(ModelError::Value("unsupported column assignment".into())),
        }
        Ok(())
    }
}

/// A `_stellar_sigma_fallback` setting value.
#[derive(Clone, Debug)]
pub enum Setting { Num(f64), Bool(bool), Text(String), None }

/// `dap_core._stellar_sigma_fallback(settings)` → (centre, step, low, high).
pub fn stellar_sigma_fallback(settings: &[Setting]) -> (f64, f64, f64, f64) {
    let mut v = [f64::NAN; 4];
    for (k, s) in settings.iter().take(4).enumerate() {
        v[k] = match s { Setting::Num(x) => *x, Setting::Bool(b) => *b as i64 as f64, Setting::Text(t) => match py_float(t) { Some(x) => x, None => continue }, Setting::None => continue };
    }
    let [centre, step, low, high] = v;
    if !(low.is_finite() && high.is_finite() && 0.0 <= low && low <= high) {
        let fixed = if centre.is_finite() && centre >= 0.0 { centre } else { 0.0 };
        return (fixed, 0.0, fixed, fixed);
    }
    let centre = if centre.is_finite() { centre } else { low };
    let step = if step.is_finite() && step > 0.0 { step } else { 0.0 };
    crate::local_candidates::_stellar_search_parameters::_stellar_search_parameters(centre, step, low, high)
        .expect("finite, ordered bounds")
}

/// `dap_core.preserve_rsp_coeffs_samples(tab_PT_st, tab_rsp_st, tab_coeffs_st, tab_PT, tab_rsp_interp,
/// tab_coeffs_interp)` → updated copies of the interpolated RSP and COEFFS tables.
pub fn preserve_rsp_coeffs_samples(pt_st: &Tab, rsp_st: &Tab, coeffs_st: &Tab, pt: &Tab, rsp_interp: &Tab, coeffs_interp: &Tab)
                                   -> Result<(Tab, Tab), ModelError> {
    let mut rsp_out = rsp_interp.clone();
    let mut co_out = coeffs_interp.clone();
    if pt.len != rsp_out.len { return Err(ModelError::Value("Target table and interpolated RSP row counts differ".into())); }
    let key_col = |t: &Tab, n: &str| -> Result<Vec<String>, ModelError> {
        let c = t.col(n).ok_or_else(|| ModelError::Key(format!("KeyError: '{n}'")))?;
        (0..t.len).map(|i| c.cell_str(i).ok_or_else(|| ModelError::Value("multi-dimensional id".into()))).collect()
    };
    let target_ids = key_col(pt, "id")?;
    let mut target_map: Vec<(String, usize)> = Vec::new();
    for (i, k) in target_ids.iter().enumerate() {
        match target_map.iter_mut().find(|e| e.0 == *k) { Some(e) => e.1 = i, None => target_map.push((k.clone(), i)) }
    }
    if target_map.len() != pt.len { return Err(ModelError::Value("Duplicate IDs in target pointing table".into())); }
    let src_ids = if rsp_st.col("id").is_some() { key_col(rsp_st, "id")? } else {
        if rsp_st.len != pt_st.len { return Err(ModelError::Value("Cannot align source tables by row order".into())); }
        key_col(pt_st, "id")?
    };
    let lookup = |m: &[String], k: &str| m.iter().rposition(|x| x == k);
    let rsp_cols: Vec<String> = rsp_st.names.iter().filter(|c| rsp_out.col(c).is_some() && !["id", "id_fib", "ID", "fiberid"].contains(&c.as_str())).cloned().collect();
    let coeff_cols: Vec<String> = coeffs_st.names.iter().filter(|c| co_out.col(c).is_some() && !["id", "id_fib", "rsp", "ID", "fiberid"].contains(&c.as_str())).cloned().collect();
    let ints = |t: &Tab, n: &str| -> Result<Vec<i64>, ModelError> {
        match t.col(n).ok_or_else(|| ModelError::Key(format!("KeyError: '{n}'")))? {
            TabCol::Int(v, _) => Ok(v.clone()),
            TabCol::Num(v, _) => Ok(v.iter().map(|x| x.trunc() as i64).collect()),
            TabCol::Text(v) => v.iter().map(|s| py_int(s).ok_or_else(|| ModelError::Value(format!("invalid literal for int() with base 10: '{s}'")))).collect(),
            TabCol::Other => Err(ModelError::Value("multi-dimensional column".into())),
        }
    };
    let (sfib, srsp) = (ints(coeffs_st, "id_fib")?, ints(coeffs_st, "rsp")?);
    let (tfib, trsp) = (ints(&co_out, "id_fib")?, ints(&co_out, "rsp")?);
    let rsp_fib = ints(rsp_st, "id_fib")?;
    for key in key_col(pt_st, "id")? {
        let (Some(it), Some(is)) = (target_map.iter().find(|e| e.0 == key).map(|e| e.1), lookup(&src_ids, &key)) else {
            return Err(ModelError::Value(format!("Cannot align sampled fiber {key}")));
        };
        for col in &rsp_cols {
            let src = rsp_st.col(col).unwrap().clone();
            let k = rsp_out.names.iter().position(|n| n == col).unwrap();
            rsp_out.cols[k].assign_from(it, &src, is)?;
        }
        let source_fib = rsp_fib[is];
        let src_rows: Vec<usize> = (0..sfib.len()).filter(|&j| sfib[j] == source_fib).collect();
        let dst_rows: Vec<usize> = (0..tfib.len()).filter(|&j| tfib[j] == it as i64).collect();
        for js in src_rows {
            let template = srsp[js];
            let Some(jt) = dst_rows.iter().rev().find(|&&j| trsp[j] == template).copied() else {
                return Err(ModelError::Value(format!("Missing target RSP template {template}")));
            };
            for col in &coeff_cols {
                let src = coeffs_st.col(col).unwrap().clone();
                let k = co_out.names.iter().position(|n| n == col).unwrap();
                co_out.cols[k].assign_from(jt, &src, js)?;
            }
        }
    }
    Ok((rsp_out, co_out))
}

/// `dap_tools.median_fit_spectrum` for both methods (the Legendre branch needs the LAPACK build).
#[allow(clippy::too_many_arguments)]
pub fn median_fit_spectrum_any(wave: &[f64], spec: &[f64], dw: f64, method: &str, degree: i64, spline_k: usize, spline_s: f64,
                               min_points_bin: usize) -> Result<Vec<f64>, String> {
    if min_points_bin == 0 { return Err("Unsupported: min_points_bin = 0 (empty-bin nanmedian) not ported".into()); }
    #[cfg(feature = "openblas64")]
    { crate::legendre::median_fit_spectrum(wave, spec, dw, method, degree, spline_k, spline_s, min_points_bin) }
    #[cfg(not(feature = "openblas64"))]
    {
        let _ = degree;
        if method.to_lowercase() != "spline" || spline_s != 0.0 { return Err("Unsupported: Legendre branch requires the openblas64 build".into()); }
        crate::decompose::median_fit_spectrum_spline(wave, spec, dw, spline_k, min_points_bin)
    }
}

/// `dap_core.fit_masked_residual_continuum(wl, residual, line_mask, dw, method, degree, spline_k, spline_s, min_points_bin)`.
#[allow(clippy::too_many_arguments)]
pub fn fit_masked_residual_continuum(wl: &[f64], residual: &[f64], line_mask: &[bool], dw: f64, method: &str, degree: i64,
                                     spline_k: usize, spline_s: f64, min_points_bin: usize) -> Result<Vec<f64>, String> {
    if residual.len() != wl.len() || line_mask.len() != wl.len() {
        return Err("ValueError: Residual continuum, mask and wave must have equal 1D shapes".into());
    }
    let data: Vec<f64> = (0..wl.len()).map(|i| if line_mask[i] { f64::NAN } else { residual[i] }).collect();
    let mut trend = median_fit_spectrum_any(wl, &data, dw, method, degree, spline_k, spline_s, min_points_bin)?;
    if line_mask.iter().any(|&b| b) {
        let good: Vec<usize> = (0..wl.len()).filter(|&i| !line_mask[i] && trend[i].is_finite()).collect();
        if good.len() >= 2 {
            let xp: Vec<f64> = good.iter().map(|&i| wl[i]).collect();
            let fp: Vec<f64> = good.iter().map(|&i| trend[i]).collect();
            let xs: Vec<f64> = (0..wl.len()).filter(|&i| line_mask[i]).map(|i| wl[i]).collect();
            let v = crate::npcompat::np_interp(&xs, &xp, &fp);
            for (k, i) in (0..wl.len()).filter(|&i| line_mask[i]).enumerate() { trend[i] = v[k]; }
        }
    }
    Ok(trend)
}

/// `dap_core.average_model_channels(model_cube, include)` for a (n_plane, n_fiber, n_wave) C-order cube → float32
/// (n_plane, n_wave). Finite values are summed in float64 in fibre order, then `sums / counts` is cast to float32.
pub fn average_model_channels(cube: &[f64], n_plane: usize, n_fiber: usize, n_wave: usize, include: Option<&[bool]>) -> Result<Vec<f32>, String> {
    if cube.len() != n_plane * n_fiber * n_wave { return Err("ValueError: MODEL must have (n_plane, n_fiber, n_wavelength) axes".into()); }
    let mut sums = vec![0.0f64; n_plane * n_wave];
    let mut counts = vec![0i32; n_plane * n_wave];
    for i in 0..n_fiber {
        if let Some(inc) = include { if !inc[i] { continue; } }
        for p in 0..n_plane { for w in 0..n_wave {
            let v = cube[(p * n_fiber + i) * n_wave + w];
            let ok = v.is_finite();
            sums[p * n_wave + w] += if ok { v } else { 0.0 };
            counts[p * n_wave + w] += ok as i32;
        } }
    }
    Ok((0..n_plane * n_wave).map(|k| if counts[k] > 0 { (sums[k] / counts[k] as f64) as f32 } else { f32::NAN }).collect())
}

/// `dap_core.empirical_eline_errors(flux, disp, wl_obs, noise, dw, c_flux, c_vel, c_disp)`.
#[allow(clippy::too_many_arguments)]
pub fn empirical_eline_errors(flux: f64, disp: f64, wl_obs: f64, noise: f64, dw: f64, c_flux: f64, c_vel: f64, c_disp: f64) -> (f64, f64, f64) {
    let c = 299792.458;
    let nan = (f64::NAN, f64::NAN, f64::NAN);
    if ![flux, disp, wl_obs, noise, dw].iter().all(|x| x.is_finite()) { return nan; }
    if disp <= 0.0 || wl_obs <= 0.0 || noise <= 0.0 || dw <= 0.0 { return nan; }
    let fwhm = 2.354820045 * disp;
    let amplitude = flux.abs() / ((2.0 * std::f64::consts::PI).sqrt() * disp);
    let q = amplitude / noise * (fwhm / dw).sqrt();
    if q <= 0.0 { return nan; }
    (flux.abs() / (c_flux * q), c / wl_obs * fwhm / (c_vel * q), c / wl_obs * disp / (c_disp * q))
}

extern "C" { fn pow(x: f64, y: f64) -> f64; }

/// NumPy float64 scalar `x ** 2` (npy_pow -> C pow), which can differ from `x * x` in the last bit.
fn np_sq(x: f64) -> f64 {
    // SAFETY: libm pow on plain doubles.
    unsafe { pow(x, std::hint::black_box(2.0)) }
}
