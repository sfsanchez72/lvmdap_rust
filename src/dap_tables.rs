//! `dap_core` table builders over the `StellarSynthesis` output methods.
use crate::gas_output::PyNum;
use crate::synthesis::{StellarSynthesis, SynthError};

/// `stellar_ccf.CCF_COLUMNS`.
pub const CCF_COLUMNS: [&str; 6] = ["ccf_vel", "e_ccf_vel", "ccf_disp", "e_ccf_disp", "ccf_peak", "ccf_valid"];

/// One-row RSP table: `id_fib` (int64), the 30 `output_return` fields (float64), then the CCF columns, whose dtype
/// follows the supplied value (int64 for a Python int, float64 otherwise; NaN when `ccf` is None).
#[derive(Clone, Debug, PartialEq)]
pub struct RspTable { pub names: Vec<String>, pub id_fib: i64, pub values: Vec<f64>, pub ccf: Vec<PyNum> }

/// `dap_core.create_rsp_table(id_fib, SPS, ccf)`. The fields are Python f-string texts parsed by astropy as float64;
/// a `None` field (for example `e_redshift`) raises ValueError, as astropy does.
pub fn create_rsp_table(id_fib: i64, sps: &StellarSynthesis, ccf: Option<&[PyNum; 6]>) -> Result<RspTable, SynthError> {
    let (cols, fields) = sps.output_return()?;
    let mut names = vec!["id_fib".to_string()];
    names.extend(cols.split(',').map(str::to_string));
    let mut values = Vec::with_capacity(fields.len());
    for f in &fields {
        values.push(f.parse::<f64>().map_err(|_| SynthError::Value("ValueError: unable to convert data to Column for Table".into()))?);
    }
    let ccf = match ccf { None => vec![PyNum::Float(f64::NAN); 6], Some(c) => c.to_vec() };
    names.extend(CCF_COLUMNS.iter().map(|s| s.to_string()));
    Ok(RspTable { names, id_fib, values, ccf })
}

/// COEFFS table: `id_fib` (int64, repeated), `rsp` (int64, truncated from the float ID), then the ten float64 columns
/// TEFF, LOGG, META, ALPHAM, COEFF, Min.Coeff, log(M/L), AV, N.Coeff, Err.Coeff (row-major, one row per template).
#[derive(Clone, Debug, PartialEq)]
pub struct CoeffsTable { pub names: Vec<String>, pub id_fib: i64, pub rsp: Vec<i64>, pub rows: Vec<Vec<f64>> }

/// `dap_core.create_coeffs_table(id_fib, SPS)`.
pub fn create_coeffs_table(id_fib: i64, sps: &StellarSynthesis) -> Result<CoeffsTable, SynthError> {
    let (cols, tbl) = sps.output_coeffs_mc_return()?;
    let mut names: Vec<String> = cols.split(',').map(str::to_string).collect();
    names[0] = "rsp".into();
    names.insert(0, "id_fib".into());
    let rsp = tbl.iter().map(|r| r[0] as i64).collect();
    let rows = tbl.iter().map(|r| r[1..].to_vec()).collect();
    Ok(CoeffsTable { names, id_fib, rsp, rows })
}

/// Long emission-line table: one row per fitted model with id_fib (int64), model (U9: at most 9 characters),
/// wl, flux, e_flux, disp, e_disp, vel, e_vel (float64).
#[derive(Clone, Debug, PartialEq)]
pub struct ElinesTable { pub names: Vec<String>, pub id_fib: Vec<i64>, pub model: Vec<String>, pub values: Vec<[f64; 7]> }

/// Wide emission-line table: one row with `id` (int64) and flux/e_flux/disp/e_disp/vel/e_vel per `eline` model,
/// columns named `{param}_{repr(wl)}` in ascending wavelength order.
#[derive(Clone, Debug, PartialEq)]
pub struct WideTable { pub names: Vec<String>, pub id: i64, pub values: Vec<f64> }

const ELINES_NAMES: [&str; 9] = ["id_fib", "model", "wl", "flux", "e_flux", "disp", "e_disp", "vel", "e_vel"];

fn el_parts(e: &crate::fit_elines::ElinesFit) -> (&Vec<String>, &Vec<Vec<f64>>, &Vec<Vec<f64>>) {
    use crate::fit_elines::ElinesFit;
    match e {
        ElinesFit::Rnd(x) => (&x.config.types, &x.final_fit_params_mean, &x.final_fit_params_std),
        ElinesFit::Lm(x) => (&x.config.types, &x.final_fit_params_mean, &x.final_fit_params_std),
    }
}

fn idx(v: &[f64], k: usize) -> Result<f64, SynthError> {
    v.get(k).copied().ok_or_else(|| SynthError::Index(format!("IndexError: index {k} is out of bounds for axis 0 with size {}", v.len())))
}

fn no_el() -> SynthError { SynthError::Value("AttributeError: 'NoneType' object has no attribute 'config'".into()) }

fn u9(s: &str) -> String { s.chars().take(9).collect() }

fn eline_row(p: &[f64], e: &[f64]) -> Result<[f64; 7], SynthError> {
    Ok([idx(p, 0)?, idx(p, 1)?, idx(e, 1)?, idx(p, 2)?, idx(e, 2)?, idx(p, 3)?, idx(e, 3)?])
}

/// `dap_core.create_elines_table(id_fib, SPS)`: systems zipped with `systems_config`; non-`eline` models keep
/// only `wl` with zeros elsewhere.
pub fn create_elines_table(id_fib: i64, sps: &StellarSynthesis) -> Result<ElinesTable, SynthError> {
    let n = sps.config.systems.len().min(sps.config.systems_config.len());
    let mut t = ElinesTable { names: ELINES_NAMES.iter().map(|s| s.to_string()).collect(), id_fib: vec![], model: vec![], values: vec![] };
    for i in 0..n {
        let el = sps.systems_el.get(i).and_then(|e| e.as_ref()).ok_or_else(no_el)?;
        let (types, mean, std) = el_parts(el);
        for ((ty, p), e) in types.iter().zip(mean).zip(std) {
            let row = if ty == "eline" { eline_row(p, e)? } else { [idx(p, 0)?, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] };
            t.id_fib.push(id_fib); t.model.push(u9(ty)); t.values.push(row);
        }
    }
    Ok(t)
}

/// `dap_core.create_elines_table_EL(id_fib, EL)`: every model row reads parameters 0-3.
pub fn create_elines_table_el(id_fib: i64, el: &crate::fit_elines::ElinesFit) -> Result<ElinesTable, SynthError> {
    let mut t = ElinesTable { names: ELINES_NAMES.iter().map(|s| s.to_string()).collect(), id_fib: vec![], model: vec![], values: vec![] };
    let (types, mean, std) = el_parts(el);
    for ((ty, p), e) in types.iter().zip(mean).zip(std) {
        let row = eline_row(p, e)?;
        t.id_fib.push(id_fib); t.model.push(u9(ty)); t.values.push(row);
    }
    Ok(t)
}

fn wide_from(id: i64, mut entries: Vec<(f64, [f64; 6])>) -> WideTable {
    // dict keyed by wavelength: a later equal key replaces the value; then sorted(keys)
    let mut uniq: Vec<(f64, [f64; 6])> = Vec::new();
    for (wl, v) in entries.drain(..) {
        if let Some(x) = uniq.iter_mut().find(|x| x.0 == wl) { x.1 = v; } else { uniq.push((wl, v)); }
    }
    uniq.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut names = vec!["id".to_string()];
    let mut values = Vec::new();
    for (wl, v) in &uniq {
        for (k, p) in ["flux", "e_flux", "disp", "e_disp", "vel", "e_vel"].iter().enumerate() {
            names.push(format!("{p}_{}", crate::npcompat::py_repr_f64(*wl)));
            values.push(v[k]);
        }
    }
    WideTable { names, id, values }
}

fn wide_entries(el: &crate::fit_elines::ElinesFit, out: &mut Vec<(f64, [f64; 6])>) -> Result<(), SynthError> {
    let (types, mean, std) = el_parts(el);
    for ((ty, p), e) in types.iter().zip(mean).zip(std) {
        if ty != "eline" { continue; }
        let r = eline_row(p, e)?;
        out.push((r[0], [r[1], r[2], r[3], r[4], r[5], r[6]]));
    }
    Ok(())
}

/// `dap_core.create_elines_wide_table_EL(id_fib, EL)`.
pub fn create_elines_wide_table_el(id_fib: i64, el: &crate::fit_elines::ElinesFit) -> Result<WideTable, SynthError> {
    let mut e = Vec::new();
    wide_entries(el, &mut e)?;
    Ok(wide_from(id_fib, e))
}

/// `dap_core.create_elines_wide_table(id_fib, SPS)`: all systems (not zipped with `systems_config`).
pub fn create_elines_wide_table(id_fib: i64, sps: &StellarSynthesis) -> Result<WideTable, SynthError> {
    let mut e = Vec::new();
    for i in 0..sps.config.systems.len() {
        let el = sps.systems_el.get(i).and_then(|e| e.as_ref()).ok_or_else(no_el)?;
        wide_entries(el, &mut e)?;
    }
    Ok(wide_from(id_fib, e))
}

/// Several wide rows stacked: `names` (first is `id`), `ids`, and row-major float values (NaN where a table lacked
/// the column).
#[derive(Clone, Debug, PartialEq)]
pub struct WideStack { pub names: Vec<String>, pub ids: Vec<i64>, pub rows: Vec<Vec<f64>> }

/// `dap_core.combine_elines_wide_tables(tables)`: astropy `vstack(join_type='outer')`, columns in first-seen order,
/// masked (missing) float cells filled with NaN. An empty input gives an empty table.
pub fn combine_elines_wide_tables(tables: &[WideTable]) -> WideStack {
    let mut names: Vec<String> = Vec::new();
    for t in tables { for n in &t.names { if !names.contains(n) { names.push(n.clone()); } } }
    let mut ids = Vec::with_capacity(tables.len());
    let mut rows = Vec::with_capacity(tables.len());
    for t in tables {
        ids.push(t.id);
        rows.push(names[1..].iter().map(|n| t.names.iter().position(|x| x == n).map_or(f64::NAN, |k| t.values[k - 1])).collect());
    }
    WideStack { names, ids, rows }
}

/// Shared body of `create_elines_model_pm` (suffix `_pm`) and `create_elines_model_el` (no suffix). `names` and
/// `cols` are the table's column names and float values (column-major, `nrows` each). The wavelength is
/// `float(line_name.rsplit('_', 1)[-1])`; a missing `disp_`/`vel_` column raises KeyError.
fn elines_model(wl: &[f64], names: &[String], cols: &[Vec<f64>], nrows: usize, suffix: &str, dap_fwhm: f64, verbose: bool)
                -> Result<Vec<Vec<f64>>, SynthError> {
    let line_names: Vec<String> = names.iter().filter(|c| c.starts_with("flux_") && c.ends_with(suffix)).map(|c| {
        let ch: Vec<char> = c.chars().collect();
        let end = ch.len() as i64 - suffix.chars().count() as i64;
        if end > 5 { ch[5..end as usize].iter().collect() } else { String::new() }
    }).collect();
    let mut spec = vec![vec![0.0f64; wl.len()]; nrows];
    if verbose {
        println!("##############################################");
        println!("# Creating emission-line models from tab_pm");
        println!("# Number of spectra: {nrows}");
        println!("# Number of lines: {}", line_names.len());
    }
    let col = |n: &str| names.iter().position(|x| x == n);
    for ln in &line_names {
        let tail = ln.rsplit('_').next().unwrap_or("");
        let w_now: f64 = tail.trim().parse().map_err(|_| SynthError::Value(format!("ValueError: could not convert string to float: '{tail}'")))?;
        let (cf, cd, cv) = (format!("flux_{ln}{suffix}"), format!("disp_{ln}{suffix}"), format!("vel_{ln}{suffix}"));
        for c in [&cd, &cv] {
            if col(c).is_none() { return Err(SynthError::Value(format!("KeyError: 'Missing column: {c}'"))); }
        }
        let (kf, kd, kv) = (col(&cf).unwrap(), col(&cd).unwrap(), col(&cv).unwrap());
        for i in 0..nrows {
            let (f, d, v) = (cols[kf][i], cols[kd][i], cols[kv][i]);
            if !(f.is_finite() && d.is_finite() && v.is_finite() && d > 0.0) { continue; }
            crate::elines::eline_add(&mut spec[i], wl, w_now, f, d, v, dap_fwhm);
        }
    }
    if verbose { println!("# Emission-line models completed"); }
    Ok(spec)
}

/// `dap_core.create_elines_model_pm(wl, tab_pm, dap_fwhm, verbose)` on columns named `flux_<line>_pm` etc.
pub fn create_elines_model_pm(wl: &[f64], names: &[String], cols: &[Vec<f64>], nrows: usize, dap_fwhm: f64, verbose: bool)
                              -> Result<Vec<Vec<f64>>, SynthError> {
    elines_model(wl, names, cols, nrows, "_pm", dap_fwhm, verbose)
}

/// `dap_core.create_elines_model_el(wl, tab_pm, dap_fwhm, verbose)` on columns named `flux_<line>` etc.
pub fn create_elines_model_el(wl: &[f64], names: &[String], cols: &[Vec<f64>], nrows: usize, dap_fwhm: f64, verbose: bool)
                              -> Result<Vec<Vec<f64>>, SynthError> {
    elines_model(wl, names, cols, nrows, "", dap_fwhm, verbose)
}

impl WideStack {
    /// Column-major view (`id` as float first) for the table-driven model builders.
    pub fn columns(&self) -> Vec<Vec<f64>> {
        let mut c = vec![self.ids.iter().map(|&x| x as f64).collect::<Vec<f64>>()];
        for j in 0..self.names.len().saturating_sub(1) { c.push(self.rows.iter().map(|r| r[j]).collect()); }
        c
    }
}
