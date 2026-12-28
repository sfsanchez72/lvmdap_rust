//! `lvmdap.strong_priority` (pinned reference 8d55494): `heii_ratio_limit`, `line_keys`,
//! `catalog_membership`, `clear_lines`, `set_ratio_flag`, on a minimal astropy-like measurement table.
//!
//! Table semantics replicated: columns are dispatched on the NumPy dtype kind ('f' float32/float64, 'U'/'S'
//! text, 'b' bool, other kinds untouched); assigning into a MaskedColumn unmasks the assigned elements;
//! `table[name] = array` replaces an existing column in place of the old one, or appends a new one.
use crate::npcompat::py_format_f;

#[derive(Clone, Debug, PartialEq)]
pub enum MData { F64(Vec<f64>), F32(Vec<f32>), I64(Vec<i64>), Bool(Vec<bool>), Str(Vec<String>) }

#[derive(Clone, Debug, PartialEq)]
pub struct MCol { pub name: String, pub data: MData, pub mask: Option<Vec<bool>> }

#[derive(Clone, Debug, PartialEq)]
pub struct MTable { pub len: usize, pub cols: Vec<MCol> }

impl MTable {
    pub fn colnames(&self) -> Vec<&str> { self.cols.iter().map(|c| c.name.as_str()).collect() }
    pub fn get(&self, name: &str) -> Option<&MCol> { self.cols.iter().find(|c| c.name == name) }
    /// `table[name] = data` (astropy >= 4 replaces an existing column).
    pub fn set_column(&mut self, name: &str, data: MData) {
        let col = MCol { name: name.to_string(), data, mask: None };
        match self.cols.iter_mut().find(|c| c.name == name) {
            Some(c) => *c = col,
            None => self.cols.push(col),
        }
    }
}

impl MCol {
    /// `np.ma.asarray(col, dtype=float).filled(np.nan)`; text columns are refused (not used by the reference).
    pub fn as_float(&self) -> Result<Vec<f64>, String> {
        let v: Vec<f64> = match &self.data {
            MData::F64(v) => v.clone(),
            MData::F32(v) => v.iter().map(|&x| x as f64).collect(),
            MData::I64(v) => v.iter().map(|&x| x as f64).collect(),
            MData::Bool(v) => v.iter().map(|&x| x as i32 as f64).collect(),
            MData::Str(_) => return Err(format!("text column {} converted to float is not supported", self.name)),
        };
        Ok(match &self.mask {
            Some(m) => v.iter().zip(m).map(|(&x, &b)| if b { f64::NAN } else { x }).collect(),
            None => v,
        })
    }
}

/// `heii_ratio_limit(table, suffix, ratio)`.
pub fn heii_ratio_limit(table: &MTable, suffix: &str, ratio: f64) -> Result<Vec<bool>, String> {
    let helium = format!("flux_HeII_6560.10{suffix}");
    let halpha = format!("flux_Halpha_6562.85{suffix}");
    let (Some(h), Some(a)) = (table.get(&helium), table.get(&halpha)) else { return Ok(vec![false; table.len]) };
    let (he, ha) = (h.as_float()?, a.as_float()?);
    Ok(he.iter().zip(&ha).map(|(&e, &b)| e.is_finite() && b.is_finite() && e > ratio * b).collect())
}

/// `line_keys(catalog)` for float64 wavelengths: `f"{id}_{float(wl):.2f}"`.
pub fn line_keys(ids: &[String], wl: &[f64]) -> Vec<String> {
    ids.iter().zip(wl).map(|(i, &w)| format!("{i}_{}", py_format_f(w, 2))).collect()
}

/// `line_keys` for a float32 `wl` column (`float()` widens exactly).
pub fn line_keys_f32(ids: &[String], wl: &[f32]) -> Vec<String> {
    ids.iter().zip(wl).map(|(i, &w)| format!("{i}_{}", py_format_f(w as f64, 2))).collect()
}

/// `catalog_membership(catalog, strong)` for float64 `wl` columns.
pub fn catalog_membership(cat: &[f64], strong: &[f64]) -> Vec<bool> {
    cat.iter().map(|&c| strong.iter().any(|&s| (c - s).abs() < 0.05)).collect()
}

/// `catalog_membership` for float32 `wl` columns (read_tab_EL): difference, abs and comparison in float32
/// (the Python 0.05 is a weak scalar cast to float32).
pub fn catalog_membership_f32(cat: &[f32], strong: &[f32]) -> Vec<bool> {
    let tol = 0.05f64 as f32;
    cat.iter().map(|&c| strong.iter().any(|&s| (c - s).abs() < tol)).collect()
}

/// `clear_lines(table, keys, flags, suffix)` with `flags` row-major (nrow × nflag); keys and flag columns are
/// zipped (shorter wins), as Python's `zip(keys, flags.T)`.
pub fn clear_lines(table: &mut MTable, keys: &[String], flags: &[bool], nrow: usize, nflag: usize, suffix: &str) {
    for (k, key) in keys.iter().enumerate().take(nflag) {
        let mask: Vec<bool> = (0..nrow).map(|r| flags[r * nflag + k]).collect();
        if !mask.iter().any(|&b| b) { continue; }
        let ending = format!("_{key}{suffix}");
        for col in table.cols.iter_mut() {
            if !col.name.ends_with(&ending) { continue; }
            let touched = match &mut col.data {
                MData::F64(v) => { for (x, &m) in v.iter_mut().zip(&mask) { if m { *x = f64::NAN; } } true }
                MData::F32(v) => { for (x, &m) in v.iter_mut().zip(&mask) { if m { *x = f32::NAN; } } true }
                MData::Str(v) => { for (x, &m) in v.iter_mut().zip(&mask) { if m { x.clear(); } } true }
                MData::Bool(v) => { for (x, &m) in v.iter_mut().zip(&mask) { if m { *x = false; } } true }
                MData::I64(_) => false,
            };
            if touched {
                if let Some(cm) = col.mask.as_mut() { for (b, &m) in cm.iter_mut().zip(&mask) { if m { *b = false; } } }
            }
        }
    }
}

/// `set_ratio_flag(table, suffix, ratio)`.
pub fn set_ratio_flag(table: &mut MTable, suffix: &str, ratio: f64) -> Result<Vec<bool>, String> {
    let limited = heii_ratio_limit(table, suffix, ratio)?;
    clear_lines(table, &["HeII_6560.10".to_string()], &limited, limited.len(), 1, suffix);
    table.set_column(&format!("limit_HeII_6560.10{suffix}"), MData::Bool(limited.clone()));
    Ok(limited)
}

/// Errors of `measure_np`.
#[derive(Debug, Clone, PartialEq)]
pub enum MeasureError { Value(String), LinAlg(String), Unsupported(String) }

/// `np_group_seed(strong, flags)` as evaluated inside `measure_np` (the standalone item is verified separately).
fn group_seed(strong: &[bool], flags: &[bool]) -> Vec<bool> {
    let any = strong.iter().any(|&b| b);
    let all = strong.iter().all(|&b| b);
    if (any && !all) || flags.iter().any(|&b| b) {
        if any { strong.iter().zip(flags).map(|(&s, &f)| s && !f).collect() } else { flags.iter().map(|&f| !f).collect() }
    } else {
        vec![false; strong.len()]
    }
}

/// `measure_np(wave_header, gas, errors, stellar, bad, catalog, groups, strong, flags, primary, halfwidth, args,
/// row, direct_names)`. The catalogue is given by its `id` strings, `wl` values (as float) and optional
/// `blended` flags; `groups` are catalogue row subsets given as row indices (as `two_component` builds them).
/// `n_mc` is `int(args.N_MC)`. Every NP measurement seeds its generator through `resolve_random_seed(None)`,
/// i.e. `run`. `row` is the single-row measurement table, modified in place.
#[cfg(feature = "openblas64")]
#[allow(clippy::too_many_arguments)]
pub fn measure_np(crval: f64, cdelt: f64, crpix: Option<f64>, gas: &[f64], errors: &[f64], stellar: &[f64],
                  bad: &[bool], ids: &[String], wl: &[f64], blended: Option<&[bool]>, groups: &[Vec<usize>],
                  strong: &[bool], flags: &[bool], primary: f64, halfwidth: f64, n_mc: i64, row: &mut MTable,
                  direct_names: bool, strip_header_whitespace: bool, run: &mut crate::rng::RunSeed)
                  -> Result<(), MeasureError> {
    use crate::flux_elines::{flux_elines_rss_ew_cl, FluxElinesError, NpMetadata, TabOpts};
    use MeasureError::*;
    let nw = gas.len();
    if row.len != 1 { return Err(Unsupported("measure_np expects a single-row table".into())); }
    let catalog_keys = line_keys(ids, wl);
    let mut seen = std::collections::HashSet::new();
    if !catalog_keys.iter().all(|k| seen.insert(k.clone())) {
        return Err(Unsupported("repeated catalogue keys (dict index of the last occurrence)".into()));
    }
    let n_mc_used = if n_mc > 30 { n_mc } else { 30 };
    let tvr = if halfwidth < 60.0 { halfwidth } else { 60.0 };
    let measure = |lines: &[usize], velocity: f64, spectrum: &[f64], run: &mut crate::rng::RunSeed|
                   -> Result<MTable, MeasureError> {
        let waves: Vec<f64> = lines.iter().map(|&k| wl[k]).collect();
        let names: Vec<String> = lines.iter().map(|&k| ids[k].clone()).collect();
        let bl: Option<Vec<bool>> = blended.map(|b| lines.iter().map(|&k| b[k]).collect());
        let o = TabOpts { random_state: run.resolve(None), template_velocity_range: tvr, direct_names,
                          strip_header_whitespace, ..Default::default() };
        let (data, meta) = flux_elines_rss_ew_cl(spectrum, 1, nw, crval, cdelt, n_mc_used as f64, &waves, &names,
                                                 bl.as_deref(), &[velocity], &[0.8], Some(errors), Some(stellar), None,
                                                 Some(bad), 0, &o)
            .map_err(|e| match e {
                FluxElinesError::Value(s) => Value(s),
                FluxElinesError::LinAlg(s) => LinAlg(s),
                FluxElinesError::Unsupported(s) => Unsupported(s),
            })?;
        let cols: Vec<String> = match meta {
            NpMetadata::Names(v) => v,
            NpMetadata::Cards(c) => {
                let get = |k: &str| c.iter().rev().find(|(kk, _)| kk == k).map(|(_, v)| v.clone()).unwrap();
                (0..data.len()).map(|q| {
                    let mut name = get(&format!("NAME{q}"));
                    // astropy's Card.value getter: value.rstrip() under conf.strip_header_whitespace
                    if strip_header_whitespace {
                        name = name.trim_end_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)).to_string();
                    }
                    format!("{}_{}", name, get(&format!("WAVE{q}"))).replace(' ', "_")
                }).collect()
            }
        };
        let mut seen = std::collections::HashSet::new();
        if !cols.iter().all(|k| seen.insert(k.clone())) { return Err(Value("Duplicate column names".into())); }
        Ok(MTable { len: 1, cols: cols.into_iter().zip(data).map(|(name, v)| MCol { name, data: MData::F64(vec![v]), mask: None }).collect() })
    };
    let copy_into = |row: &mut MTable, t: &MTable| {
        for c in &t.cols { row.set_column(&c.name, c.data.clone()); }
    };
    for group in groups {
        let s: Vec<bool> = group.iter().map(|&k| strong[k]).collect();
        let use_: Vec<bool> = group.iter().map(|&k| !flags[k]).collect();
        let f: Vec<bool> = group.iter().map(|&k| flags[k]).collect();
        let seed = group_seed(&s, &f);
        if !seed.iter().any(|&b| b) { continue; }
        let sel: Vec<usize> = group.iter().zip(&seed).filter(|(_, &b)| b).map(|(&k, _)| k).collect();
        let first = measure(&sel, primary, gas, run)?;
        copy_into(row, &first);
        let weak_sel: Vec<usize> = group.iter().zip(use_.iter().zip(&s)).filter(|(_, (&u, &st))| u && !st).map(|(&k, _)| k).collect();
        if s.iter().any(|&b| b) && !weak_sel.is_empty() {
            let names: Vec<String> = sel.iter().map(|&k| catalog_keys[k].clone()).collect();
            let (v, _) = crate::pek_tools::weighted_np_velocity(&first, &names, None).map_err(|e| match e {
                crate::pek_tools::PekError::Value(s) => Value(s),
                crate::pek_tools::PekError::LinAlg(s) => LinAlg(s),
                crate::pek_tools::PekError::Unsupported(s) => Unsupported(s),
            })?;
            if !v[0].is_finite() {
                let not_s: Vec<String> = group.iter().zip(&s).filter(|(_, &st)| !st).map(|(&k, _)| catalog_keys[k].clone()).collect();
                let ones = vec![true; not_s.len()];
                clear_lines(row, &not_s, &ones, 1, not_s.len(), "");
                continue;
            }
            let crp = crpix.unwrap_or(1.0);
            let axis: Vec<f64> = (0..nw).map(|i| crval + ((i + 1) as f64 - crp) * cdelt).collect();
            let names_f: Vec<String> = first.cols.iter().map(|c| c.name.clone()).collect();
            let cols_f: Vec<Vec<f64>> = first.cols.iter().map(|c| c.as_float().unwrap()).collect();
            let model = crate::dap_tables::create_elines_model_el(&axis, &names_f, &cols_f, 1, 1.0, false)
                .map_err(|e| Value(format!("{e:?}")))?;
            let resid: Vec<f64> = gas.iter().zip(&model[0]).map(|(g, m)| g - m).collect();
            let weak = measure(&weak_sel, v[0], &resid, run)?;
            copy_into(row, &weak);
        }
    }
    let ncat = catalog_keys.len();
    clear_lines(row, &catalog_keys, flags, 1, ncat, "");
    Ok(())
}

/// `fixed_group_amplitudes(wave, gas, errors, lsf, bad, stellar, group, anchor, row, suffix, flux_lower_nsigma=...)`:
/// the anchor columns of `row` (renamed to `_pm` when `suffix != '_pm'`) feed `reconstruct_pm_from_strong` over the
/// single cluster `[group]`; only columns the reconstruction created are written back (`row[target] = column`,
/// replacing in place or appending). `anchor_keys` is `line_keys(anchor)`; `group` is given as (ids, float(wl)).
#[cfg(feature = "openblas64")]
#[allow(clippy::too_many_arguments)]
pub fn fixed_group_amplitudes(wave: &[f64], gas: &[f64], errors: &[f64], lsf: &[f64], bad: &[bool], stellar: &[f64],
                              group_ids: &[String], group_wl: &[f64], anchor_keys: &[String], row: &mut MTable,
                              suffix: &str, flux_lower_nsigma: Option<f64>)
                              -> Result<(), crate::pm_reconstruct::PmError> {
    let ends: Vec<String> = anchor_keys.iter().map(|k| format!("_{k}{suffix}")).collect();
    let cols: Vec<&MCol> = row.cols.iter().filter(|c| ends.iter().any(|e| c.name.ends_with(e.as_str()))).collect();
    if cols.is_empty() { return Ok(()); }
    let mut first = MTable { len: row.len, cols: cols.into_iter().cloned().collect() };
    if suffix != "_pm" {
        for c in first.cols.iter_mut() {
            let base = c.name.strip_suffix(suffix).unwrap_or(&c.name).to_string();
            c.name = base + "_pm";
        }
    }
    let group = vec![(group_ids.to_vec(), group_wl.to_vec())];
    let result = crate::pm_reconstruct::reconstruct_pm_from_strong(wave, gas, errors, lsf, bad, group_ids, group_wl,
                                                                   &group, &first, stellar, 30.0, flux_lower_nsigma)?;
    for c in &result.cols {
        if first.get(&c.name).is_some() { continue; }
        let target = format!("{}{suffix}", c.name.strip_suffix("_pm").unwrap_or(&c.name));
        let col = MCol { name: target.clone(), data: c.data.clone(), mask: c.mask.clone() };
        match row.cols.iter_mut().find(|x| x.name == target) {
            Some(x) => *x = col,
            None => row.cols.push(col),
        }
    }
    Ok(())
}

/// `rebuild_model(wave, table, suffix)`: the NP model (`create_elines_model_el`) for an empty suffix, else the
/// PM model of the `flux_`/`vel_`/`disp_` columns ending in `suffix` (renamed to `_pm`). With no such column,
/// astropy's `table[[]]` is a zero-row slice keeping every column, so the PM builder still checks the table's
/// own `_pm` lines and returns a (0, n_wave) model. Text columns are never read by the builders and are passed
/// as NaN placeholders; masked entries read as NaN (`float(np.ma.masked)`).
#[cfg(feature = "openblas64")]
pub fn rebuild_model(wave: &[f64], table: &MTable, suffix: &str) -> Result<Vec<Vec<f64>>, crate::synthesis::SynthError> {
    let floats = |c: &MCol| c.as_float().unwrap_or_else(|_| vec![f64::NAN; table.len]);
    if suffix.is_empty() {
        let names: Vec<String> = table.cols.iter().map(|c| c.name.clone()).collect();
        let cols: Vec<Vec<f64>> = table.cols.iter().map(floats).collect();
        return crate::dap_tables::create_elines_model_el(wave, &names, &cols, table.len, 1.0, false);
    }
    let sel: Vec<&MCol> = table.cols.iter()
        .filter(|c| (c.name.starts_with("flux_") || c.name.starts_with("vel_") || c.name.starts_with("disp_"))
                && c.name.ends_with(suffix))
        .collect();
    if sel.is_empty() {
        let names: Vec<String> = table.cols.iter().map(|c| c.name.clone()).collect();
        let cols: Vec<Vec<f64>> = table.cols.iter().map(|_| vec![]).collect();
        return crate::dap_tables::create_elines_model_pm(wave, &names, &cols, 0, 1.0, false);
    }
    let names: Vec<String> = sel.iter().map(|c| if suffix != "_pm" {
        format!("{}_pm", c.name.strip_suffix(suffix).unwrap_or(&c.name))
    } else { c.name.clone() }).collect();
    let cols: Vec<Vec<f64>> = sel.iter().map(|c| floats(c)).collect();
    crate::dap_tables::create_elines_model_pm(wave, &names, &cols, table.len, 1.0, false)
}
