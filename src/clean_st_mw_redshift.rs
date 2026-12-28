//! `_cmdline/dap_clean_st_mw.py`: `galaxy_redshift(target, cache, seed_catalog)`, the Local Volume redshift lookup
//! and cache used by the Milky Way foreground refit.
//!
//! Replicated:
//! - The lock is `cache.lock` (append mode, `flock(LOCK_EX)`). The cache, or the seed catalogue when the cache is
//!   not a file, is read with `csv.DictReader` on a `newline=''` stream (`crate::py_csv`).
//! - The first row whose `target` or `name` matches the target under `casefold` decides. The error order is: KeyError
//!   for a missing column, AttributeError for a short row (None), ValueError for a bad or non-finite redshift.
//! - Uncached names: the MW/THORN/ORION/LMC/SMC tokens give None; the name rewrites follow; for NGC names the SIMBAD
//!   query is restricted to `otype = 'Galaxy..'`. NED is queried only for a Local Volume name without a finite
//!   SIMBAD redshift. The new row is appended (`is_lv` added to the fields when absent) and written through
//!   `gaia_live.atomic_write` with `csv.DictWriter` (restval '', extrasaction 'raise').
//! - SIMBAD (`simbad_redshift_query('query_object', ...)`) and `Ned.query_object` are supplied by the caller: the
//!   rows `(str(main_id), rvz_redshift or None when masked)` or None, and the NED `Redshift` values (None when
//!   masked). Their errors propagate unchanged.
//! - Non-ASCII targets or catalogue fields are refused (`str.casefold` / `str.upper` beyond ASCII are not ported).

use crate::local_runner::{os_err, pjoin, py_mkdir_parents, py_path_str};
use crate::pointing_type::{atomic_write, py_parent, AwErr};
use crate::py_csv::{dict_reader, dict_to_list, format_record, split_lines_keepends, DictRow, RowVal};
use std::path::Path;

/// SIMBAD rows: `(str(main_id), rvz_redshift)`; `None` for a `None` result.
pub type SimbadRows = Option<Vec<(String, Option<f64>)>>;

fn key_err(k: &str) -> String { format!("KeyError: {}", crate::pyyaml_dump::py_repr_string(k).unwrap_or_default()) }

fn ascii(s: &str) -> Result<&str, String> {
    if s.is_ascii() { Ok(s) } else { Err("Unsupported: non-ASCII text (str.casefold/upper beyond ASCII not ported)".into()) }
}

/// `row[k].casefold()`.
fn casefold_field(row: &DictRow, k: &str) -> Result<String, String> {
    match row.get(k).ok_or_else(|| key_err(k))? {
        RowVal::Str(s) => Ok(ascii(s)?.to_ascii_lowercase()),
        RowVal::None => Err("AttributeError: 'NoneType' object has no attribute 'casefold'".into()),
        RowVal::List(_) => Err("AttributeError: 'list' object has no attribute 'casefold'".into()),
    }
}

/// `galaxy_redshift(target, cache, seed_catalog)`: `Ok(Some(z))`, `Ok(None)` for a non-LV target, or the exception.
pub fn galaxy_redshift(target: &str, cache: &Path, seed_catalog: &Path,
                       simbad: &mut dyn FnMut(&str, Option<&str>) -> Result<SimbadRows, String>,
                       ned: &mut dyn FnMut(&str) -> Result<Vec<Option<f64>>, String>) -> Result<Option<f64>, String> {
    let cache_s = py_path_str(&cache.to_string_lossy());
    py_mkdir_parents(&py_parent(&cache_s))?;
    let name = crate::local_runner::path_name(Path::new(&cache_s));
    if name.is_empty() {
        return Err(format!("ValueError: PosixPath({}) has an empty name", crate::pyyaml_dump::py_repr_string(&cache_s).unwrap_or_default()));
    }
    let lock_path = pjoin(Path::new(&py_parent(&cache_s)), &format!("{name}.lock"));
    let lock = std::fs::OpenOptions::new().append(true).create(true).open(&lock_path).map_err(|e| os_err(&e, &lock_path))?;
    lock.lock().map_err(|e| os_err(&e, &lock_path))?;
    let cache = Path::new(&cache_s);
    let source = if cache.is_file() { cache } else { seed_catalog };
    let bytes = std::fs::read(source).map_err(|e| os_err(&e, source))?;
    let text = String::from_utf8(bytes).map_err(|_| "Unsupported: non-UTF-8 catalogue (UnicodeDecodeError text not replicated)".to_string())?;
    let lines = split_lines_keepends(&text);
    let (fields, mut rows) = dict_reader(&lines)?;
    let mut fields = fields.ok_or("TypeError: 'NoneType' object is not iterable")?;
    let t_fold = ascii(target)?.to_ascii_lowercase();
    for row in &rows {
        let (a, b) = (casefold_field(row, "target")?, casefold_field(row, "name")?);
        if t_fold != a && t_fold != b { continue; }
        if matches!(row.get("is_lv"), Some(RowVal::Str(s)) if s == "false") { return Ok(None); }
        let text = match row.get("redshift").ok_or_else(|| key_err("redshift"))? {
            RowVal::Str(s) if !s.is_empty() => s.clone(),
            RowVal::List(_) => return Err("TypeError: float() argument must be a string or a real number, not 'list'".into()),
            _ => "nan".into(),
        };
        let z = crate::dap_models::py_float(&text).ok_or_else(|| format!("ValueError: could not convert string to float: {}",
                                                                         crate::pyyaml_dump::py_repr_string(&text).unwrap_or_default()))?;
        if !z.is_finite() { return Err(format!("ValueError: No finite cached redshift for {target}")); }
        return Ok(Some(z));
    }
    let upper = target.to_ascii_uppercase();
    if ["MW", "THORN", "ORION", "LMC", "SMC"].iter().any(|t| upper.contains(t)) { return Ok(None); }
    let mut name = target.replace("Fornax1", "Fornax").replace("Fornax2", "Fornax").replace("low", "").replace("up", "")
        .replace("SV_", "").replace("_dither", "");
    let ngc = name.to_ascii_uppercase().contains("NGC");
    let result = simbad(&name, if ngc { Some("otype = 'Galaxy..'") } else { None })?;
    let is_lv = !ngc || result.as_ref().is_some_and(|r| !r.is_empty());
    let mut z = f64::NAN;
    if let Some(r) = result.as_ref().filter(|r| !r.is_empty()) {
        name = r[0].0.clone();
        if let Some(v) = r[0].1 { z = v; }
    }
    if is_lv && !z.is_finite() {
        let n = ned(&name)?;
        if let Some(Some(v)) = n.first() { z = *v; }
    }
    if is_lv && !z.is_finite() { return Err(format!("ValueError: No SIMBAD or NED redshift for {target}")); }
    if !fields.iter().any(|f| f == "is_lv") { fields.push("is_lv".into()); }
    let new = [("target", target.to_string()), ("name", name), ("redshift", crate::npcompat::py_repr_f64(z)),
               ("is_lv", if is_lv { "true" } else { "false" }.to_string())];
    rows.push(DictRow { items: new.into_iter().map(|(k, v)| (Some(k.to_string()), RowVal::Str(v))).collect() });
    atomic_write(cache, |tmp: &Path| -> Result<(), AwErr> {
        let mut out = format_record(&fields);
        let mut err = None;
        for row in &rows {
            match dict_to_list(&fields, row) { Ok(v) => out.push_str(&format_record(&v)), Err(e) => { err = Some(e); break; } }
        }
        std::fs::write(tmp, out.as_bytes()).map_err(|e| AwErr::S(os_err(&e, tmp)))?;
        err.map_or(Ok(()), |e| Err(AwErr::S(e)))
    }).map_err(|e| match e { AwErr::S(s) => s, AwErr::Io(e) => format!("Unsupported: os.replace/unlink failed: {e}") })?;
    drop(lock);
    Ok(if is_lv { Some(z) } else { None })
}
