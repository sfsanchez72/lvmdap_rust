//! `lvmdap.dap_tools.DAP_extract_coeffs(tab_C_ord)` (pinned 8d55494; "not called within lvmdap"): the inverse of the
//! COEFFS pivot of `read_DAP_file`, one row per fibre and template.
//!
//! Replicated, in order:
//! - `rsp_ids = list(set(...))` of the `Teff_rsp_<n>` suffixes, in CPython's set order for the process hash seed
//!   (src/py_set_order.rs; `PYTHONHASHSEED`, seed 0 when unset or random);
//! - per id: `tab[['id'] + columns ending in _<n>]`, every column renamed with `str.replace('_<n>', '')` (astropy
//!   KeyError when the new name exists), and `id_rsp = <n>` (text column `<U{len}`);
//! - astropy `vstack` (outer join: a table without a column gives masked rows; the last non-None unit and
//!   description win; the common dtype is native-endian, so FITS `>f8` becomes float64), only for columns with one
//!   dtype across tables (other mixes are refused); a single table is returned unchanged;
//! - `id_fib = [int(id.split('.')[1])]` (int64), `id_rsp.astype(int)`, the renames to the COEFFS names (KeyError
//!   when a column is missing), and `sort('rsp')`: `np.argsort` of the int64 column (NumPy 2.3.5 AVX2 tie order,
//!   src/np_argsort.rs), applied to every column.
use crate::pt_tables::GCol;
use crate::read_dap::{ACol, ATable};

fn rename(t: &mut ATable, old: &str, new: &str) -> Result<(), String> {
    if !t.iter().any(|c| c.0 == old) { return Err(format!("KeyError: 'Column {old} does not exist'")); }
    if t.iter().any(|c| c.0 == new) { return Err(format!("KeyError: 'Column {new} already exists'")); }
    t.iter_mut().find(|c| c.0 == old).unwrap().0 = new.to_string();
    Ok(())
}

fn set_col(t: &mut ATable, name: &str, col: ACol) {
    match t.iter_mut().find(|c| c.0 == name) { Some(c) => c.1 = col, None => t.push((name.to_string(), col)) }
}

/// Python `int(text)` (base 10): surrounding whitespace, a sign, digits with single underscores between them.
fn py_int(text: &str, repr: &dyn Fn(&str) -> String) -> Result<i64, String> {
    let bad = || format!("ValueError: invalid literal for int() with base 10: {}", repr(text));
    let s = text.trim_matches(|c: char| c.is_whitespace());
    let (neg, body) = match s.as_bytes().first() { Some(b'-') => (true, &s[1..]), Some(b'+') => (false, &s[1..]), _ => (false, s) };
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") { return Err(bad()); }
    let digits: String = body.chars().filter(|&c| c != '_').collect();
    if !digits.chars().all(|c| c.is_ascii_digit()) { return Err(bad()); }
    let v: i64 = digits.parse().map_err(|_| "Unsupported: integer beyond int64 in DAP_extract_coeffs".to_string())?;
    Ok(if neg { -v } else { v })
}

fn py_repr(s: &str) -> String { crate::dap_models::py_repr_str(s) }

fn vstack(tables: Vec<ATable>) -> Result<ATable, String> {
    if tables.is_empty() { return Err("ValueError: no values provided to stack.".into()); }
    if tables.len() == 1 { return Ok(tables.into_iter().next().unwrap()); }
    let mut names: Vec<String> = vec![];
    for t in &tables { for (n, _) in t { if !names.contains(n) { names.push(n.clone()); } } }
    let lens: Vec<usize> = tables.iter().map(|t| t.first().map_or(0, |c| c.1.len())).collect();
    let mut out: ATable = vec![];
    for name in names {
        let present: Vec<Option<&ACol>> = tables.iter().map(|t| t.iter().find(|c| c.0 == name).map(|c| &c.1)).collect();
        let ins: Vec<&ACol> = present.iter().flatten().copied().collect();
        let first = &ins[0].data;
        let same = ins.iter().all(|c| match (&c.data, first) {
            (GCol::Str(..), GCol::Str(..)) => true,
            (a, b) => a.dtype() == b.dtype(),
        });
        if !same { return Err(format!("Unsupported: vstack of '{name}' columns with different dtypes")); }
        let masked = ins.iter().any(|c| c.mask.is_some()) || present.iter().any(|p| p.is_none());
        let mut mask = vec![];
        // astropy `common_dtype`: `np.array([arr[0] for arr in arrs]).dtype`, i.e. native byte order (`>f8` -> float64).
        let native = |d: &'static str| -> &'static str {
            match d { ">f8" => "float64", ">f4" => "float32", ">i8" => "int64", ">i4" => "int32", ">i2" => "int16", o => o }
        };
        let mut data = match first {
            GCol::Int(_, d) => GCol::Int(vec![], native(d)), GCol::Bool(_) => GCol::Bool(vec![]), GCol::F32(_, d) => GCol::F32(vec![], native(d)),
            GCol::F64(_, d) => GCol::F64(vec![], native(d)),
            GCol::Str(..) => GCol::Str(vec![], ins.iter().map(|c| if let GCol::Str(_, w) = c.data { w } else { 0 }).max().unwrap()),
        };
        let (mut unit, mut desc) = (None, None);
        for (p, &n) in present.iter().zip(&lens) {
            match p {
                Some(c) => {
                    if c.unit.is_some() { unit = c.unit.clone(); }
                    if c.description.is_some() { desc = c.description.clone(); }
                    match &c.mask { Some(m) => mask.extend(m.iter().copied()), None => mask.extend(std::iter::repeat_n(false, n)) }
                    match (&mut data, &c.data) {
                        (GCol::Int(o, _), GCol::Int(v, _)) => o.extend(v),
                        (GCol::Bool(o), GCol::Bool(v)) => o.extend(v),
                        (GCol::F32(o, _), GCol::F32(v, _)) => o.extend(v),
                        (GCol::F64(o, _), GCol::F64(v, _)) => o.extend(v),
                        (GCol::Str(o, _), GCol::Str(v, _)) => o.extend(v.iter().cloned()),
                        _ => unreachable!(),
                    }
                }
                None => {
                    mask.extend(std::iter::repeat_n(true, n));
                    match &mut data {
                        GCol::Int(o, _) => o.extend(std::iter::repeat_n(0, n)),
                        GCol::Bool(o) => o.extend(std::iter::repeat_n(false, n)),
                        GCol::F32(o, _) => o.extend(std::iter::repeat_n(0.0, n)),
                        GCol::F64(o, _) => o.extend(std::iter::repeat_n(0.0, n)),
                        GCol::Str(o, _) => o.extend(std::iter::repeat_n(String::new(), n)),
                    }
                }
            }
        }
        out.push((name, ACol { data, mask: if masked { Some(mask) } else { None }, unit, description: desc }));
    }
    Ok(out)
}

/// `DAP_extract_coeffs(tab_C_ord)` with the set order of `PYTHONHASHSEED=hash_seed`.
pub fn dap_extract_coeffs(tab: &ATable, hash_seed: u32) -> Result<ATable, String> {
    let rsp_all: Vec<String> = tab.iter().filter(|c| c.0.starts_with("Teff_rsp_")).map(|c| c.0.rsplit('_').next().unwrap().to_string()).collect();
    let order = crate::py_set_order::set_order(&rsp_all, hash_seed);
    let rsp_ids: Vec<&String> = order.iter().map(|&k| &rsp_all[k]).collect();
    let id = tab.iter().find(|c| c.0 == "id").ok_or("KeyError: 'id'")?;
    let mut tables = vec![];
    for rsp in rsp_ids {
        let suf = format!("_{rsp}");
        let mut t: ATable = vec![("id".to_string(), id.1.clone())];
        for c in tab.iter().filter(|c| c.0.ends_with(&suf)) { t.push(c.clone()); }
        let names: Vec<String> = t.iter().map(|c| c.0.clone()).collect();
        for n in names.iter().filter(|n| *n != "id") { rename(&mut t, n, &n.replace(&suf, ""))?; }
        let nrow = id.1.len();
        set_col(&mut t, "id_rsp", ACol::plain(GCol::Str(vec![rsp.clone(); nrow], rsp.chars().count().max(1))));
        tables.push(t);
    }
    let mut out = vstack(tables)?;
    let ids = out.iter().find(|c| c.0 == "id").ok_or("KeyError: 'id'")?;
    if ids.1.mask.as_ref().is_some_and(|m| m.iter().any(|&b| b)) { return Err("Unsupported: masked id values".into()); }
    let GCol::Str(idv, _) = &ids.1.data else { return Err("Unsupported: non-text id column".into()) };
    let mut id_fib = Vec::with_capacity(idv.len());
    for s in idv {
        let parts: Vec<&str> = s.split('.').collect();
        let piece = parts.get(1).ok_or("IndexError: list index out of range")?;
        id_fib.push(py_int(piece, &|x: &str| py_repr(x))?);
    }
    set_col(&mut out, "id_fib", ACol::plain(GCol::Int(id_fib, "int64")));
    let rc = out.iter_mut().find(|c| c.0 == "id_rsp").unwrap();
    let GCol::Str(rv, _) = &rc.1.data else { unreachable!() };
    let ints: Vec<i64> = rv.iter().map(|s| py_int(s, &|x: &str| format!("np.str_({})", py_repr(x)))).collect::<Result<_, _>>()?;
    rc.1 = ACol { data: GCol::Int(ints, "int64"), mask: rc.1.mask.clone(), unit: rc.1.unit.clone(), description: rc.1.description.clone() };
    for (a, b) in [("id_rsp", "rsp"), ("Teff_rsp", "TEFF"), ("Log_g_rsp", "LOGG"), ("Fe_rsp", "META"), ("alpha_rsp", "ALPHAM"),
                   ("W_rsp", "COEFF"), ("min_W_rsp", "Min.Coeff"), ("log_ML_rsp", "log(M/L)"), ("Av_rsp", "AV"),
                   ("n_W_rsp", "N.Coeff"), ("e_W_rsp", "Err.Coeff")] {
        rename(&mut out, a, b)?;
    }
    let rsp = out.iter().find(|c| c.0 == "rsp").unwrap();
    if rsp.1.mask.is_some() { return Err("Unsupported: sort of a masked rsp column".into()); }
    let GCol::Int(keys, _) = &rsp.1.data else { unreachable!() };
    if keys.iter().any(|&k| k.unsigned_abs() > (1u64 << 53)) { return Err("Unsupported: rsp beyond 2**53 in the argsort port".into()); }
    let idx: Vec<isize> = crate::np_argsort::np_argsort_f64(&keys.iter().map(|&k| k as f64).collect::<Vec<_>>()).into_iter().map(|i| i as isize).collect();
    for c in out.iter_mut() { c.1 = c.1.take(&idx); }
    Ok(out)
}
