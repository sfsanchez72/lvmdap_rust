//! `dap_clean_st_mw.archive_mw_component`: append the subtracted first-pass MW data to the completed LV refit.
//!
//! The reference opens the first-pass product, the refit DAP product and its MODEL with astropy, appends
//! `FIRSTPASS_*` copies of the first-pass `_Cnn` emission tables, the remeasured foreground tables
//! (component 2 names, compact chunk names, MW cards, output precision), the `second` and Gaia flag columns of
//! `PT`, the archived MW plane of the MODEL, and MW cards in both primary headers, then writes both products
//! through a temporary directory beside the refit. This port works on the stored HDUs (header cards, raw data):
//! HDUs astropy leaves untouched are copied byte for byte; rebuilt tables follow `BinTableHDU(data, header=...)`
//! / `from_columns` (`production_products::rebuild_table`); in-place column assignments patch the row bytes.
//! A `.gz` destination is written as a gzip container (stored blocks), so the decompressed FITS stream is the
//! compared product, as for the other gzip outputs.
use crate::fits_table::OutCol;
use crate::production_products::{rebuild_table, table_columns, TCol};
use crate::pyfits::{read_hdus_raw, Card, FitsError, Header, Pos, Value};
use crate::recipe_ports::{compact_extension_name, component_column};
use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

/// The pointing-table columns read by the function (`pt['id']` and the three Gaia flags; None = absent column).
#[derive(Clone, Debug)]
pub struct PtInput {
    pub id: Vec<String>,
    pub gaia_mw_star: Option<Vec<bool>>,
    pub cleaned: Option<Vec<bool>>,
    pub gaia_clean_warning: Option<Vec<i16>>,
    /// `pt['fiberid']` and `pt['gaia_frac']` (fac00ed: the first-pass star guess fraction).
    pub fiberid: Option<Vec<i64>>,
    pub gaia_frac: Option<Vec<f64>>,
    /// Rust only: 0 not cleaned, 1 first-pass guess, 2 template fit (fallback for bad neighbour fits).
    pub clean_method: Option<Vec<i16>>,
}

/// A float image plane stack in its NumPy dtype (C order).
#[derive(Clone, Debug)]
pub enum Plane { F32(Vec<f32>), F64(Vec<f64>) }

impl Plane {
    fn len(&self) -> usize { match self { Plane::F32(v) => v.len(), Plane::F64(v) => v.len() } }
}

type Hdu = (Header, Vec<u8>);

fn fe(e: FitsError) -> String { format!("{e:?}") }

fn extname(h: &Header, k: usize) -> String {
    match h.get("EXTNAME") { Some(Value::Str(s)) => s.trim_end().to_uppercase(), _ => if k == 0 { "PRIMARY".into() } else { String::new() } }
}

/// `name in hdulist` (case-insensitive EXTNAME).
fn contains(hdus: &[Hdu], name: &str) -> bool {
    let n = name.trim().to_uppercase();
    hdus.iter().enumerate().any(|(k, h)| extname(&h.0, k) == n)
}

fn open(p: &Path) -> Result<Vec<Hdu>, String> {
    if !p.exists() { return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: '{}'", p.display())); }
    read_hdus_raw(p).map_err(fe)
}

/// Text cells of a binary-table column (`np.asarray(data[name], dtype=str)`).
fn text_cells(h: &Header, raw: &[u8], name: &str) -> Result<Vec<String>, String> {
    let (row, nrows, cols) = table_columns(h)?;
    let c = cols.iter().find(|c| c.name == name).ok_or_else(|| format!("KeyError: \"Key '{name}' does not exist.\""))?;
    let t = c.tform();
    if !t.ends_with('A') { return Err(format!("Unsupported: {name} is not a character column")); }
    Ok((0..nrows).map(|r| {
        let cell = &raw[r * row + c.offset()..r * row + c.offset() + c.width()];
        String::from_utf8_lossy(cell).trim_end_matches(|ch: char| ch == '\0' || ch.is_ascii_whitespace()).to_string()
    }).collect())
}

/// `EMISSION_EXTENSION.fullmatch(name)`: `((?:NP|PM|PEK|BEST)_ELINES_[BRI])(?:_(\d+))?(_C\d{2})`.
fn emission_match(name: &str) -> Option<(String, Option<String>, String)> {
    let p = ["NP", "PM", "PEK", "BEST"].iter().find(|p| name.starts_with(*p))?;
    let rest = name[p.len()..].strip_prefix("_ELINES_")?;
    let band = rest.chars().next().filter(|c| "BRI".contains(*c))?;
    let stem = format!("{p}_ELINES_{band}");
    let rest = &rest[1..];
    let tail = |s: &str| -> Option<String> {
        let d = s.strip_prefix("_C")?;
        (d.len() == 2 && d.chars().all(|c| c.is_ascii_digit())).then(|| s.to_string())
    };
    if let Some(sfx) = tail(rest) { return Some((stem, None, sfx)); }
    let d = rest.strip_prefix('_')?;
    let n = d.find(|c: char| !c.is_ascii_digit())?;
    if n == 0 { return None; }
    tail(&d[n..]).map(|sfx| (stem, Some(d[..n].to_string()), sfx))
}

/// `header.add_history(text)` for a short ASCII text: after the last HISTORY card (no blank card used), or
/// appended at the bottom.
fn add_history(h: &mut Header, text: &str) -> Result<(), String> {
    if text.len() > 72 || !text.is_ascii() { return Err("Unsupported: long HISTORY text".into()); }
    let card = Card::new("HISTORY", Value::Str(text.into()), "");
    match h.cards.iter().rposition(|c| c.keyword == "HISTORY") {
        Some(i) if i + 1 < h.cards.len() => h.cards.insert(i + 1, card),
        Some(_) => h.cards.push(card),
        None => h.append(card, true, false),
    }
    Ok(())
}

fn set(h: &mut Header, k: &str, v: Value, comment: Option<&str>) -> Result<(), String> {
    match comment {
        None => h.setitem(k, v).map_err(fe),
        Some(c) => h.set(k, Some(v), Some(c), None, None).map_err(fe),
    }
}

/// Python `==` of two header values (`header.get(key)`; None for a missing card).
fn py_eq(a: Option<&Value>, b: Option<&Value>) -> Result<bool, String> {
    let num = |v: &Value| match v {
        Value::Int(i) | Value::NpInt(i) => Some(*i as f64), Value::Bool(t) => Some(*t as i64 as f64),
        Value::Float(f) | Value::NpFloat(f) => Some(*f), _ => None,
    };
    Ok(match (a, b) {
        (None, None) => true,
        (None, Some(_)) | (Some(_), None) => false,
        (Some(Value::Str(x)), Some(Value::Str(y))) => x.trim_end() == y.trim_end(),
        (Some(Value::Str(_)), Some(_)) | (Some(_), Some(Value::Str(_))) => false,
        (Some(x), Some(y)) => match (num(x), num(y)) {
            (Some(p), Some(q)) => {
                // int == int compares exactly
                match (x, y) { (Value::Int(i) | Value::NpInt(i), Value::Int(j) | Value::NpInt(j)) => i == j, _ => p == q }
            }
            _ => return Err(format!("Unsupported: header value comparison {x:?} / {y:?}")),
        },
    })
}

fn take(c: &OutCol, idx: &[usize]) -> Result<OutCol, String> {
    fn t<T: Clone>(v: &[T], idx: &[usize]) -> Vec<T> { idx.iter().map(|&i| v[i].clone()).collect() }
    let m = |m: &Option<Vec<bool>>| m.as_ref().map(|m| t(m, idx));
    Ok(match c {
        OutCol::Text(v, k) => OutCol::Text(t(v, idx), m(k)),
        OutCol::TextW(v, w) => OutCol::TextW(t(v, idx), *w),
        OutCol::Bool(v, k) => OutCol::Bool(t(v, idx), m(k)),
        OutCol::I8(v) => OutCol::I8(t(v, idx)),
        OutCol::U8(v, k) => OutCol::U8(t(v, idx), m(k)),
        OutCol::I16(v, k) => OutCol::I16(t(v, idx), m(k)),
        OutCol::I32(v, k) => OutCol::I32(t(v, idx), m(k)),
        OutCol::I64(v, k) => OutCol::I64(t(v, idx), m(k)),
        OutCol::F32(v, k) => OutCol::F32(t(v, idx), m(k)),
        OutCol::F64(v, k) => OutCol::F64(t(v, idx), m(k)),
        _ => return Err("Unsupported: vector or bytes column in a foreground table".into()),
    })
}

fn text_values(c: &OutCol) -> Option<&Vec<String>> {
    match c { OutCol::Text(v, None) | OutCol::TextW(v, _) => Some(v), _ => None }
}

/// The FITS bytes of one cell of format `tform` (B, I, J, K, E, D or L) holding `v` (NumPy assignment casts).
fn cell_bytes(tform: &str, v: f64, logical_true: bool) -> Result<Vec<u8>, String> {
    Ok(match tform {
        "L" | "1L" => vec![if logical_true { b'T' } else { b'F' }],
        "B" | "1B" => vec![(v as i64) as u8],
        "I" | "1I" => ((v as i64) as i16).to_be_bytes().to_vec(),
        "J" | "1J" => ((v as i64) as i32).to_be_bytes().to_vec(),
        "K" | "1K" => (v as i64).to_be_bytes().to_vec(),
        "E" | "1E" => (v as f32).to_be_bytes().to_vec(),
        "D" | "1D" => v.to_be_bytes().to_vec(),
        t => return Err(format!("Unsupported: assignment to a {t} column")),
    })
}

/// The refit `PT` HDU with the logical-column assignments that astropy holds only in the converted (bool) arrays
/// until the HDU is written: `(offset, width, cells)` per column, in row order.
struct PtState { hdu: Hdu, pending: Vec<(usize, Vec<u8>)>, in_memory: bool }

/// `refit_pt.data[name] = values` for an existing column, then `BinTableHDU.from_columns(columns + new,
/// header=..., name='PT')` for the new ones (`(name, TFORM, values, truth)`).
///
/// Replicated astropy imperfection: on the table read from the file, an in-place assignment to a logical (`L`)
/// column only updates the converted bool array, and `from_columns` copies the raw 'T'/'F' bytes, so the rebuilt
/// table keeps the previous logical values. Assignments to numeric columns write the raw field and survive the
/// rebuild, and so do logical assignments on a table already rebuilt in memory. Without a rebuild, the logical
/// assignments are written out (`_scale_back`).
fn pt_columns(state: &mut PtState, assign: &[(&str, &str, Vec<f64>, Vec<bool>)]) -> Result<(), String> {
    let (row, nrows, cols) = table_columns(&state.hdu.0)?;
    let mut new: Vec<&(&str, &str, Vec<f64>, Vec<bool>)> = Vec::new();
    for a in assign {
        match cols.iter().find(|c| c.name == a.0) {
            Some(c) => {
                if c.values.iter().any(|(k, _)| k == "TZERO" || k == "TSCAL") { return Err(format!("Unsupported: assignment to the scaled PT column {}", a.0)); }
                let t = c.tform();
                let logical = t == "L" || t == "1L";
                let mut cells = Vec::with_capacity(nrows * c.width());
                for r in 0..nrows {
                    let b = cell_bytes(&t, a.2[r], a.3[r])?;
                    if b.len() != c.width() { return Err("Unsupported: column width".into()); }
                    cells.extend(b);
                }
                if logical && !state.in_memory {
                    state.pending.retain(|p| p.0 != c.offset());
                    state.pending.push((c.offset(), cells));
                } else {
                    for r in 0..nrows {
                        state.hdu.1[r * row + c.offset()..r * row + c.offset() + c.width()].copy_from_slice(&cells[r * c.width()..(r + 1) * c.width()]);
                    }
                }
            }
            None => new.push(a),
        }
    }
    if new.is_empty() { return Ok(()); }
    let raw = &state.hdu.1;
    let widths: Vec<usize> = new.iter().map(|a| cell_bytes(a.1, 0.0, false).map(|b| b.len())).collect::<Result<_, _>>()?;
    let wide = row + widths.iter().sum::<usize>();
    let mut joined = Vec::with_capacity(wide * nrows);
    for r in 0..nrows {
        joined.extend_from_slice(&raw[r * row..(r + 1) * row]);
        for a in &new { joined.extend(cell_bytes(a.1, a.2[r], a.3[r])?); }
    }
    let mut extra: Vec<TCol> = Vec::new();
    let mut off = row;
    for (a, w) in new.iter().zip(&widths) { extra.push(TCol::appended(a.0, a.1, off, *w, a.1 == "L")); off += w; }
    let picked: Vec<(&TCol, String)> = cols.iter().chain(extra.iter()).map(|c| (c, c.name.clone())).collect();
    state.hdu = rebuild_table(&state.hdu.0, &joined, wide, &(0..nrows).collect::<Vec<_>>(), &picked, Some("PT"))?;
    state.pending.clear();
    state.in_memory = true;
    Ok(())
}

/// The PT HDU as written: pending logical assignments applied to the row bytes.
fn pt_finish(state: PtState) -> Result<Hdu, String> {
    let (row, nrows, _) = table_columns(&state.hdu.0)?;
    let (h, mut raw) = state.hdu;
    for (off, cells) in &state.pending {
        let w = if nrows == 0 { 0 } else { cells.len() / nrows };
        for r in 0..nrows { raw[r * row + off..r * row + off + w].copy_from_slice(&cells[r * w..(r + 1) * w]); }
    }
    Ok((h, raw))
}

/// `os.path.normpath(os.path.abspath(p))`.
fn abspath(p: &Path) -> Result<PathBuf, String> {
    let a = std::path::absolute(p).map_err(|e| format!("OSError: {e}"))?;
    let mut out = PathBuf::new();
    for c in a.components() {
        match c {
            Component::ParentDir => { if out.parent().is_some() { out.pop(); } }
            Component::CurDir => {}
            c => out.push(c.as_os_str()),
        }
    }
    Ok(out)
}

/// `os.path.relpath(path, start)` for absolute, normalized paths.
fn relpath(path: &Path, start: &Path) -> String {
    let a: Vec<_> = path.components().collect();
    let b: Vec<_> = start.components().collect();
    let i = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let mut parts: Vec<String> = vec!["..".into(); b.len() - i];
    parts.extend(a[i..].iter().map(|c| c.as_os_str().to_string_lossy().to_string()));
    if parts.is_empty() { ".".into() } else { parts.join("/") }
}

/// `HDUList.update_extend()` before writing.
fn update_extend(hdus: &mut [Hdu]) -> Result<(), String> {
    let more = hdus.len() > 1;
    let h = &mut hdus[0].0;
    match h.get("EXTEND") {
        Some(v) => { if more && !matches!(v, Value::Bool(true)) { h.setitem("EXTEND", Value::Bool(true)).map_err(fe)?; } }
        None if more => {
            let n = match h.get("NAXIS") { Some(Value::Int(n)) => *n, _ => 0 };
            let after = if n == 0 { "NAXIS".to_string() } else { format!("NAXIS{n}") };
            h.set("EXTEND", Some(Value::Bool(true)), None, None, Some(Pos::Key(after))).map_err(fe)?;
        }
        None => {}
    }
    Ok(())
}

/// `archive_mw_component(source, dap_path, model_path, component, pt, observed, mw_model, model_rows,
/// source_model_header, foreground_tables, precision, scale)`.
/// - `observed` and `mw_model` are (rows, `nwave`) in C order; `mw_model` keeps its NumPy dtype.
/// - `foreground_tables` are the dict items in order, each an astropy Table as (name, column) pairs.
/// - `now` is the gzip modification time of `.gz` outputs.
///
/// Errors carry the Python exception text; nothing is written on error.
#[allow(clippy::too_many_arguments)]
pub fn archive_mw_component(source: &Path, dap_path: &Path, model_path: &Path, component: i64, pt: &PtInput,
                            observed: &[f64], mw_model: &Plane, nwave: usize, model_rows: &[bool],
                            source_model_header: &Header, foreground_tables: &[(String, Vec<(String, OutCol)>)],
                            precision: i64, scale: f64, now: f64, star_model: Option<&[f64]>) -> Result<(), String> {
    let component_suffix = format!("_C{component:02}");
    let model_name = "gas_model_best_C02";
    let first_ids = &pt.id;
    let first = open(source)?;
    let mut dap = open(dap_path)?;
    let mut model = open(model_path)?;
    let pt_index = dap.iter().enumerate().position(|(k, h)| extname(&h.0, k) == "PT").ok_or("KeyError: \"Extension 'PT' not found.\"")?;
    let refit_ids = text_cells(&dap[pt_index].0, &dap[pt_index].1, "id")?;
    let mut first_index: HashMap<&str, usize> = HashMap::new();
    for (i, k) in first_ids.iter().enumerate() { first_index.insert(k, i); }
    let mut refit_index: HashMap<&str, usize> = HashMap::new();
    for (i, k) in refit_ids.iter().enumerate() { refit_index.insert(k, i); }
    let fk: HashSet<&str> = first_index.keys().copied().collect();
    let rk: HashSet<&str> = refit_index.keys().copied().collect();
    if first_index.len() != first_ids.len() || refit_index.len() != refit_ids.len() || fk != rk {
        return Err("ValueError: First-pass and LV refit PT must contain the same unique fiber IDs".into());
    }
    let order: Vec<usize> = refit_ids.iter().map(|k| first_index[k.as_str()]).collect();

    for (k, (h, raw)) in first.iter().enumerate() {
        let hname = extname(h, k);
        let Some((stem, chunk, sfx)) = emission_match(&hname) else { continue };
        if sfx != component_suffix { continue; }
        let chunk: i64 = match chunk { None => 1, Some(d) => d.parse().map_err(|_| "Unsupported: chunk number".to_string())? };
        let name = format!("FIRSTPASS_{}", compact_extension_name(&stem, chunk, 2));
        let ids = text_cells(h, raw, "id")?;
        let uniq: HashSet<&str> = ids.iter().map(|s| s.as_str()).collect();
        if uniq.len() != ids.len() || !uniq.iter().all(|s| refit_index.contains_key(s)) {
            return Err(format!("ValueError: {hname} has duplicate or unmatched fiber IDs"));
        }
        let mut rows: Vec<usize> = (0..ids.len()).collect();
        rows.sort_by_key(|&i| refit_index[ids[i].as_str()]);
        if contains(&dap, &name) { return Err(format!("ValueError: LV refit already contains {name}")); }
        let (row, _, cols) = table_columns(h)?;
        let mut names: Vec<String> = cols.iter().map(|c| c.name.clone()).collect();
        if component != 2 {
            for j in 0..names.len() {
                if let Some(base) = names[j].strip_suffix(&component_suffix) {
                    let new = format!("{base}_C02");
                    if new != names[j] && names.contains(&new) { return Err(format!("ValueError: New name {new} already exists.")); }
                    names[j] = new;
                }
            }
        }
        let picked: Vec<(&TCol, String)> = cols.iter().zip(names).collect();
        let (mut ch, cd) = rebuild_table(h, raw, row, &rows, &picked, Some(&name))?;
        set(&mut ch, "MW", Value::Bool(true), None)?;
        set(&mut ch, "MWCOMP", Value::Int(component), None)?;
        add_history(&mut ch, "First-pass measurements of the MW component.")?;
        dap.push((ch, cd));
    }

    for (method, measurements) in foreground_tables {
        let ids = measurements.iter().find(|c| c.0 == "id").ok_or("KeyError: 'id'")?;
        let ids = text_values(&ids.1).ok_or("Unsupported: non-text id column")?;
        if ids != first_ids { return Err(format!("ValueError: {method} foreground measurements are out of PT order")); }
        let mut aligned: Vec<(String, OutCol)> = measurements.iter().map(|(n, c)| Ok((n.clone(), take(c, &order)?))).collect::<Result<_, String>>()?;
        let id_fib = OutCol::I64((0..refit_ids.len() as i64).collect(), None);
        match aligned.iter_mut().find(|c| c.0 == "id_fib") { Some(c) => c.1 = id_fib, None => aligned.push(("id_fib".into(), id_fib)) };
        let colnames: Vec<String> = aligned.iter().map(|c| c.0.clone()).collect();
        let bands = crate::dap_models::split_fe_table(&colnames, crate::dap_models::FIT_QUALITY_W_BR, crate::dap_models::FIT_QUALITY_W_RI)
            .map_err(|e| match e { crate::dap_models::ModelError::Value(m) => format!("ValueError: {m}"), crate::dap_models::ModelError::Key(m) => format!("KeyError: {m}") })?;
        for (band, names) in ["B", "R", "I"].iter().zip(bands) {
            let stem = format!("{method}_ELINES_{band}");
            let mut table: Vec<(String, OutCol)> = names.iter().map(|n| (n.clone(), aligned.iter().find(|c| &c.0 == n).unwrap().1.clone())).collect();
            for j in 0..table.len() {
                let out = component_column(&table[j].0, 2);
                if out != table[j].0 {
                    if table.iter().any(|c| c.0 == out) { return Err(format!("KeyError: 'Column {out} already exists'")); }
                    table[j].0 = out;
                }
            }
            for (chunk, (mut h, d)) in crate::fits_table::split_fits_emission_hdus(&table, &stem, 999)?.into_iter().enumerate() {
                let name = compact_extension_name(&stem, chunk as i64 + 1, 2);
                h.setitem("EXTNAME", Value::Str(name.clone())).map_err(fe)?;
                if contains(&dap, &name) { return Err(format!("ValueError: LV refit already contains {name}")); }
                set(&mut h, "MW", Value::Bool(true), None)?;
                set(&mut h, "MWMETH", Value::Str("REMEASURED".into()), Some("Gas fit to the subtracted MW plane"))?;
                // `lv_star_cleaning_method: template` (no guess gaia_frac): the star error is in the variance, as in 3.2.0
                if pt.gaia_frac.is_none() || pt.clean_method.as_ref().is_some_and(|m| m.contains(&2)) {
                    set(&mut h, "MWERR", Value::Str("OBS+FGVAR+STAR".into()), Some("Observed, MW and Gaia-star variance"))?;
                } else {
                    set(&mut h, "MWERR", Value::Str("OBS+FGVAR".into()), Some("Observed and MW-model variance"))?;
                }
                set(&mut h, "MWEWREF", Value::Str("FIRSTPASS".into()), Some("First-pass stellar model"))?;
                set(&mut h, "MWFSCALE", Value::Float(scale), Some("MODEL flux density to DAP fit units"))?;
                add_history(&mut h, "Fits use unmasked samples with positive cleaned variance.")?;
                add_history(&mut h, if pt.gaia_frac.is_none() || pt.clean_method.as_ref().is_some_and(|m| m.contains(&2)) { "Observed, MW-model and Gaia-star errors added in quadrature." }
                                   else { "Observed and MW-model errors added in quadrature." })?;
                dap.push(crate::output_precision::cast_output_table(&(h, d), precision)?);
            }
        }
    }

    if model_rows.len() != first_ids.len() { return Err("Unsupported: model_rows length".into()); }
    let second: Vec<f64> = order.iter().map(|&i| model_rows[i] as u8 as f64).collect();
    let second_t: Vec<bool> = order.iter().map(|&i| model_rows[i]).collect();
    let mut state = PtState { hdu: dap[pt_index].clone(), pending: Vec::new(), in_memory: false };
    pt_columns(&mut state, &[("second", "B", second, second_t)])?;
    let mut flags = Vec::new();
    let tf = |v: &Option<Vec<bool>>, n: &str| -> Result<(Vec<f64>, Vec<bool>), String> {
        let v = v.as_ref().ok_or_else(|| format!("KeyError: '{n}'"))?;
        Ok((order.iter().map(|&i| v[i] as u8 as f64).collect(), order.iter().map(|&i| v[i]).collect()))
    };
    let (a, b) = tf(&pt.gaia_mw_star, "gaia_mw_star")?;
    flags.push(("gaia_mw_star", "L", a, b));
    let (a, b) = tf(&pt.cleaned, "cleaned")?;
    flags.push(("cleaned", "L", a, b));
    let w = pt.gaia_clean_warning.as_ref().ok_or("KeyError: 'gaia_clean_warning'")?;
    flags.push(("gaia_clean_warning", "I", order.iter().map(|&i| w[i] as f64).collect(), order.iter().map(|&i| w[i] != 0).collect()));
    if let Some(gf) = pt.gaia_frac.as_ref() {
        flags.push(("gaia_frac", "D", order.iter().map(|&i| gf[i]).collect(), order.iter().map(|&i| gf[i] != 0.0).collect()));
    }
    if let Some(m) = pt.clean_method.as_ref() {
        flags.push(("gaia_clean_method", "I", order.iter().map(|&i| m[i] as f64).collect(), order.iter().map(|&i| m[i] != 0).collect()));
    }
    pt_columns(&mut state, &flags)?;
    dap[pt_index] = pt_finish(state)?;
    // Owner 2026-12-20 (fac00ed): gaia_frac from the first-pass star guess, also in GAIA_FIBER (matched by fiberid,
    // NaN for a fibre absent from the PT).
    if let (Some(gf), Some(k)) = (pt.gaia_frac.as_ref(), dap.iter().enumerate().position(|(k, h)| extname(&h.0, k) == "GAIA_FIBER")) {
        let (row, nrows, cols) = table_columns(&dap[k].0)?;
        if let Some(c) = cols.iter().find(|c| c.name == "gaia_frac") {
            if c.values.iter().any(|(n, _)| n == "TZERO" || n == "TSCAL") { return Err("Unsupported: scaled GAIA_FIBER gaia_frac".into()); }
            let ids = pt.fiberid.as_ref().ok_or("KeyError: 'fiberid'")?;
            let mut guess_frac: HashMap<i64, f64> = HashMap::new();
            for (f, v) in ids.iter().zip(gf) { guess_frac.insert(*f, *v); }
            let table = crate::pt_tables::read_bintable(&dap[k].0, &dap[k].1, "GAIA_FIBER")?;
            let fib = match table.iter().find(|c| c.0 == "fiberid").map(|c| &c.1) {
                Some(crate::pt_tables::GCol::Int(v, _)) => v.clone(),
                Some(_) => return Err("Unsupported: non-integer GAIA_FIBER fiberid".into()),
                None => return Err("KeyError: 'fiberid'".into()),
            };
            let t = c.tform();
            let (off, w) = (c.offset(), c.width());
            for r in 0..nrows {
                let v = guess_frac.get(&fib[r]).copied().unwrap_or(f64::NAN);
                let b = cell_bytes(&t, v, v != 0.0)?;
                if b.len() != w { return Err("Unsupported: GAIA_FIBER gaia_frac width".into()); }
                dap[k].1[r * row + off..r * row + off + w].copy_from_slice(&b);
            }
        }
    }

    // MODEL
    let (mh, mraw) = &model[0];
    let int = |k: &str| match mh.get(k) { Some(Value::Int(v)) | Some(Value::NpInt(v)) => Some(*v), _ => None };
    let naxis = int("NAXIS").unwrap_or(0);
    if naxis == 0 { return Err("AttributeError: 'NoneType' object has no attribute 'shape'".into()); }
    let shape: Vec<usize> = (1..=naxis).rev().map(|i| int(&format!("NAXIS{i}")).unwrap_or(0) as usize).collect();
    let nrow_mw = if nwave == 0 { 0 } else { mw_model.len() / nwave };
    let grid_ok = shape.len() == 3 && shape[1] == nrow_mw && shape[2] == nwave;
    let mut differs = false;
    for key in ["CRVAL1", "CRPIX1", "CDELT1", "CTYPE1", "CUNIT1", "BUNIT"] {
        if grid_ok && !py_eq(mh.get(key), source_model_header.get(key))? { differs = true; break; }
    }
    if !grid_ok || differs { return Err("ValueError: First-pass and LV refit MODEL grids or units differ".into()); }
    if ["BSCALE", "BZERO", "BLANK"].iter().any(|k| mh.contains(k)) { return Err("Unsupported: scaled MODEL image".into()); }
    let nplanes = shape[0];
    let plane = nrow_mw * nwave;
    let mut planes: HashMap<Option<String>, usize> = HashMap::new();
    for i in 0..nplanes {
        let key = match mh.get(&format!("NAME{i}")) { None => None, Some(Value::Str(s)) => Some(s.trim_end().to_string()),
                                                       Some(v) => return Err(format!("Unsupported: NAME{i} = {v:?}")) };
        planes.insert(key, i);
    }
    if planes.contains_key(&Some(model_name.to_string())) { return Err(format!("ValueError: LV refit MODEL already contains {model_name}")); }
    let bitpix = int("BITPIX").unwrap_or(0);
    let wide = bitpix == -64 || matches!(mw_model, Plane::F64(_));
    let org = *planes.get(&Some("org_spec".into())).ok_or("KeyError: 'org_spec'")?;
    let res = planes.get(&Some("res_joint_spec".into())).copied();
    let joint = match res { Some(_) => Some(*planes.get(&Some("mod_joint_spec".into())).ok_or("KeyError: 'mod_joint_spec'")?), None => None };
    if observed.len() != plane { return Err("Unsupported: observed shape".into()); }
    let src: Vec<f64> = match bitpix {
        -32 => mraw.chunks_exact(4).map(|c| f32::from_be_bytes(c.try_into().unwrap()) as f64).collect(),
        -64 => mraw.chunks_exact(8).map(|c| f64::from_be_bytes(c.try_into().unwrap())).collect(),
        b => return Err(format!("Unsupported: MODEL BITPIX {b}")),
    };
    if src.len() != nplanes * plane { return Err("Unsupported: truncated MODEL data".into()); }
    let mw_at = |i: usize| match mw_model { Plane::F32(v) => v[i] as f64, Plane::F64(v) => v[i] };
    let mut data: Vec<f64> = src;
    for &r in &order { if r >= nrow_mw { return Err("IndexError: MW model row out of range".into()); } }
    if order.len() != nrow_mw { return Err("Unsupported: MODEL rows differ from the PT length".into()); }
    for &r in &order { for w in 0..nwave { data.push(mw_at(r * nwave + w)); } }
    for (j, &r) in order.iter().enumerate() {
        for w in 0..nwave {
            let v = observed[r * nwave + w];
            data[org * plane + j * nwave + w] = if wide { v } else { v as f32 as f64 };
        }
    }
    if let Some(star) = star_model {
        // Owner 2026-12-20 (fac00ed): the refit continuum model plus the subtracted Gaia stars, before res_joint_spec.
        if star.len() != plane { return Err("Unsupported: star model shape".into()); }
        for name in ["model_spec", "mod_joint_spec"] {
            if let Some(&p) = planes.get(&Some(name.to_string())) {
                for (j, &r) in order.iter().enumerate() {
                    for w in 0..nwave {
                        let d = &mut data[p * plane + j * nwave + w];
                        let v = *d + star[r * nwave + w];
                        *d = if wide { v } else { v as f32 as f64 };
                    }
                }
            }
        }
    }
    if let (Some(res), Some(joint)) = (res, joint) {
        for i in 0..plane {
            let (a, b, c) = (data[org * plane + i], data[joint * plane + i], data[nplanes * plane + i]);
            data[res * plane + i] = if wide { a - b - c } else { ((a as f32 - b as f32) - c as f32) as f64 };
        }
    }
    let mut mh = mh.clone();
    let new_bitpix = if wide { -64 } else { -32 };
    if bitpix != new_bitpix { mh.setitem("BITPIX", Value::Int(new_bitpix)).map_err(fe)?; }
    mh.setitem("NAXIS3", Value::Int(nplanes as i64 + 1)).map_err(fe)?;
    let bytes: Vec<u8> = if wide { data.iter().flat_map(|v| v.to_be_bytes()).collect() } else { data.iter().flat_map(|v| (*v as f32).to_be_bytes()).collect() };
    add_history(&mut mh, "Archived MW plane includes the interpolated foreground.")?;
    set(&mut mh, &format!("NAME{nplanes}"), Value::Str(model_name.into()), None)?;
    set(&mut mh, &format!("CONTENT{nplanes}"), Value::Str(model_name.into()), Some("Contents of this MODEL plane"))?;
    model[0] = (mh, bytes);

    let mwsrc = relpath(&std::fs::canonicalize(source).map_err(|e| format!("OSError: {e}"))?,
                        &abspath(dap_path.parent().unwrap_or(Path::new("")))?);
    for product in [&mut dap, &mut model] {
        let h = &mut product[0].0;
        set(h, "MWRESULT", Value::Int(2), None)?;
        set(h, "MWSRC", Value::Str(mwsrc.clone()), None)?;
        set(h, "MWCOMP", Value::Int(component), None)?;
        set(h, "MWMETH", Value::Str("REMEASURED".into()), Some("C02 gas fit to the subtracted MW plane"))?;
    }

    let serialize = |hdus: &mut Vec<Hdu>| -> Result<Vec<u8>, String> {
        update_extend(hdus)?;
        let mut out = Vec::new();
        for (h, d) in hdus.iter() { out.extend(crate::fits_table::hdu_bytes(h, d).map_err(fe)?); }
        Ok(out)
    };
    let dap_bytes = serialize(&mut dap)?;
    let model_bytes = serialize(&mut model)?;
    let parent = dap_path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let tmp = parent.join(format!("tmp{}{:x}", std::process::id(), stamp));
    std::fs::create_dir(&tmp).map_err(|e| format!("FileNotFoundError: {e}"))?;
    let result = (|| -> Result<(), String> {
        let staged_dap = tmp.join(dap_path.file_name().ok_or("Unsupported: DAP path without a file name")?);
        let staged_model = tmp.join(model_path.file_name().ok_or("Unsupported: MODEL path without a file name")?);
        crate::gzip_read::write_fits_file(&staged_dap, dap_bytes, now).map_err(|e| format!("OSError: {e}"))?;
        crate::gzip_read::write_fits_file(&staged_model, model_bytes, now).map_err(|e| format!("OSError: {e}"))?;
        std::fs::rename(&staged_model, model_path).map_err(|e| format!("OSError: {e}"))?;
        std::fs::rename(&staged_dap, dap_path).map_err(|e| format!("OSError: {e}"))?;
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&tmp);
    result
}
