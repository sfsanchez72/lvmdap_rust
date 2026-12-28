//! `lvmdap/production_products.py`: `stamp_product`, `compact_model_derived`, `product_parameter_tables`.
use crate::pyfits::{FitsError, Header, Value};
use crate::recipe_ports::{compact_extension_name, compact_measurement, component_column, component_extension};
use crate::strong_priority::{MCol, MData, MTable};

/// `PRODUCT_VERSION`.
pub const PRODUCT_VERSION: &str = "2.1.6";
/// `IDENTIFIERS`.
pub const IDENTIFIERS: [&str; 4] = ["id", "id_fib", "fiberid", "ID"];

/// `stamp_product(header, profile)`: PRODVER and OUTPROF cards (`header[key] = (value, comment)`).
pub fn stamp_product(header: &mut Header, profile: &str) -> Result<(), FitsError> {
    header.set("PRODVER", Some(Value::Str(PRODUCT_VERSION.into())), Some("DAP FITS product schema version"), None, None)?;
    header.set("OUTPROF", Some(Value::Str(profile.into())), Some("Effective DAP output profile"), None, None)
}

/// Element type of MODEL planes.
pub trait Plane: Copy + PartialEq + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self> { const ZERO: Self; }
impl Plane for f32 { const ZERO: Self = 0.0; }
impl Plane for f64 { const ZERO: Self = 0.0; }

/// `compact_model_derived(data, names)` for planes of equal length -> (total, observed - total, gas_subtracted).
/// Err (ValueError of `list.index`) when a required plane is missing.
pub fn compact_model_derived<T: Plane>(data: &[Vec<T>], names: &[String]) -> Result<(Vec<T>, Vec<T>, Vec<T>), String> {
    let idx = |n: &str| names.iter().position(|x| x == n).ok_or(format!("ValueError: '{n}' is not in list"));
    let observed = &data[idx("org_spec")?];
    let stellar = &data[idx("model_spec")?];
    let primary = &data[idx("gas_model_best")?];
    let mut total: Vec<T> = stellar.iter().zip(primary).map(|(&s, &p)| s + p).collect();
    let mut gas_subtracted: Vec<T> = observed.iter().zip(primary).map(|(&o, &p)| o - p).collect();
    if let Ok(k) = idx("gas_model_second") {
        let secondary = &data[k];
        for i in 0..total.len() {
            if secondary[i] != T::ZERO {
                total[i] = total[i] + secondary[i];
                gas_subtracted[i] = gas_subtracted[i] - secondary[i];
            }
        }
    }
    let residual = observed.iter().zip(&total).map(|(&o, &t)| o - t).collect();
    Ok((total, residual, gas_subtracted))
}

fn col_len(c: &MCol) -> usize {
    match &c.data { MData::F64(v) => v.len(), MData::F32(v) => v.len(), MData::I64(v) => v.len(), MData::Bool(v) => v.len(), MData::Str(v) => v.len() }
}

/// An empty-row copy of every column (astropy `table[[]]`, which selects no rows).
fn zero_rows(t: &MTable) -> MTable {
    let cols = t.cols.iter().map(|c| MCol {
        name: c.name.clone(),
        data: match &c.data { MData::F64(_) => MData::F64(vec![]), MData::F32(_) => MData::F32(vec![]), MData::I64(_) => MData::I64(vec![]),
                              MData::Bool(_) => MData::Bool(vec![]), MData::Str(_) => MData::Str(vec![]) },
        mask: c.mask.as_ref().map(|_| vec![]),
    }).collect();
    MTable { len: 0, cols }
}

/// `product_parameter_tables(tables, profile)`: the ordered `result` dict (a repeated key keeps its first position
/// and takes the last table, as in a Python dict).
pub fn product_parameter_tables(tables: &[(String, MTable)], profile: &str) -> Result<Vec<(String, MTable)>, String> {
    let mut result: Vec<(String, MTable)> = Vec::new();
    let mut put = |k: String, t: MTable| match result.iter_mut().find(|(n, _)| *n == k) { Some(e) => e.1 = t, None => result.push((k, t)) };
    for (name, table) in tables {
        if let Some((ext_name, component)) = component_extension(name)? {
            let method = ["NP", "PM", "PEK", "BEST"].into_iter().find(|p| name.starts_with(p)).unwrap();
            if profile == "compact" && (method == "PM" || (component == 2 && table.len == 0)) { continue; }
            let identifiers: Vec<&str> = IDENTIFIERS.into_iter().filter(|i| table.cols.iter().any(|c| c.name == *i)).collect();
            let columns: Vec<&str> = table.cols.iter().map(|c| c.name.as_str()).filter(|n| !identifiers.contains(n)).collect();
            let capacity = 999 - identifiers.len();
            let mut offset = 0;
            while offset < columns.len().max(1) {
                let mut measurements: Vec<&str> = columns[offset.min(columns.len())..(offset + capacity).min(columns.len())].to_vec();
                if profile == "compact" { measurements.retain(|c| compact_measurement(c)); }
                let picked: Vec<&str> = identifiers.iter().copied().chain(measurements.iter().copied()).collect();
                let subset = if picked.is_empty() { zero_rows(table) } else {
                    let cols = picked.iter().map(|p| {
                        let c = table.cols.iter().find(|c| c.name == *p).unwrap();
                        let new = if measurements.contains(p) { component_column(p, component) } else { c.name.clone() };
                        MCol { name: new, data: c.data.clone(), mask: c.mask.clone() }
                    }).collect::<Vec<_>>();
                    MTable { len: cols.first().map_or(0, col_len), cols }
                };
                let stem = rsplit2(&ext_name);
                put(compact_extension_name(stem, (offset / capacity + 1) as i64, component), subset);
                offset += capacity;
            }
            continue;
        } else if profile == "compact" && !matches!(name.as_str(), "PT_MAP" | "RSP" | "COEFFS") {
            continue;
        }
        put(name.clone(), table.clone());
    }
    Ok(result)
}

/// Python `name.rsplit('_', 2)[0]`.
fn rsplit2(s: &str) -> &str {
    let mut end = s.len();
    for _ in 0..2 { match s[..end].rfind('_') { Some(i) => end = i, None => break } }
    &s[..end]
}

/// Select rows `idx` of a column (mask kept).
fn take(c: &MCol, idx: &[usize], name: &str) -> MCol {
    let data = match &c.data {
        MData::F64(v) => MData::F64(idx.iter().map(|&i| v[i]).collect()), MData::F32(v) => MData::F32(idx.iter().map(|&i| v[i]).collect()),
        MData::I64(v) => MData::I64(idx.iter().map(|&i| v[i]).collect()), MData::Bool(v) => MData::Bool(idx.iter().map(|&i| v[i]).collect()),
        MData::Str(v) => MData::Str(idx.iter().map(|&i| v[i].clone()).collect()),
    };
    MCol { name: name.to_string(), data, mask: c.mask.as_ref().map(|m| idx.iter().map(|&i| m[i]).collect()) }
}

/// `combined_secondary_best(direct, forced, pointing)`: append the forced-only fibres (forced_status 2 or 3 and no
/// accepted secondary) to the direct secondary BEST table with astropy `vstack` (outer join). Integer, bool and
/// text columns of `direct` absent from the forced rows are filled with -1 / False / ''; float columns are masked
/// by the join. Masked forced_status/second columns are refused.
pub fn combined_secondary_best(direct: Option<&MTable>, forced: &MTable, pointing: &MTable) -> Result<Option<MTable>, String> {
    let get = |t: &MTable, n: &str| -> Result<MCol, String> { t.cols.iter().find(|c| c.name == n).cloned().ok_or(format!("KeyError: '{n}'")) };
    let status = get(forced, "forced_status")?;
    let second = get(pointing, "second")?;
    if status.mask.is_some() || second.mask.is_some() { return Err("Unsupported: masked forced_status/second".into()); }
    let st: Vec<bool> = match &status.data {
        MData::I64(v) => v.iter().map(|&x| x == 2 || x == 3).collect(),
        MData::F64(v) => v.iter().map(|&x| x == 2.0 || x == 3.0).collect(),
        MData::F32(v) => v.iter().map(|&x| x == 2.0 || x == 3.0).collect(),
        MData::Bool(v) => v.iter().map(|_| false).collect(),
        MData::Str(_) => return Err("Unsupported: text forced_status".into()),
    };
    let sec: Vec<bool> = match &second.data {
        MData::Bool(v) => v.clone(), MData::I64(v) => v.iter().map(|&x| x != 0).collect(),
        MData::F64(v) => v.iter().map(|&x| x != 0.0).collect(), MData::F32(v) => v.iter().map(|&x| x != 0.0).collect(),
        MData::Str(_) => return Err("Unsupported: text second column".into()),
    };
    if st.len() != sec.len() { return Err("ValueError: operands could not be broadcast together".into()); }
    let indices: Vec<usize> = (0..st.len()).filter(|&i| st[i] && !sec[i]).collect();
    if indices.is_empty() { return Ok(direct.cloned()); }
    let mut cols: Vec<MCol> = vec![take(&get(pointing, "id")?, &indices, "id"),
                                   MCol { name: "id_fib".into(), data: MData::I64(indices.iter().map(|&i| i as i64).collect()), mask: None }];
    let mut put = |c: MCol| match cols.iter_mut().find(|x| x.name == c.name) { Some(x) => *x = c, None => cols.push(c) };
    if let Ok(f) = get(pointing, "fiberid") { put(take(&f, &indices, "fiberid")); }
    for c in &forced.cols {
        let name = c.name.as_str();
        if !name.starts_with("flux_") || !name.ends_with("_forced") { continue; }
        let line = name.strip_prefix("flux_").unwrap();
        let line = line.strip_suffix("_forced").unwrap_or(line);
        for field in ["flux", "e_flux", "vel", "disp"] {
            let source = if matches!(field, "flux" | "e_flux") { format!("{field}_{line}_forced") } else { format!("forced_{field}") };
            put(take(&get(forced, &source)?, &indices, &format!("{field}_{line}_best")));
        }
    }
    let n = indices.len();
    let Some(direct) = direct else { return Ok(Some(MTable { len: n, cols })) };
    for c in &direct.cols {
        if cols.iter().any(|x| x.name == c.name) { continue; }
        let data = match &c.data {
            MData::I64(_) => MData::I64(vec![-1; n]), MData::Bool(_) => MData::Bool(vec![false; n]),
            MData::Str(_) => MData::Str(vec![String::new(); n]), _ => continue,
        };
        cols.push(MCol { name: c.name.clone(), data, mask: None });
    }
    let rows = MTable { len: n, cols };
    crate::table_accumulator::vstack_outer(&[direct.clone(), rows]).map(Some)
}

use crate::pyfits::{Card, Image, Pixels};

/// astropy `Header._strip()` (structural keywords removed before a header is reused).
pub fn astropy_strip(h: &Header) -> Header {
    let int = |k: &str| match h.get(k) { Some(Value::Int(v)) | Some(Value::NpInt(v)) => *v, _ => 0 };
    let (naxis, tfields) = (int("NAXIS"), int("TFIELDS"));
    let mut drop: Vec<String> = (1..=naxis).map(|i| format!("NAXIS{i}")).collect();
    for name in ["TFORM", "TSCAL", "TZERO", "TNULL", "TTYPE", "TUNIT", "TDISP", "TDIM", "THEAP", "TBCOL"] {
        for i in 1..=tfields { drop.push(format!("{name}{i}")); }
    }
    for name in ["SIMPLE", "XTENSION", "BITPIX", "NAXIS", "EXTEND", "PCOUNT", "GCOUNT", "GROUPS", "THEAP", "TFIELDS"] { drop.push(name.into()); }
    let mut out = h.clone();
    for k in drop { let _ = out.remove(&k, true); }
    out
}

/// Header of a new `PrimaryHDU(data, header)` / `ImageHDU(data, header, name)` as written inside an HDUList
/// (EXTEND after the last NAXISn for the primary; EXTNAME with 'extension name' appended when missing).
pub(crate) fn new_hdu_header(primary: bool, src: Option<&Header>, img: &Image, name: Option<&str>) -> Result<Header, String> {
    let fe = |e: FitsError| format!("{e:?}");
    let mut cards = vec![
        if primary { Card::new("SIMPLE", Value::Bool(true), "conforms to FITS standard") } else { Card::new("XTENSION", Value::Str("IMAGE".into()), "Image extension") },
        Card::new("BITPIX", Value::Int(img.pixels.bitpix()), "array data type"),
        Card::new("NAXIS", Value::Int(img.shape.len() as i64), "number of array dimensions"),
    ];
    for (i, n) in img.shape.iter().rev().enumerate() { cards.push(Card::new(&format!("NAXIS{}", i + 1), Value::Int(*n as i64), "")); }
    if primary { cards.push(Card::new("EXTEND", Value::Bool(true), "")); }
    else { cards.push(Card::new("PCOUNT", Value::Int(0), "number of parameters")); cards.push(Card::new("GCOUNT", Value::Int(1), "number of groups")); }
    let mut h = Header { cards };
    if let Some(s) = src { h.cards.extend(astropy_strip(s).cards); }
    if ["BSCALE", "BZERO", "BLANK"].iter().any(|k| h.contains(k)) { return Err("Unsupported: scaled image header".into()); }
    if let Some(n) = name {
        if h.contains("EXTNAME") { h.setitem("EXTNAME", Value::Str(n.into())).map_err(fe)?; }
        else { h.set("EXTNAME", Some(Value::Str(n.into())), Some("extension name"), None, None).map_err(fe)?; }
    }
    Ok(h)
}

/// Big-endian data bytes of an image.
pub fn image_bytes(img: &Image) -> Vec<u8> {
    match &img.pixels {
        Pixels::U8(v) => v.clone(),
        Pixels::I16(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
        Pixels::I32(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
        Pixels::I64(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
        Pixels::F32(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
        Pixels::F64(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
    }
}

/// `MODEL_COMPONENT_NAMES`.
fn model_component_name(n: &str) -> &str {
    match n {
        "gas_model_NP" => "gas_model_NP_C01", "gas_model_PM" => "gas_model_PM_C01", "gas_model_PEK" => "gas_model_PEK_C01",
        "gas_model_best" => "gas_model_best_C01", "gas_model_second" => "gas_model_best_C02", "gas_model_forced" => "gas_model_forced_C02",
        "gas_model_best_seq" => "gas_model_best_seq_C01", "gas_model_second_seq" => "gas_model_best_seq_C02",
        "mod_primary_best" => "mod_primary_best_C01", other => other,
    }
}

/// `model_product_hdus(data, header, error, mask, profile, secondary_accepted=...)` -> the PRIMARY, ERROR and MASK
/// HDUs (header, unpadded data bytes) as `HDUList.writeto` serializes them. `data` has planes on its first axis;
/// `mask` is the boolean mask with `error`'s shape. NAMEi values must be strings.
pub fn model_product_hdus(data: &Image, header: &Header, error: &Image, mask: &[bool], profile: &str,
                          secondary_accepted: bool) -> Result<Vec<(Header, Vec<u8>)>, String> {
    let fe = |e: FitsError| format!("{e:?}");
    let mut header = header.clone();
    stamp_product(&mut header, profile).map_err(fe)?;
    let nplanes = data.shape[0];
    let mut names: Vec<(String, usize)> = Vec::new();
    for i in 0..nplanes {
        match header.get(&format!("NAME{i}")) {
            None => {}
            Some(Value::Str(s)) => { let s = s.trim_end(); match names.iter_mut().find(|(n, _)| n == s) { Some(e) => e.1 = i, None => names.push((s.to_string(), i)) } }
            Some(_) => return Err(format!("Unsupported: non-string NAME{i}")),
        }
    }
    let idx = |n: &str| names.iter().find(|(m, _)| m == n).map(|e| e.1);
    let (planes, data): (Vec<(usize, String)>, Image) = if profile == "compact" {
        let required = ["org_spec", "model_spec", "gas_model_best"];
        if required.iter().any(|n| idx(n).is_none()) {
            return Err("ValueError: Compact MODEL needs observed, stellar, and primary BEST planes".into());
        }
        let mut selected: Vec<&str> = if secondary_accepted { vec!["org_spec", "model_spec", "gas_model_best", "gas_model_second"] } else { required.to_vec() };
        selected.push("gas_model_forced");
        let planes: Vec<(usize, String)> = selected.iter().filter_map(|n| idx(n).map(|i| (i, n.to_string()))).collect();
        let per: usize = data.shape[1..].iter().product();
        let pick = |i: usize| i * per..(i + 1) * per;
        let pixels = match &data.pixels {
            Pixels::F32(v) => Pixels::F32(planes.iter().flat_map(|p| v[pick(p.0)].to_vec()).collect()),
            Pixels::F64(v) => Pixels::F64(planes.iter().flat_map(|p| v[pick(p.0)].to_vec()).collect()),
            _ => return Err("Unsupported: non-float MODEL data".into()),
        };
        let mut shape = data.shape.clone(); shape[0] = planes.len();
        (planes, Image { shape, pixels })
    } else {
        (names.iter().map(|(n, i)| (*i, n.clone())).collect(), data.clone())
    };
    // for key in list(header): del header[key] for NAME<d>/CONTENT<d> (all copies; a repeated keyword -> KeyError)
    let keys: Vec<String> = header.cards.iter().map(|c| c.keyword.clone()).collect();
    for key in keys {
        let digits = key.strip_prefix("NAME").or_else(|| key.strip_prefix("CONTENT"));
        if digits.is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())) {
            if !header.contains(&key) { return Err(format!("KeyError: \"Keyword '{key}' not found.\"")); }
            while header.contains(&key) { header.remove(&key, false).map_err(fe)?; }
        }
    }
    for (out_i, (in_i, name)) in planes.iter().enumerate() {
        let index = if profile == "compact" { out_i } else { *in_i };
        let serialized = model_component_name(name);
        header.setitem(&format!("NAME{index}"), Value::Str(serialized.into())).map_err(fe)?;
        let content = match name.as_str() { "org_spec" => "observed", "model_spec" => "stellar", _ => serialized };
        header.set(&format!("CONTENT{index}"), Some(Value::Str(content.into())), Some("Contents of this MODEL plane"), None, None).map_err(fe)?;
    }
    let mut eh = new_hdu_header(false, None, error, Some("ERROR"))?;
    if let Some(b) = header.get("BUNIT").cloned() { eh.setitem("BUNIT", b).map_err(fe)?; }
    eh.setitem("CONTENT", Value::Str("observed_1sigma_error".into())).map_err(fe)?;
    let mask_img = Image { shape: error.shape.clone(), pixels: Pixels::U8(mask.iter().map(|&b| b as u8).collect()) };
    let mut mh = new_hdu_header(false, None, &mask_img, Some("MASK"))?;
    mh.setitem("CONTENT", Value::Str("effective_bad_pixel_mask".into())).map_err(fe)?;
    let ph = new_hdu_header(true, Some(&header), &data, None)?;
    Ok(vec![(ph, image_bytes(&data)), (eh, image_bytes(error)), (mh, image_bytes(&mask_img))])
}

/// Table keywords in astropy's `KEYWORD_NAMES` order (TBCOL never applies to binary tables).
const TABLE_KEYWORDS: [&str; 15] = ["TTYPE", "TFORM", "TUNIT", "TNULL", "TSCAL", "TZERO", "TDISP", "TBCOL", "TDIM", "TCTYP", "TCUNI",
                                    "TCRPX", "TCRVL", "TCDLT", "TRPOS"];

/// One binary-table column: keyword values (by base keyword), byte offset and width within a row, logical flag.
#[derive(Clone)]
pub(crate) struct TCol { pub(crate) name: String, pub(crate) values: Vec<(String, Value)>, offset: usize, width: usize, logical: bool, pub(crate) cast32: bool }

impl TCol {
    /// A column read from row bytes at `offset` (used for columns appended to a table's rows).
    pub(crate) fn appended(name: &str, tform: &str, offset: usize, width: usize, logical: bool) -> TCol {
        TCol { name: name.to_string(), values: vec![("TTYPE".into(), Value::Str(name.into())), ("TFORM".into(), Value::Str(tform.into()))],
               offset, width, logical, cast32: false }
    }
    pub(crate) fn offset(&self) -> usize { self.offset }
    pub(crate) fn width(&self) -> usize { self.width }
    pub(crate) fn tform(&self) -> String {
        match self.values.iter().find(|(k, _)| k == "TFORM") { Some((_, Value::Str(s))) => s.trim().to_uppercase(), _ => String::new() }
    }
}

pub(crate) fn table_columns(h: &Header) -> Result<(usize, usize, Vec<TCol>), String> {
    let int = |k: &str| match h.get(k) { Some(Value::Int(v)) | Some(Value::NpInt(v)) => Ok(*v), _ => Err(format!("Unsupported: table without {k}")) };
    let (row, nrows, nf) = (int("NAXIS1")? as usize, int("NAXIS2")? as usize, int("TFIELDS")?);
    if int("PCOUNT").unwrap_or(0) != 0 { return Err("Unsupported: table heap".into()); }
    let mut cols = Vec::new();
    let mut off = 0;
    for j in 1..=nf {
        let mut values = Vec::new();
        for k in TABLE_KEYWORDS { if let Some(v) = h.get(&format!("{k}{j}")) { values.push((k.to_string(), v.clone())); } }
        let name = match values.iter().find(|(k, _)| k == "TTYPE") { Some((_, Value::Str(s))) => s.trim_end().to_string(), _ => return Err(format!("Unsupported: column {j} without TTYPE")) };
        let tform = match values.iter().find(|(k, _)| k == "TFORM") { Some((_, Value::Str(s))) => s.trim().to_uppercase(), _ => return Err(format!("Unsupported: column {j} without TFORM")) };
        let split = tform.find(|c: char| !c.is_ascii_digit()).ok_or("Unsupported: TFORM")?;
        let repeat: usize = if split == 0 { 1 } else { tform[..split].parse().map_err(|_| "Unsupported: TFORM")? };
        let code = tform[split..].chars().next().unwrap();
        // astropy's signed-byte convention (int8 stored as TFORM B with TZERO = -128, no TSCAL) passes through: the
        // rebuilt tables copy the raw bytes and keywords. Any other scaling is refused.
        let scal = values.iter().find(|(k, _)| k == "TSCAL").map(|(_, v)| v.clone());
        let zero = values.iter().find(|(k, _)| k == "TZERO").map(|(_, v)| v.clone());
        let int8 = code == 'B' && scal.is_none() && matches!(zero, Some(Value::Int(-128)) | Some(Value::NpInt(-128)));
        if (scal.is_some() || zero.is_some()) && !int8 { return Err(format!("Unsupported: scaled table column {j}")); }
        let width = match code {
            'L' | 'B' | 'A' => repeat, 'X' => repeat.div_ceil(8), 'I' => 2 * repeat, 'J' | 'E' => 4 * repeat, 'K' | 'D' | 'C' => 8 * repeat, 'M' => 16 * repeat,
            _ => return Err(format!("Unsupported: TFORM {tform}")),
        };
        cols.push(TCol { name, values, offset: off, width, logical: code == 'L', cast32: false });
        off += width;
    }
    if off != row { return Err("Unsupported: table row width mismatch".into()); }
    Ok((row, nrows, cols))
}

/// `BinTableHDU(...)` built from `cols` (with output names) and `header=src.copy()`: header and row bytes.
pub(crate) fn rebuild_table(src: &Header, raw: &[u8], row: usize, rows: &[usize], cols: &[(&TCol, String)], name: Option<&str>) -> Result<(Header, Vec<u8>), String> {
    let fe = |e: FitsError| format!("{e:?}");
    let width: usize = cols.iter().map(|c| if c.0.cast32 { c.0.width / 2 } else { c.0.width }).sum();
    let mut h = Header { cards: vec![
        Card::new("XTENSION", Value::Str("BINTABLE".into()), "binary table extension"),
        Card::new("BITPIX", Value::Int(8), "array data type"),
        Card::new("NAXIS", Value::Int(2), "number of array dimensions"),
        Card::new("NAXIS1", Value::Int(width as i64), "length of dimension 1"),
        Card::new("NAXIS2", Value::Int(rows.len() as i64), "length of dimension 2"),
        Card::new("PCOUNT", Value::Int(0), "number of group parameters"),
        Card::new("GCOUNT", Value::Int(1), "number of groups"),
        Card::new("TFIELDS", Value::Int(cols.len() as i64), "number of table fields"),
    ] };
    h.cards.extend(astropy_strip(src).cards);
    // _clear_table_keywords: any remaining T<label><n> table-definition keyword
    let stale: Vec<String> = h.cards.iter().map(|c| c.keyword.clone()).filter(|k| {
        let label_end = k.find(|c: char| c.is_ascii_digit()).unwrap_or(k.len());
        let (label, num) = k.split_at(label_end);
        label.starts_with('T') && label.chars().all(|c| c.is_ascii_uppercase()) && TABLE_KEYWORDS.contains(&label)
            && num.starts_with(|c: char| ('1'..='9').contains(&c)) && num.chars().all(|c| c.is_ascii_digit() || c == ' ')
    }).collect();
    for k in stale { while h.contains(&k) { h.remove(&k, false).map_err(fe)?; } }
    for (j, (c, out_name)) in cols.iter().enumerate() {
        for (k, v) in &c.values {
            let v = if k == "TTYPE" { Value::Str(out_name.clone()) } else { v.clone() };
            h.setitem(&format!("{k}{}", j + 1), v).map_err(fe)?;
        }
    }
    if let Some(n) = name {
        let n = n.to_uppercase();
        if h.contains("EXTNAME") { h.setitem("EXTNAME", Value::Str(n)).map_err(fe)?; }
        else { h.set("EXTNAME", Some(Value::Str(n)), Some("extension name"), None, None).map_err(fe)?; }
    }
    let mut data = Vec::with_capacity(width * rows.len());
    for &r in rows {
        for (c, _) in cols {
            let cell = &raw[r * row + c.offset..r * row + c.offset + c.width];
            if c.logical { data.extend(cell.iter().map(|&b| if b == b'T' { b'T' } else { b'F' })); }
            else if c.cast32 { for v in cell.chunks_exact(8) { data.extend((f64::from_be_bytes(v.try_into().unwrap()) as f32).to_be_bytes()); } }
            else { data.extend_from_slice(cell); }
        }
    }
    Ok((h, data))
}

/// `dap_product_hdus(hdus, profile)` for HDUs as stored in a FITS file (header, raw data): the primary gets
/// PRODVER/OUTPROF; emission-line tables are rebuilt with component-tagged names (compact: PM and empty
/// secondary tables dropped, measurement columns only, MW from MWRESULT); compact AVG_PARAM_STATS keeps the
/// compact rows; other HDUs pass through (compact: only the kept extensions). Scaled or heap table columns are
/// refused. Python also stamps the caller's primary header in place.
pub fn dap_product_hdus(hdus: &[(Header, Vec<u8>)], profile: &str) -> Result<Vec<(Header, Vec<u8>)>, String> {
    let fe = |e: FitsError| format!("{e:?}");
    let mut primary = hdus[0].0.clone();
    stamp_product(&mut primary, profile).map_err(fe)?;
    let mut result = vec![(primary.clone(), hdus[0].1.clone())];
    let keep = ["PT", "RSP", "COEFFS", "INFO", "GAIA_FIBER", "GAIA_PT", "GAIA_STARS", "NVALID", "BADPIX", "FORCED_SEC"];
    for (h, raw) in &hdus[1..] {
        let hname = match h.get("EXTNAME") { Some(Value::Str(s)) => s.trim_end().to_string(), Some(Value::Int(v)) => v.to_string(), _ => String::new() };
        if let Some((name, component)) = component_extension(&hname)? {
            let (row, nrows, cols) = table_columns(h)?;
            let method = ["NP", "PM", "PEK", "BEST"].into_iter().find(|p| hname.starts_with(p)).unwrap();
            if profile == "compact" && (method == "PM" || (component == 2 && nrows == 0)) { continue; }
            let picked: Vec<(&TCol, String)> = cols.iter().filter(|c| profile == "full" || compact_measurement(&c.name))
                .map(|c| (c, component_column(&c.name, component))).collect();
            let (mut th, td) = rebuild_table(h, raw, row, &(0..nrows).collect::<Vec<_>>(), &picked, Some(&name))?;
            if let Some(mw) = primary.get("MWRESULT") {
                let v = match mw { Value::Int(v) | Value::NpInt(v) => *v, Value::Bool(b) => *b as i64,
                                   Value::Float(f) | Value::NpFloat(f) if f.is_finite() => f.trunc() as i64,
                                   Value::Str(s) => s.trim().parse::<i64>().map_err(|_| format!("ValueError: invalid literal for int() with base 10: '{s}'"))?,
                                   _ => return Err("Unsupported: MWRESULT value".into()) };
                th.setitem("MW", Value::Bool(v == component)).map_err(fe)?;
            }
            result.push((th, td));
        } else if profile == "compact" && hname == "AVG_PARAM_STATS" {
            let (row, nrows, cols) = table_columns(h)?;
            let text = |n: &str| -> Result<Vec<String>, String> {
                let c = cols.iter().find(|c| c.name == n).ok_or(format!("KeyError: \"Key '{n}' does not exist.\""))?;
                (0..nrows).map(|r| {
                    let b = &raw[r * row + c.offset..r * row + c.offset + c.width];
                    let end = b.iter().rposition(|&x| x != 0).map_or(0, |p| p + 1);
                    std::str::from_utf8(&b[..end]).map(str::to_string).map_err(|_| "Unsupported: non-ASCII text".to_string())
                }).collect()
            };
            let keep_rows = crate::recipe_ports::compact_average_rows(&text("source")?, &text("parameter")?);
            let rows: Vec<usize> = (0..nrows).filter(|&r| keep_rows[r]).collect();
            let all: Vec<(&TCol, String)> = cols.iter().map(|c| (c, c.name.clone())).collect();
            result.push(rebuild_table(h, raw, row, &rows, &all, None)?);
        } else if profile == "full" || keep.contains(&hname.as_str()) {
            result.push((h.clone(), raw.clone()));
        }
    }
    Ok(result)
}
