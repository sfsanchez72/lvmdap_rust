//! Exact translation of `lvmdap.cube_io.write_dap_parameter_cubes` (LVM-DAP 2.1.6, 8d55494, `lvmdap/cube_io.py:571-760`),
//! with the narrow WCSLIB `WCS(header).celestial.to_header(relax=True)` it needs.
//!
//! The file is assembled in memory in the reference HDU order (primary, parameter cubes, PLANE_INDEX, CATEGORIES,
//! SPAXEL_INDEX, NGOODPIX, AVG_PARAM_STATS, AVG_EL_FIT_QA, INFO, GAIA_*, step-3 tables) and written once:
//! uncompressed, or for a `.gz` destination as a gzip container. The bytes of Python's `.gz` are not reproducible
//! (gzip records the random temporary file name), so the decompressed FITS stream is the compared product.
//!
//! `WCS(original).celestial.to_header(relax=True)` is emulated from rules probed on astropy 7.2 (src/wcslib_cel.rs):
//! cards WCSAXES, CRPIX, PCi_j (elements differing from identity; CD written as PC with CDELT 1; CROTA converted),
//! CDELT, CUNIT, CTYPE (comment from the WCSLIB axis and projection names, cut to 47 characters), CRVAL, PVi_m of the
//! latitude axis, LONPOLE, LATPOLE (after `celset`; fits-well for non-zenithal projections), MJDREF, RADESYS
//! [EQUINOX] for RA/ELON/HLON axes, SPECSYS; values `%.14G`.
//!
//! Refused (`Unsupported`): CUNIT other than deg, RADESYS other than ICRS/FK4/FK4-NO-E/FK5, PV on the longitude
//! axis, PS/EPOCH/DATE*/MJD* (other than MJDREF = 0)/RESTFRQ/RESTWAV/VELREF/OBSGEO/WCSNAME, alternate WCS letters,
//! non-finite values, and non-text/non-integer `id`.
use crate::cube_io::{make_parameter_hdu, CategoryRow, PlaneRow};
use crate::fits_table::{bintable_hdu, hdu_bytes, OutCol};
use crate::pyfits::{read_hdus, Card, Header, Image, Pixels, Value};
use crate::strong_priority::{MData, MTable};
use std::path::Path;

/// A table given as astropy would build it: named columns with their dtypes, masks and units.
pub type UTable = Vec<(String, OutCol, Option<String>)>;

fn fe(e: crate::pyfits::FitsError) -> String { format!("{e:?}") }

/// Python `str.strip()` whitespace: Unicode White_Space plus the separators U+001C..U+001F.
fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

/// WCSLIB `wcsutil_double2str` text at 14 significant digits (`%.14G`, with ".0" appended to integral values;
/// exponent forms are kept as `%.14G` writes them, e.g. -5.5555555555556E-05 and 2E-05, both probed).
fn g14_text(v: f64) -> Result<String, String> {
    let t = crate::npcompat::py_format_g(v, 14).to_uppercase();
    if !v.is_finite() {
        return Err(format!("Unsupported: WCS value {v:?} (WCSLIB text not probed)"));
    }
    Ok(if t.contains('.') || t.contains('E') { t } else { format!("{t}.0") })
}

/// A card image as WCSLIB writes it and astropy keeps it (value field 20 characters, strings left-justified
/// without padding inside the quotes).
fn wcs_card(key: &str, value: &str, string: bool, comment: &str) -> Result<Card, String> {
    let v = if string { format!("{:<20}", format!("'{value}'")) } else { format!("{value:>20}") };
    let img = format!("{key:<8}= {v} / {comment}");
    Card::parse(&format!("{img:<80}")).map_err(fe)
}

/// `WCS(header).celestial.to_header(relax=True)`: WCSLIB `wcshdo` cards for the celestial sub-WCS of
/// `wcslib_cel::celestial_sub` (rules probed on astropy 7.2, see the module doc and port/discrepancies.md).
pub fn celestial_to_header(h: &Header) -> Result<Header, String> {
    if let Some(k) = regex_like(h) {
        return Err(format!("Unsupported: WCS keyword {k} (WCSLIB header generation not ported for it)"));
    }
    let axes = crate::wcslib_cel::celestial_axes(h, 3)?.ok_or("Unsupported: header without a celestial WCS")?;
    let sub = crate::wcslib_cel::celestial_sub(h, axes)?;
    for (n, u) in sub.cunit.iter().enumerate() {
        if let Some(u) = u { if u != "deg" { return Err(format!("Unsupported: CUNIT{} = {u:?}", sub.ax[n])); } }
    }
    let lat = if sub.lng_first { 1 } else { 0 };
    let (lng_head, code) = sub.head_code(1 - lat);
    let (lonpole, latpole) = crate::wcslib_cel::poles(&sub)?;
    let mut cards = vec![wcs_card("WCSAXES", "2", false, "Number of coordinate axes")?];
    for n in 0..2 { cards.push(wcs_card(&format!("CRPIX{}", n + 1), &g14_text(sub.crpix[n])?, false, "Pixel coordinate of reference point")?); }
    for i in 0..2 {
        for j in 0..2 {
            let v = sub.pc[i][j];
            if v != if i == j { 1.0 } else { 0.0 } {
                cards.push(wcs_card(&format!("PC{}_{}", i + 1, j + 1), &g14_text(v)?, false, "Coordinate transformation matrix element")?);
            }
        }
    }
    for n in 0..2 { cards.push(wcs_card(&format!("CDELT{}", n + 1), &g14_text(sub.cdelt[n])?, false, "[deg] Coordinate increment at reference point")?); }
    for n in 0..2 { cards.push(wcs_card(&format!("CUNIT{}", n + 1), "deg", true, "Units of coordinate increment and value")?); }
    for n in 0..2 {
        let (head, c) = sub.head_code(n);
        let comment = crate::wcslib_cel::ctype_comment(&head, n == lat, &c)?;
        cards.push(wcs_card(&format!("CTYPE{}", n + 1), &sub.ctype[n], true, &comment)?);
    }
    for n in 0..2 { cards.push(wcs_card(&format!("CRVAL{}", n + 1), &g14_text(sub.crval[n])?, false, "[deg] Coordinate value at reference point")?); }
    for &(n, m, v) in &sub.pv {
        if n != lat + 1 {
            return Err(format!("Unsupported: PV{n}_{m} on the longitude axis (wcshdo text not probed)"));
        }
        cards.push(wcs_card(&format!("PV{n}_{m}"), &g14_text(v)?, false, &format!("{code} projection parameter"))?);
    }
    cards.push(wcs_card("LONPOLE", &g14_text(lonpole)?, false, "[deg] Native longitude of celestial pole")?);
    cards.push(wcs_card("LATPOLE", &g14_text(latpole)?, false, "[deg] Native latitude of celestial pole")?);
    let num = |k: &str| -> Result<Option<f64>, String> {
        match h.get(k) {
            None | Some(Value::Undefined) => Ok(None),
            Some(Value::Int(v) | Value::NpInt(v)) => Ok(Some(*v as f64)),
            Some(Value::Float(v) | Value::NpFloat(v)) => Ok(Some(*v)),
            Some(_) => Err(format!("Unsupported: non-numeric {k}")),
        }
    };
    let txt = |k: &str| match h.get(k) { Some(Value::Str(v)) => Some(v.trim_end_matches(' ').to_string()), _ => None };
    // CRDERi then CSYERi of the kept axes, renumbered
    for (key, comment) in [("CRDER", "[deg] Random error in coordinate"), ("CSYER", "[deg] Systematic error in coordinate")] {
        for n in 0..2 {
            if let Some(v) = num(&format!("{key}{}", sub.ax[n]))? {
                cards.push(wcs_card(&format!("{key}{}", n + 1), &g14_text(v)?, false, comment)?);
            }
        }
    }
    if let Some(t) = txt("TIMESYS") { cards.push(wcs_card("TIMESYS", &t, true, "Time scale")?); }
    cards.push(wcs_card("MJDREF", "0.0", false, "[d] MJD of fiducial time")?);
    // datfix: the missing one of DATE-OBS / MJD-OBS is derived from the other; both given are written as given
    let (date_obs, mjd_obs) = match (txt("DATE-OBS"), num("MJD-OBS")?) {
        (Some(d), Some(m)) => (Some(d), Some(m)),
        (Some(d), None) => { let m = crate::wcslib_cel::date_to_mjd(&d)?; (Some(d), Some(m)) }
        (None, Some(m)) => (Some(crate::wcslib_cel::mjd_to_date(m)), Some(m)),
        (None, None) => (None, None),
    };
    if let Some(d) = date_obs { cards.push(wcs_card("DATE-OBS", &d, true, "ISO-8601 time of observation")?); }
    if let Some(m) = mjd_obs { cards.push(wcs_card("MJD-OBS", &g14_text(m)?, false, "[d] MJD of observation")?); }
    // RADESYS: equatorial, ecliptic and helioecliptic axes; FK4/FK5 carry EQUINOX (default 1950/2000); without
    // RADESYS, EQUINOX < 1984 means FK4, else FK5; neither means ICRS
    let (radesys, equinox) = if ["RA", "ELON", "HLON"].contains(&lng_head.as_str()) {
        match (sub.radesys.as_deref(), sub.equinox) {
            (Some("ICRS"), _) => (Some("ICRS".to_string()), None),
            (Some("FK5"), e) => (Some("FK5".to_string()), Some(e.unwrap_or(2000.0))),
            (Some(r @ ("FK4" | "FK4-NO-E")), e) => (Some(r.to_string()), Some(e.unwrap_or(1950.0))),
            (Some(r), _) => return Err(format!("Unsupported: RADESYS = {r:?}")),
            (None, Some(e)) => (Some(if e < 1984.0 { "FK4" } else { "FK5" }.to_string()), Some(e)),
            (None, None) => (Some("ICRS".to_string()), None),
        }
    } else {
        if sub.radesys.is_some() || sub.equinox.is_some() {
            return Err(format!("Unsupported: RADESYS/EQUINOX with {lng_head} axes (wcshdo rule not probed)"));
        }
        (None, None)
    };
    if let Some(r) = radesys { cards.push(wcs_card("RADESYS", &r, true, "Equatorial coordinate system")?); }
    if let Some(e) = equinox { cards.push(wcs_card("EQUINOX", &g14_text(e)?, false, "[yr] Equinox of equatorial coordinates")?); }
    let sp = match h.get("SPECSYS") { Some(Value::Str(v)) => Some(v.trim_end_matches(' ').to_string()), _ => None };
    if let Some(sp) = sp { cards.push(wcs_card("SPECSYS", &sp, true, "Reference frame of spectral coordinates")?); }
    Ok(Header { cards })
}

/// `WCS(header=h, naxis=2).to_header()`: WCSLIB reads only the keywords of axes 1 and 2 (`naxis=2`); with the
/// celestial axes there it is the celestial sub-WCS of `celestial_to_header` (`relax` changes nothing for these
/// cards, probed). Other axis layouts are refused.
pub fn wcs_naxis2_to_header(h: &Header) -> Result<Header, String> {
    let axis_of = |k: &str| -> Vec<usize> {
        let strip = |p: &str| k.strip_prefix(p).filter(|r| !r.is_empty());
        for p in ["CTYPE", "CUNIT", "CRVAL", "CRPIX", "CDELT", "CROTA", "CRDER", "CSYER", "CNAME"] {
            if let Some(r) = strip(p) { if let Ok(i) = r.parse::<usize>() { return vec![i]; } }
        }
        for p in ["PC", "CD", "PV", "PS"] {
            if let Some(r) = strip(p) {
                if let Some((a, b)) = r.split_once('_') {
                    if let (Ok(i), Ok(j)) = (a.parse::<usize>(), b.parse::<usize>()) {
                        return if p == "PC" || p == "CD" { vec![i, j] } else { vec![i] };
                    }
                }
            }
        }
        vec![]
    };
    let mut f = Header { cards: h.cards.iter().filter(|c| {
        let k = c.keyword.as_str();
        k != "WCSAXES" && axis_of(k).iter().all(|&i| i <= 2)
    }).cloned().collect() };
    f.cards.retain(|c| c.keyword != "NAXIS" && !c.keyword.starts_with("NAXIS"));
    match crate::wcslib_cel::celestial_axes(&f, 2)? {
        Some((1, 2)) | Some((2, 1)) => celestial_to_header(&f),
        _ => Err("Unsupported: WCS(naxis=2) without celestial axes 1 and 2".into()),
    }
}

/// The first header keyword WCSLIB would interpret beyond the supported subset.
fn regex_like(h: &Header) -> Option<String> {
    const PREFIX: [&str; 30] = ["PS", "EPOCH", "BEPOCH", "DATE", "MJD", "RESTFR", "RESTWAV", "VELREF", "OBSGEO", "WCSNAME",
                                "CNAME", "TIMEUNIT", "TREFPOS", "TREFDIR", "PLEPHEM", "TIMEOFFS", "XPOSURE", "TELAPSE",
                                "TSTART", "TSTOP", "VELANGL", "SSYSOBS", "SSYSSRC", "ZSOURCE", "VELOSYS", "TIMSYER",
                                "TIMRDER", "TIMEDEL", "TIMEPIXR", "JEPOCH"];
    for c in &h.cards {
        let k = c.keyword.as_str();
        // DATE-OBS / MJD-OBS go through datfix (probed); other DATE*/MJD* keys stay refused
        if k == "DATE-OBS" || k == "MJD-OBS" { continue; }
        // MJDREF = 0 is WCSLIB's default (written back as MJDREF = 0.0); other values become DATEREF/MJDREFI/MJDREFF
        if k == "MJDREF" && matches!(c.value, Value::Float(v) | Value::NpFloat(v) if v == 0.0) { continue; }
        if k == "MJDREF" && matches!(c.value, Value::Int(0) | Value::NpInt(0)) { continue; }
        for p in PREFIX {
            if let Some(rest) = k.strip_prefix(p) {
                let wcs = match p {
                    "PS" => rest.chars().next().is_some_and(|ch| ch.is_ascii_digit()),
                    _ => true,
                };
                if wcs { return Some(k.to_string()); }
            }
        }
        // alternate WCS letters (e.g. CTYPE1A) and a third celestial-looking axis
        if (k.starts_with("CTYPE") || k.starts_with("CRVAL") || k.starts_with("CRPIX")) && k.ends_with(|ch: char| ch.is_ascii_uppercase()) {
            return Some(k.to_string());
        }
    }
    None
}

/// astropy `table_to_hdu` keys never copied from `Table.meta` (REMOVE_KEYWORDS); column keywords are refused.
const REMOVE_KEYWORDS: [&str; 9] = ["XTENSION", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "PCOUNT", "GCOUNT", "TFIELDS", "THEAP"];

/// `fits.BinTableHDU(table, name)` with column units (TUNITn after TFORMn) and `table.meta` scalar cards.
/// Probed placement (astropy 7.2): the meta cards follow TFIELDS in meta order; a meta EXTNAME keeps its place, takes
/// the new name and has no comment; otherwise EXTNAME ('extension name') follows the meta cards.
pub fn bintable_with_units(t: &UTable, name: &str, meta: &[(String, Value)]) -> Result<(Header, Vec<u8>), String> {
    for (k, _) in meta {
        let u = k.to_uppercase();
        let col = ["TTYPE", "TFORM", "TUNIT", "TNULL", "TSCAL", "TZERO", "TDISP", "TBCOL", "TDIM"].iter()
            .any(|p| u.strip_prefix(p).is_some_and(|r| !r.is_empty() && r.chars().all(|c| c.is_ascii_digit())));
        if col || u == "COMMENT" || u == "HISTORY" || u == "COMMENTS" {
            return Err(format!("Unsupported: table meta key {k}"));
        }
    }
    let cols: Vec<(String, OutCol)> = t.iter().map(|(n, c, _)| (n.clone(), c.clone())).collect();
    let (mut h, d) = bintable_hdu(&cols, Some(name)).map_err(fe)?;
    let kept: Vec<&(String, Value)> = meta.iter().filter(|(k, _)| !REMOVE_KEYWORDS.contains(&k.to_uppercase().as_str())).collect();
    if !kept.is_empty() {
        let at = h.cards.iter().position(|c| c.keyword == "EXTNAME").expect("EXTNAME");
        let ext = h.cards.remove(at);
        let mut add = Vec::new();
        let mut has_ext = false;
        for (k, v) in &kept {
            if k.to_uppercase() == "EXTNAME" { has_ext = true; add.push(Card::new("EXTNAME", Value::Str(name.to_string()), "")); }
            else { add.push(Card::new(k, v.clone(), "")); }
        }
        if !has_ext { add.push(ext); }
        for (j, c) in add.into_iter().enumerate() { h.cards.insert(at + j, c); }
    }
    let mut cards = Vec::with_capacity(h.cards.len() + t.len());
    for c in h.cards {
        let tform = c.keyword.strip_prefix("TFORM").and_then(|j| j.parse::<usize>().ok());
        cards.push(c);
        if let Some(j) = tform {
            if let Some(u) = &t[j - 1].2 { cards.push(Card::new(&format!("TUNIT{j}"), Value::Str(u.clone()), "")); }
        }
    }
    Ok((Header { cards }, d))
}

fn out_len(c: &OutCol) -> usize { c.len() }

fn subset(c: &OutCol, keep: &[bool]) -> OutCol {
    fn pick<T: Clone>(v: &[T], keep: &[bool]) -> Vec<T> { v.iter().zip(keep).filter(|p| *p.1).map(|p| p.0.clone()).collect() }
    fn pm(m: &Option<Vec<bool>>, keep: &[bool]) -> Option<Vec<bool>> { m.as_ref().map(|m| pick(m, keep)) }
    match c {
        OutCol::Text(v, m) => OutCol::Text(pick(v, keep), pm(m, keep)),
        OutCol::Bool(v, m) => OutCol::Bool(pick(v, keep), pm(m, keep)),
        OutCol::I8(v) => OutCol::I8(pick(v, keep)),
        OutCol::U8(v, m) => OutCol::U8(pick(v, keep), pm(m, keep)),
        OutCol::I16(v, m) => OutCol::I16(pick(v, keep), pm(m, keep)),
        OutCol::I32(v, m) => OutCol::I32(pick(v, keep), pm(m, keep)),
        OutCol::I64(v, m) => OutCol::I64(pick(v, keep), pm(m, keep)),
        OutCol::F32(v, m) => OutCol::F32(pick(v, keep), pm(m, keep)),
        OutCol::F64(v, m) => OutCol::F64(pick(v, keep), pm(m, keep)),
        OutCol::F64Vec(v, w) => {
            let rows: Vec<f64> = v.chunks(*w).zip(keep).filter(|p| *p.1).flat_map(|p| p.0.to_vec()).collect();
            OutCol::F64Vec(rows, *w)
        }
        OutCol::F32Vec(v, w) => {
            let rows: Vec<f32> = v.chunks(*w).zip(keep).filter(|p| *p.1).flat_map(|p| p.0.to_vec()).collect();
            OutCol::F32Vec(rows, *w)
        }
        OutCol::TextW(v, w) => OutCol::TextW(pick(v, keep), *w),
        OutCol::Bytes(v, w) => OutCol::Bytes(pick(v, keep), *w),
    }
}

fn text_col(t: &UTable, name: &str) -> Result<Vec<String>, String> {
    match t.iter().find(|c| c.0 == name).map(|c| &c.1) {
        Some(OutCol::Text(v, _) | OutCol::TextW(v, _)) => Ok(v.clone()),
        Some(_) => Err(format!("Unsupported: non-text {name}")),
        None => Err(format!("KeyError: '{name}'")),
    }
}

/// `int(text)` for a Python string (surrounding whitespace, optional sign, decimal digits, underscores between digits).
fn py_int(text: &str) -> Result<i64, String> {
    let t = text.trim();
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    let ok = !body.is_empty() && body.chars().all(|c| c.is_ascii_digit() || c == '_') && !body.starts_with('_')
        && !body.ends_with('_') && !body.contains("__");
    if !ok {
        return Err(format!("ValueError: invalid literal for int() with base 10: {}", crate::dap_models::py_repr_str(text)));
    }
    t.replace('_', "").parse::<i64>().map_err(|_| "Unsupported: integer beyond i64".to_string())
}

fn header_int(v: &Value) -> Result<i64, String> {
    match v {
        Value::Int(i) | Value::NpInt(i) => Ok(*i),
        Value::Bool(b) => Ok(*b as i64),
        Value::Float(f) | Value::NpFloat(f) if f.is_finite() => Ok(f.trunc() as i64),
        Value::Str(s) => py_int(s),
        _ => Err("Unsupported: int() of a non-finite or undefined MWRESULT".into()),
    }
}

/// The inputs of `write_dap_parameter_cubes` that are not plain options.
pub struct CubeProducts<'a> {
    /// `pt` columns as an astropy Table (id, xpix, ypix, ra, dec and any others).
    pub pt: &'a UTable,
    /// DAP parameter tables in dict order, with `str(column.unit)` for each column that has a unit.
    pub tables: &'a [(String, MTable, Vec<(String, String)>)],
    pub primary_header: Option<&'a Header>,
    /// An HDU appended as is (header, raw data).
    pub info: Option<&'a (Header, Vec<u8>)>,
    pub avg_param_stats: Option<&'a UTable>,
    pub avg_el_fit_qa: Option<&'a UTable>,
    /// `Table.meta` scalar items of `pt`, `avg_param_stats` and `avg_el_fit_qa` (e.g. EXTNAME after `Table.read`).
    pub pt_meta: &'a [(String, Value)],
    pub avg_param_stats_meta: &'a [(String, Value)],
    pub avg_el_fit_qa_meta: &'a [(String, Value)],
    /// (values in C order, n_spaxel rows): a 2-D `bool` array (`n_wave` may be 0).
    pub bad_pixel_mask: Option<(&'a [bool], usize)>,
    pub gaia_hdus: &'a [(Header, Vec<u8>)],
    pub step3_hdus: &'a [(Header, Vec<u8>)],
}

fn pt_ints(pt: &UTable, name: &str) -> Result<Vec<i64>, String> {
    match pt.iter().find(|c| c.0 == name).map(|c| &c.1) {
        Some(OutCol::I64(v, _)) => Ok(v.clone()),
        Some(OutCol::I32(v, _)) => Ok(v.iter().map(|&x| x as i64).collect()),
        Some(OutCol::I16(v, _)) => Ok(v.iter().map(|&x| x as i64).collect()),
        Some(_) => Err(format!("Unsupported: non-integer PT {name}")),
        None => Err(format!("KeyError: '{name}'")),
    }
}

fn str_ids(c: Option<&OutCol>, name: &str) -> Result<Vec<String>, String> {
    // np.char.strip(np.asarray(col, dtype=str))
    match c {
        Some(OutCol::Text(v, _) | OutCol::TextW(v, _)) => Ok(v.iter().map(|s| py_strip(s).to_string()).collect()),
        Some(OutCol::I64(v, _)) => Ok(v.iter().map(|x| x.to_string()).collect()),
        Some(OutCol::I32(v, _)) => Ok(v.iter().map(|x| x.to_string()).collect()),
        Some(_) => Err(format!("Unsupported: {name} id dtype")),
        None => Err(format!("KeyError: '{name}'")),
    }
}

fn mtable_ids(t: &MTable, name: &str) -> Result<Vec<String>, String> {
    match t.get("id").map(|c| &c.data) {
        Some(MData::Str(v)) => Ok(v.iter().map(|s| py_strip(s).to_string()).collect()),
        Some(MData::I64(v)) => Ok(v.iter().map(|x| x.to_string()).collect()),
        Some(_) => Err(format!("Unsupported: {name} id dtype")),
        None => Err("KeyError: 'id'".into()),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn write_dap_parameter_cubes(path: &Path, source_cube: &Path, p: &CubeProducts, output_precision: i64, output_profile: &str,
                                 now: f64) -> Result<std::path::PathBuf, String> {
    // product_parameter_tables one input at a time (it is independent per table; dict assignment keeps the first
    // position of a repeated key), carrying the units as astropy's rename_column and column selection keep them.
    let mut tables: Vec<(String, MTable, Vec<Option<String>>)> = Vec::new();
    for (name, table, units) in p.tables {
        let component = crate::recipe_ports::component_extension(name)?.map(|c| c.1);
        for (k, t) in crate::production_products::product_parameter_tables(&[(name.clone(), table.clone())], output_profile)? {
            let u: Vec<Option<String>> = t.cols.iter().map(|c| {
                let src = table.cols.iter().find(|s| s.name == c.name)
                    .or_else(|| component.and_then(|comp| table.cols.iter().find(|s| crate::recipe_ports::component_column(&s.name, comp) == c.name)));
                src.and_then(|s| units.iter().find(|(n, _)| *n == s.name).map(|(_, v)| v.clone()))
            }).collect();
            match tables.iter_mut().find(|e| e.0 == k) { Some(e) => { e.1 = t; e.2 = u; } None => tables.push((k, t, u)) }
        }
    }
    let pt_ids = str_ids(p.pt.iter().find(|c| c.0 == "id").map(|c| &c.1), "PT")?;
    let mut by_id = std::collections::HashMap::new();
    for (i, f) in pt_ids.iter().enumerate() { by_id.insert(f.clone(), i); }
    let npt = p.pt.first().map(|c| out_len(&c.1)).unwrap_or(0);
    if by_id.len() != npt {
        return Err("ValueError: PT contains duplicate fiber IDs".into());
    }
    let mut avg_param_stats = p.avg_param_stats.cloned();
    let mut avg_el_fit_qa = p.avg_el_fit_qa;
    if output_profile == "compact" {
        avg_el_fit_qa = None;
        if let Some(t) = &avg_param_stats {
            let keep = crate::recipe_ports::compact_average_rows(&text_col(t, "source")?, &text_col(t, "parameter")?);
            avg_param_stats = Some(t.iter().map(|(n, c, u)| (n.clone(), subset(c, &keep), u.clone())).collect());
        }
    }
    if !source_cube.exists() {
        return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: '{}'", source_cube.display()));
    }
    let src = read_hdus(source_cube).map_err(|e| format!("OSError: {e:?}"))?;
    let lvmcube = matches!(src[0].header.get("LVMCUBE"), Some(Value::Bool(true)))
        || matches!(src[0].header.get("LVMCUBE"), Some(Value::Int(i)) if *i != 0);
    if src[0].header.get("LVMCUBE").is_some_and(|v| !matches!(v, Value::Bool(_) | Value::Int(_))) {
        return Err("Unsupported: non-boolean LVMCUBE".into());
    }
    let original = if lvmcube {
        &src.iter().find(|h| matches!(h.header.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().to_uppercase() == "FLUX"))
            .ok_or("KeyError: \"Extension 'FLUX' not found.\"")?.header
    } else { &src[0].header };
    let celestial = celestial_to_header(original)?;
    let dim = |k: &str| match original.get(k) {
        Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v as usize),
        _ => Err(format!("KeyError: \"Keyword '{k}' not found.\"")),
    };
    let ny = dim("NAXIS2")?;
    let nx = dim("NAXIS1")?;
    let xpix = pt_ints(p.pt, "xpix")?;
    let ypix = pt_ints(p.pt, "ypix")?;
    if xpix.iter().any(|&x| x < 0 || x >= nx as i64) || ypix.iter().any(|&y| y < 0 || y >= ny as i64) {
        return Err("ValueError: PT spaxel coordinates outside original cube".into());
    }
    let mut keys: Vec<i64> = ypix.iter().zip(&xpix).map(|(y, x)| y * nx as i64 + x).collect();
    keys.sort_unstable();
    keys.dedup();
    if keys.len() != npt {
        return Err("ValueError: PT contains duplicate cube spaxel coordinates".into());
    }
    let mut hdr = p.primary_header.cloned().unwrap_or(Header { cards: Vec::new() });
    crate::production_products::stamp_product(&mut hdr, output_profile).map_err(fe)?;
    hdr.setitem("CUBEMODE", Value::Bool(true)).map_err(fe)?;
    hdr.setitem("CUBENX", Value::Int(nx as i64)).map_err(fe)?;
    hdr.setitem("CUBENY", Value::Int(ny as i64)).map_err(fe)?;
    hdr.set("COMMENT", Some(Value::Str("Spatial parameter maps: see PLANE_INDEX for each plane".into())), None, None, None).map_err(fe)?;
    let empty = Image { shape: vec![], pixels: Pixels::U8(vec![]) };
    // fits.PrimaryHDU(header=hdr).writeto(...) of a lone HDU: EXTEND is stripped and not re-added (fits.append
    // never rewrites the primary afterwards)
    let mut primary = crate::production_products::new_hdu_header(true, Some(&hdr), &empty, None)?;
    if primary.cards.get(3).is_some_and(|c| c.keyword == "EXTEND") { primary.cards.remove(3); }
    let mut bytes = hdu_bytes(&primary, &[]).map_err(fe)?;
    let mut index: Vec<PlaneRow> = Vec::new();
    let mut cats: Vec<CategoryRow> = Vec::new();
    for (name, tab, units) in &tables {
        let (mut px, mut py) = (xpix.clone(), ypix.clone());
        if name.contains("_ELINES_") && !name.ends_with("_C01") {
            let ids = mtable_ids(tab, name)?;
            let mut rows = Vec::with_capacity(ids.len());
            for f in &ids {
                // identifiers come from np.char.strip, so the missing key is an np.str_
                rows.push(*by_id.get(f).ok_or_else(|| format!("KeyError: np.str_({})", crate::dap_models::py_repr_str(f)))?);
            }
            let mut u = rows.clone();
            u.sort_unstable();
            u.dedup();
            if u.len() != rows.len() {
                return Err(format!("ValueError: {name}: duplicate secondary fiber IDs"));
            }
            px = rows.iter().map(|&r| xpix[r]).collect();
            py = rows.iter().map(|&r| ypix[r]).collect();
        }
        let (hdu, fields, encodings) = make_parameter_hdu(name, Some(tab), units, &px, &py, nx, ny, &celestial, name == "COEFFS")?;
        if let Some((mut h, data)) = hdu {
            if name.contains("_ELINES_") && hdr.contains("MWRESULT") {
                let tail: String = name.chars().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect();
                let mw = header_int(hdr.get("MWRESULT").unwrap())? == py_int(&tail)?;
                h.setitem("MW", Value::Bool(mw)).map_err(fe)?;
            }
            bytes.extend(hdu_bytes(&h, &data).map_err(fe)?);
            index.extend(fields);
            cats.extend(encodings);
        }
    }
    let mut append_table = |t: &(Header, Vec<u8>), bytes: &mut Vec<u8>| -> Result<(), String> {
        let c = crate::output_precision::cast_output_table(t, output_precision)?;
        bytes.extend(hdu_bytes(&c.0, &c.1).map_err(fe)?);
        Ok(())
    };
    // Table(rows=index, names=('HDU','PLANE','PARAMETER','UNIT','ENCODING')): an empty row list gives float64 columns
    let names5 = ["HDU", "PLANE", "PARAMETER", "UNIT", "ENCODING"];
    let plane: UTable = if index.is_empty() {
        names5.iter().map(|n| (n.to_string(), OutCol::F64(vec![], None), None)).collect()
    } else {
        vec![
            ("HDU".into(), OutCol::Text(index.iter().map(|r| r.0.clone()).collect(), None), None),
            ("PLANE".into(), OutCol::I64(index.iter().map(|r| r.1 as i64).collect(), None), None),
            ("PARAMETER".into(), OutCol::Text(index.iter().map(|r| r.2.clone()).collect(), None), None),
            ("UNIT".into(), OutCol::Text(index.iter().map(|r| r.3.clone()).collect(), None), None),
            ("ENCODING".into(), OutCol::Text(index.iter().map(|r| r.4.to_string()).collect(), None), None),
        ]
    };
    append_table(&bintable_with_units(&plane, "PLANE_INDEX", &[])?, &mut bytes)?;
    if !cats.is_empty() {
        let c: UTable = vec![
            ("HDU".into(), OutCol::Text(cats.iter().map(|r| r.0.clone()).collect(), None), None),
            ("PLANE".into(), OutCol::I64(cats.iter().map(|r| r.1 as i64).collect(), None), None),
            ("CODE".into(), OutCol::I64(cats.iter().map(|r| r.2 as i64).collect(), None), None),
            ("VALUE".into(), OutCol::Text(cats.iter().map(|r| r.3.clone()).collect(), None), None),
        ];
        append_table(&bintable_with_units(&c, "CATEGORIES", &[])?, &mut bytes)?;
    }
    let mut spax: UTable = Vec::new();
    for n in ["id", "xpix", "ypix", "ra", "dec"] {
        spax.push(p.pt.iter().find(|c| c.0 == n).cloned().ok_or_else(|| format!("KeyError: '{n}'"))?);
    }
    append_table(&bintable_with_units(&spax, "SPAXEL_INDEX", p.pt_meta)?, &mut bytes)?;
    if let Some((bad, nrows)) = p.bad_pixel_mask {
        if nrows != npt || (nrows == 0 && !bad.is_empty()) || (nrows > 0 && bad.len() % nrows != 0) {
            return Err("ValueError: bad_pixel_mask must have shape (n_spaxel,n_wave)".into());
        }
        let nw = if nrows == 0 { 0 } else { bad.len() / nrows };
        let mut good = vec![f32::NAN; ny * nx];
        for s in 0..npt {
            let n = bad[s * nw..(s + 1) * nw].iter().filter(|&&b| !b).count();
            good[ypix[s] as usize * nx + xpix[s] as usize] = n as f32;
        }
        let img = Image { shape: vec![ny, nx], pixels: Pixels::F32(good) };
        let h = crate::production_products::new_hdu_header(false, Some(&celestial), &img, Some("NGOODPIX"))?;
        bytes.extend(hdu_bytes(&h, &crate::production_products::image_bytes(&img)).map_err(fe)?);
    }
    if let Some(t) = &avg_param_stats { append_table(&bintable_with_units(t, "AVG_PARAM_STATS", p.avg_param_stats_meta)?, &mut bytes)?; }
    if let Some(t) = avg_el_fit_qa { append_table(&bintable_with_units(t, "AVG_EL_FIT_QA", p.avg_el_fit_qa_meta)?, &mut bytes)?; }
    if let Some((h, d)) = p.info { bytes.extend(hdu_bytes(h, d).map_err(fe)?); }
    let hname = |h: &Header| match h.get("EXTNAME") { Some(Value::Str(s)) => s.trim_end().to_uppercase(), _ => String::new() };
    if output_profile == "compact" {
        for h in p.gaia_hdus {
            if ["GAIA_FIBER", "GAIA_PT"].contains(&hname(&h.0).as_str()) { append_table(h, &mut bytes)?; }
        }
    }
    for h in p.step3_hdus {
        if output_profile == "full" || hname(&h.0) == "FORCED_SEC" { append_table(h, &mut bytes)?; }
    }
    if let Some(dir) = std::path::absolute(path).map_err(|e| e.to_string())?.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("OSError: {e}"))?;
    }
    crate::gzip_read::write_fits_file(path, bytes, now).map_err(|e| format!("OSError: {e}"))?;
    Ok(path.to_path_buf())
}
