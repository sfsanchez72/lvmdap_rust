//! `gaia_live.tap(archive, adql, timeout)` (owner request, 25 Dec 2026): the live Gaia TAP query.
//!
//! Python:
//! ```text
//! request = urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='votable', QUERY=adql))
//! with urlopen(archive.rstrip('/') + '/sync', request.encode('ascii'), timeout=timeout) as response:
//!     payload = response.read()
//! rows = Table.read(BytesIO(payload), format='votable')
//! rows.rename_columns(rows.colnames, [k.lower() for k in rows.colnames])
//! ```
//!
//! Two parts, replicated separately:
//! - [`votable_table`] (always built): astropy 7.2 `Table.read(format='votable')` for the VOTables the archive
//!   returns: the first TABLE (depth first through RESOURCE), column names = FIELD `ID` or `fix_id(name)`, and the
//!   astropy converters: `long`/`int`/`short`/`unsignedByte` (TABLEDATA: `''` and `'nan'` masked (from VOTable 1.3),
//!   `0x` hex, VALUES `null` masked, out-of-range values clamped), `double`/`float` (Python `float()` of the cell,
//!   then the column dtype; unparsable and empty cells masked; NaN or the null value masked), `boolean` (the astropy
//!   mapping; `?`, space and NUL masked), `char` (never masked; fixed size cut at the first NUL in binary). BINARY
//!   streams use the converter masks; BINARY2 ORs the per-row null bitmap, except for char columns (astropy issue
//!   8995). No table: `ValueError: No table found`.
//!   `unicodeChar` (31 Dec 2026, SIMBAD's filter table: astropy's UnicodeChar, text like `char`; binary cells
//!   UTF-16BE, a variable cell's length counts characters, a fixed cell is cut at the first NUL; never masked).
//!   Refused (Unsupported): FITS serialization, remote streams, numeric arrays, bit and complex
//!   columns, malformed XML or rows, and values astropy would reject with an exception (its error texts are not
//!   replicated).
//! - [`urlopen_post`] / [`tap`] (feature `tap`, ureq + rustls): the POST to `{archive}/sync` with the same
//!   urlencoded form and timeout, and Python's error classes (see `urlopen_post`). Owner decision (25 Dec 2026): the
//!   HTTP bytes need not match urllib's; the query, timeout, retries, errors and resulting catalogue must.

use crate::gaia_live::{GCol, GData};
use crate::pyfits::Column;

// ------------------------------------------------------------------ urlencode

/// `urllib.parse.urlencode(pairs)` (quote_plus, UTF-8): unreserved `A-Za-z0-9_.-~` kept, space as '+', the rest
/// as `%XX` (upper case).
pub fn urlencode(pairs: &[(&str, &str)]) -> String {
    let q = |s: &str| -> String {
        let mut o = String::new();
        for &b in s.as_bytes() {
            match b {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => o.push(b as char),
                b' ' => o.push('+'),
                _ => o.push_str(&format!("%{b:02X}")),
            }
        }
        o
    };
    pairs.iter().map(|(k, v)| format!("{}={}", q(k), q(v))).collect::<Vec<_>>().join("&")
}

// ------------------------------------------------------------------ XML

#[derive(Debug, Clone)]
pub(crate) enum Tok { Start(String, Vec<(String, String)>, bool), End(String), Text(String) }

fn unsup(m: &str) -> String { format!("Unsupported: VOTable {m}") }

fn decode_entities(s: &str) -> Result<String, String> {
    if !s.contains('&') { return Ok(s.to_string()); }
    let mut o = String::new();
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        o.push_str(&rest[..i]);
        let j = rest[i..].find(';').ok_or_else(|| unsup("bad entity"))? + i;
        let ent = &rest[i + 1..j];
        match ent {
            "lt" => o.push('<'), "gt" => o.push('>'), "amp" => o.push('&'), "quot" => o.push('"'), "apos" => o.push('\''),
            _ if ent.starts_with("#x") => o.push(char::from_u32(u32::from_str_radix(&ent[2..], 16).map_err(|_| unsup("bad entity"))?).ok_or_else(|| unsup("bad entity"))?),
            _ if ent.starts_with('#') => o.push(char::from_u32(ent[1..].parse().map_err(|_| unsup("bad entity"))?).ok_or_else(|| unsup("bad entity"))?),
            _ => return Err(unsup("unknown entity")),
        }
        rest = &rest[j + 1..];
    }
    o.push_str(rest);
    Ok(o)
}

pub(crate) fn tokenize(x: &str) -> Result<Vec<Tok>, String> { tokenize_ns(x, false) }

/// [`tokenize`]; with `keep_ns` the element and attribute names keep their namespace prefixes (`xmlns:tr`,
/// `xsi:type`), for documents read with namespace resolution (pyvo's VOSI parser).
pub(crate) fn tokenize_ns(x: &str, keep_ns: bool) -> Result<Vec<Tok>, String> {
    let local = |n: &str| if keep_ns { n.to_string() } else { local(n) };
    let b = x.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        if b[i] == b'<' {
            if x[i..].starts_with("<!--") {
                i += x[i..].find("-->").ok_or_else(|| unsup("unterminated comment"))? + 3;
            } else if x[i..].starts_with("<![CDATA[") {
                let j = x[i..].find("]]>").ok_or_else(|| unsup("unterminated CDATA"))?;
                out.push(Tok::Text(x[i + 9..i + j].to_string()));
                i += j + 3;
            } else if x[i..].starts_with("<?") {
                i += x[i..].find("?>").ok_or_else(|| unsup("unterminated PI"))? + 2;
            } else if x[i..].starts_with("<!") {
                i += x[i..].find('>').ok_or_else(|| unsup("unterminated declaration"))? + 1;
            } else if x[i..].starts_with("</") {
                let j = x[i..].find('>').ok_or_else(|| unsup("unterminated tag"))?;
                out.push(Tok::End(local(x[i + 2..i + j].trim())));
                i += j + 1;
            } else {
                // start tag with attributes
                let mut k = i + 1;
                while k < b.len() && !b[k].is_ascii_whitespace() && b[k] != b'>' && b[k] != b'/' { k += 1; }
                let name = local(&x[i + 1..k]);
                let mut attrs = Vec::new();
                loop {
                    while k < b.len() && b[k].is_ascii_whitespace() { k += 1; }
                    if k >= b.len() { return Err(unsup("unterminated tag")); }
                    if b[k] == b'>' { out.push(Tok::Start(name, attrs, false)); i = k + 1; break; }
                    if b[k] == b'/' {
                        if b.get(k + 1) != Some(&b'>') { return Err(unsup("bad tag")); }
                        out.push(Tok::Start(name, attrs, true)); i = k + 2; break;
                    }
                    let a0 = k;
                    while k < b.len() && b[k] != b'=' && !b[k].is_ascii_whitespace() { k += 1; }
                    let an = local(&x[a0..k]);
                    while k < b.len() && b[k].is_ascii_whitespace() { k += 1; }
                    if b.get(k) != Some(&b'=') { return Err(unsup("attribute without value")); }
                    k += 1;
                    while k < b.len() && b[k].is_ascii_whitespace() { k += 1; }
                    let qc = *b.get(k).ok_or_else(|| unsup("bad attribute"))?;
                    if qc != b'"' && qc != b'\'' { return Err(unsup("unquoted attribute")); }
                    let e = x[k + 1..].find(qc as char).ok_or_else(|| unsup("bad attribute"))? + k + 1;
                    attrs.push((an, decode_entities(&x[k + 1..e])?));
                    k = e + 1;
                }
            }
        } else {
            let j = x[i..].find('<').map(|j| i + j).unwrap_or(b.len());
            out.push(Tok::Text(decode_entities(&x[i..j])?));
            i = j;
        }
    }
    Ok(out)
}

/// Element name without a namespace prefix (astropy's iterparser drops the namespace).
fn local(n: &str) -> String { n.rsplit(':').next().unwrap_or(n).to_string() }

pub(crate) fn attr<'a>(a: &'a [(String, String)], k: &str) -> Option<&'a str> { a.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str()) }

/// `astropy.utils.xml.check.fix_id`.
fn fix_id(id: &str) -> String {
    let ok_first = |c: char| c.is_ascii_alphabetic() || c == '_';
    let ok_rest = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-');
    let mut ch = id.chars();
    match ch.next() {
        None => String::new(),
        Some(c0) if ok_first(c0) && ch.clone().all(ok_rest) => id.to_string(),
        Some(_) => {
            let corrected: String = if !id.chars().next().map(ok_first).unwrap_or(false) { format!("_{id}") } else { id.to_string() };
            let mut it = corrected.chars();
            let f = it.next().unwrap();
            let f = if ok_first(f) { f } else { '_' };
            std::iter::once(f).chain(it.map(|c| if ok_rest(c) { c } else { '_' })).collect()
        }
    }
}

// ------------------------------------------------------------------ fields and converters

#[derive(Clone, Debug, PartialEq)]
enum Dt { I64, I32, I16, U8, F64, F32, Bool, CharVar, CharFixed(usize), UniVar, UniFixed(usize) }

#[derive(Clone, Debug)]
struct Field { name: String, dt: Dt, null: Option<String>, description: Option<String> }

enum ColBuf { I64(Vec<i64>), I32(Vec<i32>), I16(Vec<i16>), U8(Vec<u8>), F64(Vec<f64>), F32(Vec<f32>), Bool(Vec<bool>), Text(Vec<String>) }

thread_local! {
    /// `to_table(use_names_over_ids=True)` (NED): column names are the FIELD `name`s.
    static NAMES_OVER_IDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn field_of(attrs: &[(String, String)], null: Option<String>, description: Option<String>) -> Result<Field, String> {
    let by_id = || attr(attrs, "ID").map(String::from).unwrap_or_else(|| fix_id(attr(attrs, "name").unwrap_or("")));
    let name = if NAMES_OVER_IDS.with(|c| c.get()) { attr(attrs, "name").map(String::from).unwrap_or_else(by_id) } else { by_id() };
    let datatype = attr(attrs, "datatype").ok_or_else(|| unsup("FIELD without datatype"))?;
    let arraysize = attr(attrs, "arraysize");
    let dt = match datatype {
        "char" => match arraysize {
            Some("*") => Dt::CharVar,
            None => Dt::CharFixed(1),
            Some(a) if a.ends_with('*') => { a.trim_end_matches('*').parse::<usize>().map_err(|_| unsup("bad char arraysize"))?; Dt::CharVar }
            Some(a) => Dt::CharFixed(a.parse().map_err(|_| unsup("bad char arraysize"))?),
        },
        "unicodeChar" => match arraysize {
            Some("*") => Dt::UniVar,
            None => Dt::UniFixed(1),
            Some(a) if a.ends_with('*') => { a.trim_end_matches('*').parse::<usize>().map_err(|_| unsup("bad unicodeChar arraysize"))?; Dt::UniVar }
            Some(a) => Dt::UniFixed(a.parse().map_err(|_| unsup("bad unicodeChar arraysize"))?),
        },
        _ if arraysize.is_some() && arraysize != Some("1") => return Err(unsup("numeric array column")),
        "long" => Dt::I64, "int" => Dt::I32, "short" => Dt::I16, "unsignedByte" => Dt::U8,
        "double" => Dt::F64, "float" => Dt::F32, "boolean" => Dt::Bool,
        other => return Err(unsup(&format!("datatype {other}"))),
    };
    Ok(Field { name, dt, null, description })
}

/// Python `float(s)` (strip, optional sign, decimal or inf/infinity/nan in any case, `_` between digits).
fn py_float(s: &str) -> Option<f64> {
    let t = s.trim_matches(|c: char| c.is_whitespace());
    let l = t.to_ascii_lowercase();
    let (sign, body) = match l.strip_prefix('-') { Some(r) => (-1.0, r), None => (1.0, l.strip_prefix('+').unwrap_or(&l)) };
    match body {
        "inf" | "infinity" => return Some(sign * f64::INFINITY),
        "nan" => return Some(if sign < 0.0 { -f64::NAN } else { f64::NAN }),
        _ => {}
    }
    if body.is_empty() || body.contains("__") || body.starts_with('_') || body.ends_with('_') { return None; }
    let clean: String = body.chars().filter(|&c| c != '_').collect();
    if !clean.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | '+' | '-')) { return None; }
    clean.parse::<f64>().ok().map(|v| sign * v)
}

/// Python `int(s, 10)` on the lower-cased cell.
fn py_int(s: &str) -> Option<i128> {
    let t = s.trim();
    let (neg, body) = match t.strip_prefix('-') { Some(r) => (true, r), None => (false, t.strip_prefix('+').unwrap_or(t)) };
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") { return None; }
    let clean: String = body.chars().filter(|&c| c != '_').collect();
    if !clean.chars().all(|c| c.is_ascii_digit()) { return None; }
    clean.parse::<i128>().ok().map(|v| if neg { -v } else { v })
}

fn range(dt: &Dt) -> (i128, i128) {
    match dt { Dt::I64 => (i64::MIN as i128, i64::MAX as i128), Dt::I32 => (i32::MIN as i128, i32::MAX as i128),
               Dt::I16 => (i16::MIN as i128, i16::MAX as i128), _ => (0, 255) }
}

impl ColBuf {
    fn new(dt: &Dt) -> ColBuf {
        match dt { Dt::I64 => ColBuf::I64(vec![]), Dt::I32 => ColBuf::I32(vec![]), Dt::I16 => ColBuf::I16(vec![]), Dt::U8 => ColBuf::U8(vec![]),
                   Dt::F64 => ColBuf::F64(vec![]), Dt::F32 => ColBuf::F32(vec![]), Dt::Bool => ColBuf::Bool(vec![]),
                   Dt::CharVar | Dt::CharFixed(_) | Dt::UniVar | Dt::UniFixed(_) => ColBuf::Text(vec![]) }
    }
    fn push_int(&mut self, v: i128) {
        match self { ColBuf::I64(c) => c.push(v as i64), ColBuf::I32(c) => c.push(v as i32), ColBuf::I16(c) => c.push(v as i16),
                     ColBuf::U8(c) => c.push(v as u8), _ => unreachable!() }
    }
    fn push_float(&mut self, v: f64) {
        match self { ColBuf::F64(c) => c.push(v), ColBuf::F32(c) => c.push(v as f32), _ => unreachable!() }
    }
}

/// The null value of an integer field as its dtype holds it.
fn int_null(f: &Field) -> Result<Option<i128>, String> {
    match &f.null { None => Ok(None), Some(s) => py_int(&s.to_ascii_lowercase()).map(|v| Some(v.clamp(range(&f.dt).0, range(&f.dt).1))).ok_or_else(|| unsup("bad null")) }
}
fn float_null(f: &Field) -> Result<Option<f64>, String> {
    match &f.null { None => Ok(None), Some(s) => py_float(s).map(|v| Some(if f.dt == Dt::F32 { v as f32 as f64 } else { v })).ok_or_else(|| unsup("bad null")) }
}

/// One TABLEDATA cell (text already entity-decoded and stripped as astropy's iterparser does).
fn parse_cell(f: &Field, col: &mut ColBuf, v13: bool, cell: &str) -> Result<bool, String> {
    match &f.dt {
        Dt::I64 | Dt::I32 | Dt::I16 | Dt::U8 => {
            let null = int_null(f)?;
            let v = cell.to_ascii_lowercase();
            let (mut val, mut mask) = if v.is_empty() {
                if !v13 { return Err(unsup("empty integer cell before VOTable 1.3")); }
                (null.unwrap_or(0), true)
            } else if v == "nan" {
                match null { Some(n) => (n, true), None => return Err(unsup("integer NaN without a null value")) }
            } else if let Some(h) = v.strip_prefix("0x") {
                (i128::from_str_radix(h, 16).map_err(|_| unsup("bad hex integer"))?, false)
            } else {
                (py_int(&v).ok_or_else(|| unsup("bad integer"))?, false)
            };
            if null == Some(val) { mask = true; }
            let (lo, hi) = range(&f.dt);
            val = val.clamp(lo, hi);
            col.push_int(val);
            Ok(mask)
        }
        Dt::F64 | Dt::F32 => {
            let null = float_null(f)?;
            match py_float(cell) {
                Some(x) => {
                    col.push_float(x);
                    Ok(match null { Some(n) => x == n, None => x.is_nan() })
                }
                None => { col.push_float(null.unwrap_or(f64::NAN)); Ok(true) }
            }
        }
        Dt::Bool => {
            let (v, m) = match cell.to_ascii_uppercase().as_str() {
                "TRUE" | "1" | "T" => (true, false), "FALSE" | "0" | "F" => (false, false), "\0" | " " | "?" | "" => (false, true),
                _ => return Err(unsup("bad boolean cell")),
            };
            if let ColBuf::Bool(c) = col { c.push(v) }
            Ok(m)
        }
        // the record array's `U{n}` field keeps the first n characters of a longer cell
        Dt::CharFixed(n) | Dt::UniFixed(n) => { if let ColBuf::Text(c) = col { c.push(cell.chars().take(*n).collect()) } Ok(false) }
        Dt::CharVar | Dt::UniVar => { if let ColBuf::Text(c) = col { c.push(cell.to_string()) } Ok(false) }
    }
}

struct Reader<'a> { b: &'a [u8], p: usize }
impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> { if self.p + n > self.b.len() { None } else { self.p += n; Some(&self.b[self.p - n..self.p]) } }
}

/// One binary cell; None at the end of the stream (astropy's EOFError ends the table).
fn bin_cell(f: &Field, col: &mut ColBuf, r: &mut Reader) -> Result<Option<bool>, String> {
    macro_rules! num { ($t:ty, $n:expr) => {{ match r.take($n) { None => return Ok(None), Some(x) => <$t>::from_be_bytes(x.try_into().unwrap()) } }} }
    Ok(Some(match &f.dt {
        Dt::I64 | Dt::I32 | Dt::I16 | Dt::U8 => {
            let v: i128 = match f.dt { Dt::I64 => num!(i64, 8) as i128, Dt::I32 => num!(i32, 4) as i128, Dt::I16 => num!(i16, 2) as i128, _ => num!(u8, 1) as i128 };
            col.push_int(v);
            match int_null(f)? { Some(n) => v == n, None => false }
        }
        Dt::F64 | Dt::F32 => {
            let v = if f.dt == Dt::F64 { num!(f64, 8) } else { num!(f32, 4) as f64 };
            col.push_float(v);
            match float_null(f)? { Some(n) => v == n, None => v.is_nan() }
        }
        Dt::Bool => {
            let c = num!(u8, 1);
            let (v, m) = match c { b'T' | b't' | b'1' => (true, false), b'F' | b'f' | b'0' => (false, false), 0 | b' ' | b'?' => (false, true),
                                   _ => return Err(unsup("bad boolean byte")) };
            if let ColBuf::Bool(x) = col { x.push(v) }
            m
        }
        Dt::CharVar => {
            let n = num!(u32, 4) as usize;
            let s = match r.take(n) { None => return Ok(None), Some(x) => x };
            if !s.is_ascii() { return Err(unsup("non-ASCII char cell")); }
            if let ColBuf::Text(x) = col { x.push(String::from_utf8(s.to_vec()).unwrap()) }
            false
        }
        Dt::CharFixed(n) => {
            let s = match r.take(*n) { None => return Ok(None), Some(x) => x };
            let s = match s.iter().position(|&c| c == 0) { Some(e) => &s[..e], None => s };
            if !s.is_ascii() { return Err(unsup("non-ASCII char cell")); }
            if let ColBuf::Text(x) = col { x.push(String::from_utf8(s.to_vec()).unwrap()) }
            false
        }
        // astropy UnicodeChar: `read(length * 2).decode('utf_16_be')` (variable) or `read(arraysize * 2)`, decoded and cut
        // at the first NUL (fixed)
        Dt::UniVar => {
            let n = num!(u32, 4) as usize;
            let s = match r.take(2 * n) { None => return Ok(None), Some(x) => x };
            if let ColBuf::Text(x) = col { x.push(utf16be(s)?) }
            false
        }
        Dt::UniFixed(n) => {
            let s = match r.take(2 * *n) { None => return Ok(None), Some(x) => x };
            let s = utf16be(s)?;
            if let ColBuf::Text(x) = col { x.push(match s.find('\0') { Some(e) => s[..e].to_string(), None => s }) }
            false
        }
    }))
}

/// `bytes.decode('utf_16_be')`; invalid surrogates raise in Python (text not replicated).
fn utf16be(b: &[u8]) -> Result<String, String> {
    let u: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
    String::from_utf16(&u).map_err(|_| unsup("invalid UTF-16 unicodeChar cell"))
}

fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    use base64::Engine;
    // base64.b64decode(validate=False) discards characters outside the alphabet (newlines, spaces)
    let clean: String = s.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=')).collect();
    base64::engine::general_purpose::STANDARD.decode(clean.as_bytes()).map_err(|_| unsup("bad base64 stream"))
}

/// `votable.parse(BytesIO(payload)).get_first_table().to_table(use_names_over_ids=True)`: as [`votable_table`]
/// with the FIELD `name`s as column names. Duplicate names (which astropy renames) are refused.
pub fn votable_table_names(payload: &[u8]) -> Result<Vec<GCol>, String> {
    NAMES_OVER_IDS.with(|c| c.set(true));
    let r = votable_table(payload);
    NAMES_OVER_IDS.with(|c| c.set(false));
    let cols = r?;
    let mut seen = std::collections::HashSet::new();
    if cols.iter().any(|c| !seen.insert(c.name.clone())) { return Err(unsup("duplicate FIELD names")); }
    Ok(cols)
}

/// `Table.read(BytesIO(payload), format='votable')`: the columns (name, data, mask) of the first table.
pub fn votable_table(payload: &[u8]) -> Result<Vec<GCol>, String> {
    let text = std::str::from_utf8(payload).map_err(|_| unsup("not UTF-8"))?;
    let toks = tokenize(text)?;
    let mut v13 = true;
    let mut i = 0;
    let mut table_at = None;
    while i < toks.len() {
        match &toks[i] {
            Tok::Start(n, a, _) if n == "VOTABLE" => {
                if let Some(v) = attr(a, "version") {
                    let mut it = v.split('.');
                    let (ma, mi): (u32, u32) = (it.next().and_then(|x| x.parse().ok()).unwrap_or(1), it.next().and_then(|x| x.parse().ok()).unwrap_or(0));
                    v13 = (ma, mi) >= (1, 3);
                }
            }
            Tok::Start(n, _, _) if n == "TABLE" => { table_at = Some(i); break; }
            _ => {}
        }
        i += 1;
    }
    let Some(t0) = table_at else { return Err("ValueError: No table found".into()) };
    if let Tok::Start(_, _, true) = &toks[t0] { return Ok(vec![]); }
    // FIELDs (with an optional VALUES null) until DATA or the end of the TABLE
    let mut fields = Vec::new();
    let mut k = t0 + 1;
    let mut depth = 0i32;
    let mut data_kind = None;
    while k < toks.len() {
        match &toks[k] {
            Tok::Start(n, a, empty) if n == "FIELD" && depth == 0 => {
                let mut null = None;
                let mut description = None;
                if !*empty {
                    let mut j = k + 1;
                    while j < toks.len() {
                        match &toks[j] {
                            Tok::End(e) if e == "FIELD" => break,
                            Tok::Start(e, va, _) if e == "VALUES" => { null = attr(va, "null").map(String::from); }
                            // `self.description = data or None` (the iterparser strips the text); the last one wins
                            Tok::Start(e, _, de) if e == "DESCRIPTION" => {
                                let mut text = String::new();
                                if !*de {
                                    while j + 1 < toks.len() {
                                        j += 1;
                                        match &toks[j] { Tok::Text(t) => text.push_str(t), Tok::End(x) if x == "DESCRIPTION" => break, _ => return Err(unsup("markup in DESCRIPTION")) }
                                    }
                                }
                                let t = text.trim().to_string();
                                description = if t.is_empty() { None } else { Some(t) };
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                    fields.push(field_of(a, null, description)?);
                    k = j;
                } else {
                    fields.push(field_of(a, None, None)?);
                }
            }
            Tok::Start(n, _, _) if n == "DATA" && depth == 0 => {
                let mut j = k + 1;
                while j < toks.len() {
                    if let Tok::Start(e, _, _) = &toks[j] { data_kind = Some((e.clone(), j)); break; }
                    if let Tok::End(e) = &toks[j] { if e == "DATA" { break; } }
                    j += 1;
                }
                break;
            }
            Tok::Start(n, _, empty) if n != "FIELD" && !*empty => { if n == "TABLE" { return Err(unsup("nested TABLE")); } depth += 1; }
            Tok::End(n) if n == "TABLE" && depth == 0 => break,
            Tok::End(_) => depth -= 1,
            _ => {}
        }
        k += 1;
    }
    let mut cols: Vec<ColBuf> = fields.iter().map(|f| ColBuf::new(&f.dt)).collect();
    let mut masks: Vec<Vec<bool>> = vec![vec![]; fields.len()];
    match data_kind {
        None => {}
        Some((kind, j)) if kind == "TABLEDATA" => {
            let mut p = j + 1;
            while p < toks.len() {
                match &toks[p] {
                    Tok::End(e) if e == "TABLEDATA" => break,
                    Tok::Start(e, _, empty) if e == "TR" => {
                        if *empty { return Err(unsup("empty TR")); }
                        let mut c = 0;
                        p += 1;
                        while p < toks.len() {
                            match &toks[p] {
                                Tok::End(e) if e == "TR" => break,
                                Tok::Start(e, a, empty) if e == "TD" => {
                                    if attr(a, "encoding").is_some() { return Err(unsup("encoded TD")); }
                                    let mut cell = String::new();
                                    if !*empty {
                                        p += 1;
                                        while p < toks.len() {
                                            match &toks[p] { Tok::Text(t) => cell.push_str(t), Tok::End(e) if e == "TD" => break, _ => return Err(unsup("markup in TD")) }
                                            p += 1;
                                        }
                                    }
                                    if c >= fields.len() { return Err(unsup("too many TD")); }
                                    let m = parse_cell(&fields[c], &mut cols[c], v13, cell.trim())?;
                                    masks[c].push(m);
                                    c += 1;
                                }
                                Tok::Text(t) if t.trim().is_empty() => {}
                                _ => return Err(unsup("unexpected content in TR")),
                            }
                            p += 1;
                        }
                        if c < fields.len() { return Err(unsup("too few TD")); }
                    }
                    _ => {}
                }
                p += 1;
            }
        }
        Some((kind, j)) if kind == "BINARY" || kind == "BINARY2" => {
            let mode2 = kind == "BINARY2";
            let (stream_attrs, mut p) = match &toks.get(j + 1..) {
                Some(rest) => {
                    let off = rest.iter().position(|t| matches!(t, Tok::Start(e, _, _) if e == "STREAM")).ok_or_else(|| unsup("BINARY without STREAM"))?;
                    match &rest[off] { Tok::Start(_, a, _) => (a.clone(), j + 1 + off + 1), _ => unreachable!() }
                }
                None => return Err(unsup("BINARY without STREAM")),
            };
            if attr(&stream_attrs, "href").is_some() { return Err(unsup("remote STREAM")); }
            if attr(&stream_attrs, "encoding") != Some("base64") { return Err(unsup("STREAM encoding other than base64")); }
            let mut b64 = String::new();
            while p < toks.len() {
                match &toks[p] { Tok::Text(t) => b64.push_str(t), Tok::End(e) if e == "STREAM" => break, _ => return Err(unsup("markup in STREAM")) }
                p += 1;
            }
            let raw = base64_decode(&b64)?;
            let mut r = Reader { b: &raw, p: 0 };
            let nb = fields.len().div_ceil(8);
            'rows: loop {
                let mut rowmask = vec![false; fields.len()];
                if mode2 {
                    let Some(bits) = r.take(nb) else { break };
                    for (c, m) in rowmask.iter_mut().enumerate() {
                        *m = bits[c / 8] & (0x80 >> (c % 8)) != 0;
                        if matches!(fields[c].dt, Dt::CharVar | Dt::CharFixed(_) | Dt::UniVar | Dt::UniFixed(_)) { *m = false; }
                    }
                }
                // read the whole row first: a truncated row is dropped (astropy writes a row only when complete)
                let lens: Vec<usize> = cols.iter().map(col_len).collect();
                for c in 0..fields.len() {
                    match bin_cell(&fields[c], &mut cols[c], &mut r)? {
                        None => { for (cc, l) in lens.iter().enumerate() { truncate(&mut cols[cc], *l); } break 'rows; }
                        Some(m) => rowmask[c] = rowmask[c] || m,
                    }
                }
                for c in 0..fields.len() { masks[c].push(rowmask[c]); }
            }
        }
        Some((kind, _)) => return Err(unsup(&format!("{kind} serialization"))),
    }
    if fields.iter().any(|f| f.name.is_empty()) { return Err("Unsupported: VOTable field without ID or name".into()); }
    let mut seen = std::collections::HashSet::new();
    if !fields.iter().all(|f| seen.insert(f.name.clone())) { return Err("Unsupported: duplicate VOTable field IDs".into()); }
    let mut out = Vec::new();
    for ((f, c), m) in fields.into_iter().zip(cols).zip(masks) {
        let data = match c {
            ColBuf::I64(v) => GData::Num(Column::I64(v)), ColBuf::I32(v) => GData::Num(Column::I32(v)), ColBuf::I16(v) => GData::Num(Column::I16(v)),
            ColBuf::U8(v) => GData::Num(Column::U8(v)), ColBuf::F64(v) => GData::Num(Column::F64(v)), ColBuf::F32(v) => GData::Num(Column::F32(v)),
            ColBuf::Bool(v) => GData::Num(Column::Bool(v)), ColBuf::Text(v) => GData::Text(v),
        };
        out.push(GCol { name: f.name, data, mask: Some(m), description: f.description });
    }
    Ok(out)
}

fn col_len(c: &ColBuf) -> usize {
    match c { ColBuf::I64(v) => v.len(), ColBuf::I32(v) => v.len(), ColBuf::I16(v) => v.len(), ColBuf::U8(v) => v.len(), ColBuf::F64(v) => v.len(),
              ColBuf::F32(v) => v.len(), ColBuf::Bool(v) => v.len(), ColBuf::Text(v) => v.len() }
}
fn truncate(c: &mut ColBuf, n: usize) {
    match c { ColBuf::I64(v) => v.truncate(n), ColBuf::I32(v) => v.truncate(n), ColBuf::I16(v) => v.truncate(n), ColBuf::U8(v) => v.truncate(n),
              ColBuf::F64(v) => v.truncate(n), ColBuf::F32(v) => v.truncate(n), ColBuf::Bool(v) => v.truncate(n), ColBuf::Text(v) => v.truncate(n) }
}

/// `rows.rename_columns(rows.colnames, [k.lower() for k in rows.colnames])`.
/// Renamed one at a time, as astropy does: a lower-cased name that already exists raises
/// `KeyError: 'Column {name} already exists'`.
pub fn lower_names(mut cols: Vec<GCol>) -> Result<Vec<GCol>, String> {
    if cols.iter().any(|c| !c.name.is_ascii()) { return Err("Unsupported: non-ASCII VOTable column name".into()); }
    for k in 0..cols.len() {
        let new = cols[k].name.to_ascii_lowercase();
        if new == cols[k].name { continue; }
        if cols.iter().any(|c| c.name == new) {
            return Err(format!("KeyError: {}", crate::dap_models::py_repr_str(&format!("Column {new} already exists"))));
        }
        cols[k].name = new;
    }
    Ok(cols)
}

// ------------------------------------------------------------------ urlopen

/// `urllib.request.urlopen(url, data, timeout).read()` through ureq (owner, 25 Dec 2026: the request need not be
/// byte-identical to urllib; same query, timeout, retries, errors and catalogue). The timeout applies to the
/// connection and to each read and write, as the socket timeout does. Python's error classes are kept:
/// non-2xx -> `HTTPError: HTTP Error {code}: {reason}`; name resolution, refused connections and other connection
/// failures -> `URLError: <urlopen error ...>`; a timeout -> `TimeoutError: The read operation timed out`.
#[cfg(feature = "tap")]
pub fn urlopen_post(url: &str, data: &[u8], timeout: f64) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let to = std::time::Duration::from_secs_f64(timeout);
    let agent = ureq::AgentBuilder::new().timeout_connect(to).timeout_read(to).timeout_write(to).redirects(10)
        .user_agent("Python-urllib/3.12").build();
    let is_timeout = |e: &std::io::Error| matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock);
    let resp = agent.post(url).set("Content-Type", "application/x-www-form-urlencoded").send_bytes(data);
    let resp = match resp {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => return Err(format!("HTTPError: HTTP Error {code}: {}", r.status_text())),
        Err(ureq::Error::Transport(t)) => {
            let io_src = std::error::Error::source(&t).and_then(|s| s.downcast_ref::<std::io::Error>());
            // `[Errno 111] Connection refused`: the errno and its strerror (std's text without " (os error N)")
            let os_errno = io_src.and_then(|e| e.raw_os_error().map(|n| {
                let m = e.to_string();
                (n, m.rfind(" (os error ").map(|i| m[..i].to_string()).unwrap_or(m))
            }));
            let io_timeout = std::error::Error::source(&t).and_then(|s| s.downcast_ref::<std::io::Error>()).map(is_timeout).unwrap_or(false);
            return Err(match t.kind() {
                ureq::ErrorKind::InvalidUrl | ureq::ErrorKind::UnknownScheme => format!("ValueError: unknown url type: {url:?}"),
                ureq::ErrorKind::Dns => format!("URLError: <urlopen error [Errno -2] Name or service not known>"),
                _ if io_timeout => "TimeoutError: The read operation timed out".to_string(),
                _ if os_errno.is_some() => {
                    let (n, msg) = os_errno.unwrap();
                    format!("URLError: <urlopen error [Errno {n}] {msg}>")
                }
                _ => format!("URLError: <urlopen error {t}>"),
            });
        }
    };
    let mut body = Vec::new();
    resp.into_reader().take(u64::MAX).read_to_end(&mut body).map_err(|e| if is_timeout(&e) { "TimeoutError: The read operation timed out".to_string() }
        else { format!("http.client.IncompleteRead: {e}") })?;
    Ok(body)
}

/// `gaia_live.tap(archive, adql, timeout)`.
#[cfg(feature = "tap")]
pub fn tap(archive: &str, adql: &str, timeout: f64) -> Result<Vec<GCol>, String> {
    let request = urlencode(&[("REQUEST", "doQuery"), ("LANG", "ADQL"), ("FORMAT", "votable"), ("QUERY", adql)]);
    let url = format!("{}/sync", archive.trim_end_matches('/'));
    let payload = urlopen_post(&url, request.as_bytes(), timeout)?;
    lower_names(votable_table(&payload)?)
}

#[cfg(test)]
mod unicode_char_tests {
    use crate::gaia_live::GData;

    /// A BINARY table with char and unicodeChar (variable and fixed) columns; expected values from astropy 5.3.4
    /// `parse(...).get_first_table().to_table()` on the same bytes. SIMBAD's filter table has a unicodeChar column.
    #[test]
    fn unicode_char_binary() {
        let doc = "<?xml version=\"1.0\"?><VOTABLE version=\"1.4\" xmlns=\"http://www.ivoa.net/xml/VOTable/v1.3\"><RESOURCE type=\"results\"><TABLE>\n<FIELD name=\"name\" datatype=\"char\" arraysize=\"*\"/><FIELD name=\"description\" datatype=\"unicodeChar\" arraysize=\"*\"/><FIELD name=\"f\" datatype=\"unicodeChar\" arraysize=\"4\"/>\n<DATA><BINARY><STREAM encoding=\"base64\">AAAAAmFiAAAACABGAGkAbAB0AHIAZQAgAOkASAOxAAAAAAAAAAAAAAABAHgAYQBiAGMAZA==</STREAM></BINARY></DATA></TABLE></RESOURCE></VOTABLE>";
        let cols = super::votable_table_names(doc.as_bytes()).unwrap();
        let text = |k: usize| match &cols[k].data { GData::Text(v) => v.clone(), _ => panic!("not text") };
        assert_eq!(text(0), ["ab", ""]);
        assert_eq!(text(1), ["Filtre é", "x"]);
        assert_eq!(text(2), ["Hα", "abcd"]);
        assert!(cols.iter().all(|c| c.mask.as_ref().map(|m| m.iter().all(|&x| !x)).unwrap_or(true)));
    }
}
