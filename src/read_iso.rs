//! `lvmdap.io.read_iso(filename)`: the last '#' header line of a gzip isochrone file names the columns of
//! `pd.read_csv(filename, sep='\s+', header=None, skiprows=31)`.
//!
//! Replicated:
//! - the header loop: `gzip.open(...).readline()` (split on b'\n') decoded as UTF-8, '#' removed, `str.split()`.
//!   A first line without '#' leaves `hdr` unbound (UnboundLocalError);
//! - the pandas 3.1 C parser for that call:
//!   - '.gz' compression inferred from the name;
//!   - the first 31 raw lines skipped, then blank lines skipped, whitespace delimiting;
//!   - the field count fixed by the first data row. A longer row is the tokenizer error; a shorter one is padded
//!     with NaN;
//!   - per column, int64 when every token is a decimal integer that fits, otherwise float64;
//!   - the default NA strings, the inf spellings, and correctly rounded floats (pandas 3.1 parses with
//!     fast_float; out-of-range values become +-inf or 0);
//! - `df.columns = hdr` (the length-mismatch ValueError).
//! Refused (Unsupported): columns pandas would leave as str, bool or uint64 (non-numeric tokens, integers beyond
//! int64), and files whose name lacks '.gz' (pandas would then parse the compressed bytes).

use crate::comparison_table::Col;

const NA: [&str; 17] = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA",
                        "NULL", "NaN", "None", "n/a"];

fn is_na(t: &str) -> bool { NA.contains(&t) || t == "nan" || t == "null" }

/// pandas 3.1 `precise_xstrtod`, which wraps fast_float: the correctly rounded value of the whole token, with
/// overflow to +-inf and underflow to 0 (Rust's `str::parse::<f64>` rounds the same way), and the inf spellings.
pub fn pandas_to_double(t: &str) -> Option<f64> { t.parse::<f64>().ok() }

fn to_i64(t: &str) -> Option<i64> {
    let s = t.trim_matches(|c: char| c == ' ' || ('\t'..='\r').contains(&c));
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) { return None; }
    s.strip_prefix('+').unwrap_or(s).parse::<i64>().ok()
}

fn to_f64(t: &str) -> Option<f64> {
    if let Some(v) = pandas_to_double(t) { return Some(v); }
    match t.to_ascii_lowercase().as_str() {
        "inf" | "+inf" | "infinity" | "+infinity" => Some(f64::INFINITY),
        "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
        _ => None,
    }
}

/// `read_iso(filename)` -> (column names, columns).
pub fn read_iso(path: &str) -> Result<(Vec<String>, Vec<Col>), String> {
    let raw = std::fs::read(path).map_err(|e| format!("FileNotFoundError: {e}"))?;
    let data = crate::gzip_read::gunzip(&raw)?;
    // header loop
    let mut pos = 0usize;
    let mut readline = || -> Result<String, String> {
        let end = data[pos..].iter().position(|&c| c == b'\n').map(|i| pos + i + 1).unwrap_or(data.len());
        let l = std::str::from_utf8(&data[pos..end]).map_err(|e| format!("UnicodeDecodeError: {e}"))?.to_string();
        pos = end;
        Ok(l)
    };
    let mut line = readline()?;
    let mut hdr: Option<Vec<String>> = None;
    while line.starts_with('#') {
        hdr = Some(crate::py_textio::py_split(&line.replace('#', "")).into_iter().map(String::from).collect());
        line = readline()?;
    }
    let hdr = hdr.ok_or("UnboundLocalError: cannot access local variable 'hdr' where it is not associated with a value")?;
    if !path.ends_with(".gz") { return Err("Unsupported: pandas infers no compression without the .gz suffix".into()); }
    let text = std::str::from_utf8(&data).map_err(|e| format!("UnicodeDecodeError: {e}"))?;
    // C tokenizer lines: \n, \r\n and \r terminate
    let mut lines: Vec<&str> = Vec::new();
    let (bytes, mut start, mut i) = (text.as_bytes(), 0usize, 0usize);
    while i < bytes.len() {
        if bytes[i] == b'\n' { lines.push(&text[start..i]); i += 1; start = i; }
        else if bytes[i] == b'\r' { lines.push(&text[start..i]); i += 1; if i < bytes.len() && bytes[i] == b'\n' { i += 1; } start = i; }
        else { i += 1; }
    }
    if start < bytes.len() { lines.push(&text[start..]); }
    let ws = |c: char| c == ' ' || c == '\t';
    let mut rows: Vec<Vec<&str>> = Vec::new();
    let mut ncol = 0usize;
    for (k, l) in lines.iter().enumerate().skip(31) {
        let f: Vec<&str> = l.split(ws).filter(|x| !x.is_empty()).collect();
        if f.is_empty() { continue; }
        if rows.is_empty() { ncol = f.len(); }
        if f.len() > ncol {
            return Err(format!("ParserError: Error tokenizing data. C error: Expected {ncol} fields in line {}, saw {}\n", k + 1, f.len()));
        }
        rows.push(f);
    }
    if rows.is_empty() { return Err("EmptyDataError: No columns to parse from file".into()); }
    let mut cols = Vec::with_capacity(ncol);
    for j in 0..ncol {
        let toks: Vec<Option<&str>> = rows.iter().map(|r| r.get(j).copied()).collect();
        let ints: Option<Vec<i64>> = toks.iter().map(|t| t.and_then(|t| if is_na(t) { None } else { to_i64(t) })).collect();
        if let Some(v) = ints { cols.push(Col::I64(v)); continue; }
        let fl: Option<Vec<f64>> = toks.iter().map(|t| match t { None => Some(f64::NAN), Some(t) if is_na(t) => Some(f64::NAN), Some(t) => to_f64(t) }).collect();
        match fl { Some(v) => cols.push(Col::F64(v)), None => return Err(format!("Unsupported: column {j} would not be int64 or float64")) }
    }
    if hdr.len() != ncol {
        return Err(format!("ValueError: Length mismatch: Expected axis has {ncol} elements, new values have {} elements", hdr.len()));
    }
    Ok((hdr, cols))
}
