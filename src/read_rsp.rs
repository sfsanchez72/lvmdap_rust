//! `lvmdap.dap_tools.read_rsp(file_ssp)`: `ascii.read(file, delimiter=',', guess=True, comment='\s*#',
//! names=header_columns_space(file, 2), fill_values=[('BAD', nan)])` on the DAP `.rsp.txt` tables.
//!
//! For these files astropy 7.2's guessing ends at `NoHeader` (quotechar '"'). The earlier formats fail on the
//! numeric first data line (strict names), on the single-column first comment line (CommentedHeader), or for lack
//! of their markers. This port replicates that outcome:
//! - Lines come from `str.splitlines()`. Comment lines match `\s*#`. `meta['comments']` holds them with the
//!   prefix removed and `str.strip()` applied. Data lines are the non-blank, non-comment lines.
//! - Fields: the stripped line is split on ',' (csv with skipinitialspace), and each value is stripped of
//!   " \t".
//! - Columns are converted with astropy's default converters, in order: `np.int64`, `float`, `str`.
//!
//! Refused (Unsupported), because another guessed format or an unported converter path could apply:
//! - a first data line without a float-like field;
//! - a first comment line that splits into more than one ','-field;
//! - characters `|`, `\`, quotes, or non-ASCII/control text;
//! - `%ECSV`, `#K` or `----` lines;
//! - a row whose field count differs from the names;
//! - `BAD` or empty fields (fill values / masks);
//! - text columns, underscores in numbers, and integers outside int64.

use crate::pt_tables::GCol;

/// `read_rsp(file)`: columns (name, data) and `meta['comments']`.
pub struct RspTable { pub cols: Vec<(String, GCol)>, pub comments: Vec<String> }

fn unsupported(m: &str) -> String { format!("Unsupported: {m}") }

/// Python `str.strip()` for ASCII text.
fn pstrip(s: &str) -> &str { s.trim_matches(|c: char| c == ' ' || ('\t'..='\r').contains(&c) || ('\x1c'..='\x1f').contains(&c)) }

/// `re.match(r'\s*#', line)`.
fn is_comment(line: &str) -> bool { pstrip_start(line).starts_with('#') }
fn pstrip_start(s: &str) -> &str { s.trim_start_matches(|c: char| c == ' ' || ('\t'..='\r').contains(&c) || ('\x1c'..='\x1f').contains(&c)) }

fn is_int_token(s: &str) -> bool {
    let b = s.strip_prefix(['+', '-']).unwrap_or(s);
    !b.is_empty() && b.bytes().all(|c| c.is_ascii_digit())
}

/// `float(s)` acceptance for a field (numpy string→float64 parse).
fn float_of(s: &str) -> Option<f64> {
    if s.contains('_') { return None; }
    crate::dap_models::py_float(s)
}

pub fn read_rsp(file_ssp: &str) -> Result<RspTable, String> {
    let names = crate::dap_tools_rsp::header_columns_space(file_ssp, 2)?;
    let bytes = std::fs::read(file_ssp).map_err(|e| crate::local_runner::os_err(&e, std::path::Path::new(file_ssp)))?;
    let text = String::from_utf8(bytes).map_err(|_| unsupported("non-UTF-8 file"))?;
    if !text.is_ascii() || text.chars().any(|c| c.is_ascii_control() && !matches!(c, '\n' | '\r' | '\t')) {
        return Err(unsupported("non-ASCII or control characters"));
    }
    if text.contains(['|', '\\', '"', '\'']) { return Err(unsupported("characters used by other ascii formats or quoting")); }
    // str.splitlines() for this character set: "\n", "\r\n", "\r"
    let lines: Vec<&str> = text.split_inclusive('\n').flat_map(|l| {
        let l = l.strip_suffix('\n').unwrap_or(l);
        let l = l.strip_suffix('\r').unwrap_or(l);
        l.split('\r').collect::<Vec<_>>()
    }).collect();
    if lines.first().is_some_and(|l| l.trim_start().starts_with("# %ECSV")) { return Err(unsupported("ECSV header")); }
    if lines.iter().any(|l| pstrip_start(l).starts_with("#K") || l.contains("----")) { return Err(unsupported("Daophot/position lines")); }
    let comments: Vec<String> = lines.iter().filter(|l| is_comment(l))
        .map(|l| pstrip(&pstrip_start(l)[1..]).to_string()).collect();
    if let Some(c) = lines.iter().find(|l| is_comment(l)) {
        if c.contains(',') { return Err(unsupported("comma in the first comment line (CommentedHeader guess)")); }
    }
    let data: Vec<&str> = lines.iter().copied().filter(|l| !pstrip(l).is_empty() && !is_comment(l)).collect();
    let rows: Vec<Vec<&str>> = data.iter().map(|l| pstrip(l).split(',').map(|v| v.trim_matches([' ', '\t'])).collect()).collect();
    let first = rows.first().ok_or_else(|| unsupported("no data lines"))?;
    if !first.iter().any(|v| float_of(v).is_some()) { return Err(unsupported("first data line without a numeric field (Basic guess)")); }
    if names.len() < 2 { return Err(unsupported("fewer than two names")); }
    if rows.iter().any(|r| r.len() != names.len()) { return Err(unsupported("rows inconsistent with the names")); }
    if rows.iter().flatten().any(|v| v.is_empty() || *v == "BAD") { return Err(unsupported("empty or BAD fields (masked values)")); }
    let mut cols = Vec::with_capacity(names.len());
    for (j, name) in names.iter().enumerate() {
        let vals: Vec<&str> = rows.iter().map(|r| r[j]).collect();
        let data = if vals.iter().all(|v| is_int_token(v)) {
            let parsed: Option<Vec<i64>> = vals.iter().map(|v| v.parse::<i64>().ok()).collect();
            GCol::Int(parsed.ok_or_else(|| unsupported("integer outside int64"))?, "int64")
        } else {
            let parsed: Option<Vec<f64>> = vals.iter().map(|v| float_of(v)).collect();
            GCol::F64(parsed.ok_or_else(|| unsupported("text column"))?, "float64")
        };
        cols.push((name.clone(), data));
    }
    Ok(RspTable { cols, comments })
}
