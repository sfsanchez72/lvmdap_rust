//! astropy 7.2.0 `Table.read(path, format='ascii.ecsv')` for one-dimensional `bool`, `int64`, `float64`,
//! `float32` and `string` columns (the Gaia catalogue cache and velocity-map schema).
//!
//! Replicated steps, in order:
//! - The file is read as UTF-8 text with universal newlines, then split with `str.splitlines()`.
//! - Header (`EcsvHeader.process_lines`): each line is stripped. Blank lines are skipped, and the scan stops at the
//!   first line that does not match `\s*#`. The text after `#` is kept only when it is non-empty, so a `# ` line
//!   inside a folded YAML scalar disappears.
//! - The first header line must match `%ECSV [ ]\d+\.\d+\.?\d*$`.
//! - `textwrap.dedent` of the joined header lines is parsed with the `TableLoader` YAML loader. Any loader failure
//!   becomes `InconsistentTableError: unable to parse yaml in meta header`.
//! - `meta`, `delimiter` (space or comma) and `datatype` are taken from the header. The column-name line (the first
//!   non-blank line not matching `\s*#`) is split with the csv module and must equal the YAML names.
//! - Data lines: the remaining non-blank, non-comment lines. Each line is stripped and given a trailing "\n", then
//!   parsed by `csv.reader` (Python's `_csv` state machine: quotechar `"`, doublequote, skipinitialspace,
//!   QUOTE_MINIMAL, non-strict; a quoted field may continue on the next line). Values are stripped of spaces and
//!   tabs, and the column count is checked per row.
//! - `""` values are masked and replaced by `"0"`. Conversion follows `convert_numpy`: the bool converter
//!   (`True`/`False`/`0`/`1`), Python `int()`, `float()` (and float32 by casting that float), and `str`.
//!   Conversion errors read `column 'x' failed to convert: ...`.
//!
//! Refused as Unsupported:
//! - compressed input;
//! - `subtype` columns and multidimensional or JSON values;
//! - serialized mixin columns (`__serialized_columns__`);
//! - datatypes outside the supported set;
//! - AstropyLoader-specific tags;
//! - non-ASCII digits in numbers.
use crate::pyyaml_dump::{py_repr_string, PyVal};

/// Column data after conversion.
#[derive(Clone, Debug, PartialEq)]
pub enum EData { Bool(Vec<bool>), I64(Vec<i64>), F64(Vec<f64>), F32(Vec<f32>), Str(Vec<String>) }

/// A read column: name, data, and the mask (`Some` when any value was `""`, i.e. a `MaskedColumn`).
#[derive(Clone, Debug, PartialEq)]
pub struct ECol { pub name: String, pub data: EData, pub mask: Option<Vec<bool>> }

impl ECol {
    pub fn len(&self) -> usize {
        match &self.data { EData::Bool(v) => v.len(), EData::I64(v) => v.len(), EData::F64(v) => v.len(), EData::F32(v) => v.len(), EData::Str(v) => v.len() }
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
}

/// A read table: columns in order and the table `meta` (an ordered mapping, empty when absent).
#[derive(Clone, Debug)]
pub struct ETable { pub cols: Vec<ECol>, pub meta: Vec<(PyVal, PyVal)> }

/// Python `str.isspace` characters (as `str.strip()` removes them).
fn py_ws(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\x0b' | '\x0c' | '\r' | '\x1c' | '\x1d' | '\x1e' | '\x1f' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}'
        | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

pub(crate) fn py_strip(s: &str) -> &str { s.trim_matches(py_ws) }

/// `str.splitlines()` (without keepends).
pub(crate) fn splitlines(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '\r' => { if it.peek() == Some(&'\n') { it.next(); } out.push(std::mem::take(&mut cur)); }
            '\n' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}' => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

/// `re.match(r"\s*#", line)` -> the index just after `#`.
pub(crate) fn comment_match(line: &str) -> Option<usize> {
    let t = line.trim_start_matches(py_ws);
    if t.starts_with('#') { Some(line.len() - t.len() + 1) } else { None }
}

/// `textwrap.dedent` for lines that are not whitespace-only (true here: each is a stripped line's tail).
fn dedent(lines: &[String]) -> String {
    let mut margin: Option<String> = None;
    for l in lines {
        let ind: String = l.chars().take_while(|&c| c == ' ' || c == '\t').collect();
        if ind.len() == l.len() { continue; }
        margin = Some(match margin {
            None => ind,
            Some(m) => {
                if ind.starts_with(&m) { m } else if m.starts_with(&ind) { ind } else {
                    m.chars().zip(ind.chars()).take_while(|(a, b)| a == b).map(|(a, _)| a).collect()
                }
            }
        });
    }
    let m = margin.unwrap_or_default();
    lines.iter().map(|l| if l.chars().all(|c| c == ' ' || c == '\t') { String::new() } else { l.strip_prefix(m.as_str()).unwrap_or(l).to_string() })
        .collect::<Vec<_>>().join("\n")
}

/// Python `_csv` reader for the astropy dialect (quotechar `"`, doublequote, no escapechar, skipinitialspace,
/// QUOTE_MINIMAL, strict False) over `lines`, each fed as one input line followed by the end-of-line event.
fn csv_rows(lines: &[String], delim: char) -> Result<Vec<Vec<String>>, String> {
    #[derive(PartialEq, Clone, Copy)]
    enum S { StartRecord, StartField, InField, InQuoted, QuoteInQuoted, EatCrnl }
    let mut rows = Vec::new();
    let mut fields: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut st = S::StartRecord;
    for line in lines {
        if line.contains('\0') { return Err("Unsupported: NUL character in ECSV data".into()); }
        // chars, then None as the end-of-line event
        for c in line.chars().map(Some).chain(std::iter::once(None)) {
            let eol = c.is_none();
            let ch = c.unwrap_or('\0');
            let crnl = !eol && (ch == '\n' || ch == '\r');
            loop {
                match st {
                    S::StartRecord => {
                        if eol { break; }
                        if crnl { st = S::EatCrnl; break; }
                        st = S::StartField;
                        continue;
                    }
                    S::StartField => {
                        if crnl || eol { fields.push(std::mem::take(&mut field)); st = if eol { S::StartRecord } else { S::EatCrnl }; }
                        else if ch == '"' { st = S::InQuoted; }
                        else if ch == ' ' { }
                        else if ch == delim { fields.push(std::mem::take(&mut field)); }
                        else { field.push(ch); st = S::InField; }
                    }
                    S::InField => {
                        if crnl || eol { fields.push(std::mem::take(&mut field)); st = if eol { S::StartRecord } else { S::EatCrnl }; }
                        else if ch == delim { fields.push(std::mem::take(&mut field)); st = S::StartField; }
                        else { field.push(ch); }
                    }
                    S::InQuoted => {
                        if eol { }
                        else if ch == '"' { st = S::QuoteInQuoted; }
                        else { field.push(ch); }
                    }
                    S::QuoteInQuoted => {
                        if !eol && ch == '"' { field.push(ch); st = S::InQuoted; }
                        else if !eol && ch == delim { fields.push(std::mem::take(&mut field)); st = S::StartField; }
                        else if crnl || eol { fields.push(std::mem::take(&mut field)); st = if eol { S::StartRecord } else { S::EatCrnl }; }
                        else { field.push(ch); st = S::InField; }
                    }
                    S::EatCrnl => {
                        if crnl { }
                        else if eol { st = S::StartRecord; }
                        else { return Err("Error: new-line character seen in unquoted field - do you need to open the file with newline=''?".into()); }
                    }
                }
                break;
            }
            if field.chars().count() > 131072 { return Err("Unsupported: csv field larger than field limit".into()); }
        }
        if st == S::StartRecord { rows.push(std::mem::take(&mut fields)); }
    }
    if !field.is_empty() || st == S::InQuoted {
        fields.push(std::mem::take(&mut field));
    }
    if !fields.is_empty() { rows.push(fields); }
    Ok(rows)
}

fn repr_list(v: &[String]) -> String {
    format!("[{}]", v.iter().map(|s| py_repr_string(s).unwrap_or_default()).collect::<Vec<_>>().join(", "))
}

/// Python `int(s)` for an already stripped ASCII string (underscores between digits).
fn py_int(s: &str) -> Result<i64, String> {
    let err = || format!("invalid literal for int() with base 10: {}", py_repr_string(s).unwrap_or_default());
    if !s.is_ascii() { return Err("Unsupported: non-ASCII integer text".into()); }
    let t = py_strip(s);
    let (neg, d) = match t.strip_prefix('-') { Some(r) => (true, r), None => (false, t.strip_prefix('+').unwrap_or(t)) };
    if d.is_empty() || d.starts_with('_') || d.ends_with('_') || d.contains("__") || !d.chars().all(|c| c.is_ascii_digit() || c == '_') { return Err(err()); }
    let v: i128 = d.replace('_', "").parse().map_err(|_| "Unsupported: integer beyond i128".to_string())?;
    let v = if neg { -v } else { v };
    i64::try_from(v).map_err(|_| "OverflowError: Python int too large to convert to C long".to_string())
}

/// Python `float(s)` for an ASCII string.
pub fn py_float(s: &str) -> Result<f64, String> {
    let err = || format!("could not convert string to float: {}", py_repr_string(s).unwrap_or_default());
    if !s.is_ascii() { return Err("Unsupported: non-ASCII float text".into()); }
    let t = py_strip(s);
    let body = t.strip_prefix(['+', '-']).unwrap_or(t).to_ascii_lowercase();
    if matches!(body.as_str(), "nan" | "inf" | "infinity") { return t.parse::<f64>().map_err(|_| err()); }
    // digits, optional fraction, optional exponent; underscores only between digits
    let b = body.as_bytes();
    let ok_us = (0..b.len()).all(|i| b[i] != b'_' || (i > 0 && i + 1 < b.len() && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit()));
    if !ok_us || !body.chars().all(|c| c.is_ascii_digit() || "._e+-".contains(c)) { return Err(err()); }
    let clean = t.replace('_', "");
    let cb = clean.strip_prefix(['+', '-']).unwrap_or(&clean);
    let (mant, exp) = match cb.find(['e', 'E']) { Some(p) => (&cb[..p], Some(&cb[p + 1..])), None => (cb, None) };
    let mant_ok = { let mut it = mant.splitn(2, '.'); let a = it.next().unwrap_or(""); let f = it.next();
                    a.chars().all(|c| c.is_ascii_digit()) && f.is_none_or(|f| f.chars().all(|c| c.is_ascii_digit())) && (a.len() + f.map_or(0, str::len)) > 0 };
    let exp_ok = exp.is_none_or(|e| { let e = e.strip_prefix(['+', '-']).unwrap_or(e); !e.is_empty() && e.chars().all(|c| c.is_ascii_digit()) });
    if !mant_ok || !exp_ok { return Err(err()); }
    clean.parse::<f64>().map_err(|_| err())
}

fn bool_convert(vals: &[String]) -> Result<Vec<bool>, String> {
    if vals.len() > 10000 && !vals[..1000].iter().all(|v| matches!(v.as_str(), "False" | "True" | "0" | "1")) {
        return Err("bool input strings must be False, True, 0, 1, or \"\"".into());
    }
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        match v.as_str() { "True" | "1" => out.push(true), "False" | "0" => out.push(false),
                           _ => return Err("bool input strings must be only False, True, 0, 1, or \"\"".into()) }
    }
    Ok(out)
}

fn dict_get<'a>(d: &'a [(PyVal, PyVal)], k: &str) -> Option<&'a PyVal> {
    d.iter().find(|(kk, _)| matches!(kk, PyVal::Str(s) if s == k)).map(|(_, v)| v)
}

/// `Table.read(path, format='ascii.ecsv')`. Errors carry the Python exception class name.
pub fn read_ecsv(path: &str) -> Result<ETable, String> {
    let bytes = std::fs::read(path).map_err(|e| match e.raw_os_error() {
        Some(2) => format!("FileNotFoundError: [Errno 2] No such file or directory: {}", py_repr_string(path).unwrap_or_default()),
        Some(13) => format!("PermissionError: [Errno 13] Permission denied: {}", py_repr_string(path).unwrap_or_default()),
        Some(21) => format!("IsADirectoryError: [Errno 21] Is a directory: {}", py_repr_string(path).unwrap_or_default()),
        _ => format!("OSError: {e}"),
    })?;
    if bytes.starts_with(&[0x1f, 0x8b]) || bytes.starts_with(b"BZh") || bytes.starts_with(&[0xfd, b'7', b'z', b'X', b'Z', 0]) {
        return Err("Unsupported: compressed ECSV input".into());
    }
    let text = String::from_utf8(bytes).map_err(|_| "Unsupported: non-UTF-8 ECSV input (UnicodeDecodeError text not replicated)".to_string())?;
    if text.starts_with('\u{feff}') { return Err("Unsupported: UTF-8 BOM".into()); }
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    read_ecsv_lines(&splitlines(&text))
}

/// The table reader on already split lines.
pub fn read_ecsv_lines(raw: &[String]) -> Result<ETable, String> {
    let no_header = "InconsistentTableError: ECSV header line like \"# %ECSV <version>\" not found as first line.  This is required for a ECSV file.".to_string();
    // header lines
    let mut lines: Vec<String> = Vec::new();
    for line in raw {
        let l = py_strip(line);
        if l.is_empty() { continue; }
        match comment_match(l) { Some(e) => { if !l[e..].is_empty() { lines.push(l[e..].to_string()); } } None => break }
    }
    if lines.is_empty() { return Err(no_header); }
    {
        let f = py_strip(&lines[0]);
        let ok = (|| {
            let r = f.strip_prefix("%ECSV ")?;
            let b = r.as_bytes();
            let mut i = 0;
            let digits = |i: &mut usize| { let s = *i; while *i < b.len() && b[*i].is_ascii_digit() { *i += 1; } *i > s };
            if !digits(&mut i) { return None; }
            if i >= b.len() || b[i] != b'.' { return None; }
            i += 1;
            if !digits(&mut i) { return None; }
            if i < b.len() && b[i] == b'.' { i += 1; }
            digits(&mut i);
            if i == b.len() { Some(()) } else { None }
        })().is_some();
        if !ok {
            if f.chars().any(|c| !c.is_ascii()) { return Err("Unsupported: non-ASCII ECSV version line".into()); }
            return Err(no_header);
        }
    }
    let yaml = dedent(&lines);
    let header = match crate::pyyaml_load::astropy_table_load_str(&yaml) {
        Ok(h) => h,
        Err(e) if e.starts_with("Unsupported") => return Err(e),
        Err(_) => return Err("InconsistentTableError: unable to parse yaml in meta header".into()),
    };
    let hd = match &header { PyVal::Dict(d) => d.clone(), _ => return Err("Unsupported: ECSV YAML header is not a mapping".into()) };
    let meta = match dict_get(&hd, "meta") {
        None => vec![],
        Some(PyVal::Dict(m)) => m.clone(),
        Some(_) => return Err("Unsupported: ECSV meta that is not a mapping".into()),
    };
    if meta.iter().any(|(k, _)| matches!(k, PyVal::Str(s) if s == "__serialized_columns__")) {
        return Err("Unsupported: ECSV serialized (mixin) columns".into());
    }
    let mut delim = ' ';
    if let Some(d) = dict_get(&hd, "delimiter") {
        match d { PyVal::Str(s) if s == " " || s == "," => delim = s.chars().next().unwrap(),
                  _ => return Err("ValueError: only space and comma are allowed for delimiter in ECSV format".into()) }
    }
    let dt = match dict_get(&hd, "datatype") { Some(PyVal::List(v)) => v.clone(), Some(_) => return Err("Unsupported: ECSV datatype that is not a list".into()),
                                               None => return Err("KeyError: 'datatype'".into()) };
    let mut names = Vec::new();
    let mut kinds = Vec::new();
    for x in &dt {
        let d = match x { PyVal::Dict(d) => d, _ => return Err("Unsupported: ECSV column descriptor that is not a mapping".into()) };
        let name = match dict_get(d, "name") { Some(PyVal::Str(s)) => s.clone(), Some(_) => return Err("Unsupported: non-string ECSV column name".into()),
                                                None => return Err("KeyError: 'name'".into()) };
        if dict_get(d, "subtype").is_some() { return Err("Unsupported: ECSV subtype columns".into()); }
        let kind = match dict_get(d, "datatype") { Some(PyVal::Str(s)) => s.clone(), Some(_) => return Err("Unsupported: non-string ECSV datatype".into()),
                                                   None => return Err("KeyError: 'datatype'".into()) };
        if !matches!(kind.as_str(), "bool" | "int64" | "float64" | "float32" | "string") {
            return Err(format!("Unsupported: ECSV datatype {kind}"));
        }
        names.push(name);
        kinds.push(kind);
    }
    // header_cols = {x['name']: x}: a repeated name keeps the last descriptor
    for (i, n) in names.iter().enumerate() {
        if let Some(j) = names.iter().rposition(|m| m == n) { if j != i { return Err("Unsupported: duplicate ECSV column names".into()); } }
    }
    // data lines (BasicData.process_lines), the first being the column-name line
    let data: Vec<String> = raw.iter().filter(|x| !py_strip(x).is_empty() && comment_match(x).is_none()).cloned().collect();
    let prep = |l: &String| format!("{}\n", py_strip(l));
    let header_names: Vec<String> = match data.first() {
        Some(l) => csv_rows(&[prep(l)], delim)?.into_iter().next().unwrap_or_default(),
        None => vec![],
    };
    if header_names != names {
        return Err(format!("InconsistentTableError: column names from ECSV header {} do not match names from header line of CSV data {}", repr_list(&names), repr_list(&header_names)));
    }
    let body: Vec<String> = data.iter().skip(1).map(prep).collect();
    let rows = csv_rows(&body, delim)?;
    let nc = names.len();
    let mut str_vals: Vec<Vec<String>> = vec![Vec::with_capacity(rows.len()); nc];
    for (i, r) in rows.iter().enumerate() {
        let r: Vec<String> = r.iter().map(|v| v.trim_matches([' ', '\t']).to_string()).collect();
        if r.len() != nc {
            return Err(format!("InconsistentTableError: Number of header columns ({nc}) inconsistent with data columns ({}) at data line {i}\nHeader values: {}\nData values: {}",
                               r.len(), repr_list(&names), repr_list(&r)));
        }
        for (c, v) in r.into_iter().enumerate() { str_vals[c].push(v); }
    }
    let mut cols = Vec::with_capacity(nc);
    for (c, mut vals) in str_vals.into_iter().enumerate() {
        let mask: Vec<bool> = vals.iter().map(|v| v.is_empty()).collect();
        for v in vals.iter_mut() { if v.is_empty() { *v = "0".into(); } }
        let fail = |e: String| if e.starts_with("Unsupported") { e } else {
            let msg = e.split_once(": ").filter(|(t, _)| t.ends_with("Error")).map_or(e.as_str(), |(_, m)| m).to_string();
            format!("ValueError: column {} failed to convert: {msg}", py_repr_string(&names[c]).unwrap_or_default())
        };
        let data = match kinds[c].as_str() {
            "bool" => EData::Bool(bool_convert(&vals).map_err(fail)?),
            "int64" => EData::I64(vals.iter().map(|v| py_int(v)).collect::<Result<_, _>>().map_err(fail)?),
            "float64" => EData::F64(vals.iter().map(|v| py_float(v)).collect::<Result<_, _>>().map_err(fail)?),
            "float32" => EData::F32(vals.iter().map(|v| py_float(v).map(|x| x as f32)).collect::<Result<_, _>>().map_err(fail)?),
            _ => EData::Str(vals),
        };
        let any = mask.iter().any(|&m| m);
        cols.push(ECol { name: names[c].clone(), data, mask: if any { Some(mask) } else { None } });
    }
    Ok(ETable { cols, meta })
}
