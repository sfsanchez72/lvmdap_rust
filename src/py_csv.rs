//! Python 3.12 `csv` module with the default `excel` dialect (delimiter ',', quotechar '"', doublequote, no
//! escapechar, skipinitialspace False, strict False, QUOTE_MINIMAL, lineterminator "\r\n"), plus the `DictReader` and
//! `DictWriter` semantics LVM-DAP relies on. Replicated from CPython `Modules/_csv.c` and `Lib/csv.py`:
//!
//! - lines come from a text file opened with `newline=''`: split after "\n", "\r" or "\r\n", endings kept;
//! - reader state machine START_RECORD / START_FIELD / IN_FIELD / IN_QUOTED_FIELD / QUOTE_IN_QUOTED_FIELD /
//!   EAT_CRNL, with an end-of-line event after each line (NUL is an ordinary character since 3.11);
//! - at end of input a pending record is kept only when the current field is non-empty or a quoted field is open;
//! - fields longer than `field_size_limit()` (131072) raise `_csv.Error` (reported as `Error: field larger than field limit (131072)`, the class `__name__`);
//! - DictReader: first row = fieldnames (None for empty input), blank rows skipped, missing values None, extra values
//!   under the key None, duplicate fieldnames keep the last value;
//! - writer: a field is quoted when it contains ',', '"', '\r' or '\n'; quotes are doubled; a record made of one
//!   empty field is written as `""`.

/// A DictReader row: (key, value) in insertion order. Key None holds the extra values (restkey).
#[derive(Clone, Debug, PartialEq)]
pub struct DictRow {
    pub items: Vec<(Option<String>, RowVal)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RowVal { Str(String), None, List(Vec<String>) }

impl DictRow {
    pub fn get(&self, key: &str) -> Option<&RowVal> {
        self.items.iter().find(|(k, _)| k.as_deref() == Some(key)).map(|(_, v)| v)
    }
    /// `d[key] = value` (an existing key keeps its position).
    pub fn set(&mut self, key: Option<&str>, value: RowVal) {
        match self.items.iter_mut().find(|(k, _)| k.as_deref() == key) {
            Some(e) => e.1 = value,
            None => self.items.push((key.map(str::to_string), value)),
        }
    }
}

pub const FIELD_LIMIT: usize = 131072;

/// Lines of a file read with `newline=''` (endings kept).
pub fn split_lines_keepends(text: &str) -> Vec<&str> {
    let b = text.as_bytes();
    let (mut out, mut start, mut i) = (Vec::new(), 0, 0);
    while i < b.len() {
        if b[i] == b'\n' || b[i] == b'\r' {
            let end = if b[i] == b'\r' && i + 1 < b.len() && b[i + 1] == b'\n' { i + 2 } else { i + 1 };
            out.push(&text[start..end]);
            start = end;
            i = end;
        } else {
            i += 1;
        }
    }
    if start < b.len() { out.push(&text[start..]); }
    out
}

#[derive(Clone, Copy, PartialEq)]
enum St { StartRecord, StartField, EscapedChar, InField, InQuoted, QuoteInQuoted, EatCrnl }

/// `csv.reader(lines)`: every record, or `_csv.Error: <message>`.
pub fn read_records(lines: &[&str]) -> Result<Vec<Vec<String>>, String> {
    let mut out = Vec::new();
    let mut li = 0;
    loop {
        // Reader_iternext: one record
        let mut fields: Vec<String> = Vec::new();
        let mut field: Vec<char> = Vec::new();
        let mut st = St::StartRecord;
        let save = |fields: &mut Vec<String>, field: &mut Vec<char>| { fields.push(field.iter().collect()); field.clear(); };
        loop {
            if li >= lines.len() {
                if !field.is_empty() || st == St::InQuoted {
                    save(&mut fields, &mut field);
                    out.push(fields);
                }
                return Ok(out);
            }
            let line = lines[li];
            li += 1;
            // characters then the end-of-line event (None)
            for c in line.chars().map(Some).chain(std::iter::once(None)) {
                let eol = c.is_none();
                let ch = c.unwrap_or('\0');
                let nl = !eol && (ch == '\n' || ch == '\r');
                let mut add = |field: &mut Vec<char>, x: char| -> Result<(), String> {
                    if field.len() >= FIELD_LIMIT { return Err(format!("Error: field larger than field limit ({FIELD_LIMIT})")); }
                    field.push(x);
                    Ok(())
                };
                match st {
                    St::StartRecord => {
                        if eol { /* empty line: record [] */ }
                        else if nl { st = St::EatCrnl; }
                        else {
                            st = St::StartField;
                            // fall through to START_FIELD
                            if ch == '"' { st = St::InQuoted; }
                            else if ch == ',' { save(&mut fields, &mut field); }
                            else { add(&mut field, ch)?; st = St::InField; }
                        }
                    }
                    St::StartField => {
                        if eol || nl { save(&mut fields, &mut field); st = if eol { St::StartRecord } else { St::EatCrnl }; }
                        else if ch == '"' { st = St::InQuoted; }
                        else if ch == ',' { save(&mut fields, &mut field); }
                        else { add(&mut field, ch)?; st = St::InField; }
                    }
                    St::EscapedChar => unreachable!(),
                    St::InField => {
                        if eol || nl { save(&mut fields, &mut field); st = if eol { St::StartRecord } else { St::EatCrnl }; }
                        else if ch == ',' { save(&mut fields, &mut field); st = St::StartField; }
                        else { add(&mut field, ch)?; }
                    }
                    St::InQuoted => {
                        if eol { /* newline inside quotes: keep reading */ }
                        else if ch == '"' { st = St::QuoteInQuoted; }
                        else { add(&mut field, ch)?; }
                    }
                    St::QuoteInQuoted => {
                        if !eol && ch == '"' { add(&mut field, ch)?; st = St::InQuoted; }
                        else if !eol && ch == ',' { save(&mut fields, &mut field); st = St::StartField; }
                        else if eol || nl { save(&mut fields, &mut field); st = if eol { St::StartRecord } else { St::EatCrnl }; }
                        else { add(&mut field, ch)?; st = St::InField; }
                    }
                    St::EatCrnl => {
                        if nl {}
                        else if eol { st = St::StartRecord; }
                        else { return Err("Error: new-line character seen in unquoted field - do you need to open the file with newline=''?".into()); }
                    }
                }
            }
            if st == St::StartRecord { break; }
        }
        out.push(fields);
    }
}

/// `csv.DictReader(lines)`: (fieldnames, rows).
pub fn dict_reader(lines: &[&str]) -> Result<(Option<Vec<String>>, Vec<DictRow>), String> {
    let records = read_records(lines)?;
    let mut it = records.into_iter();
    let Some(names) = it.next() else { return Ok((None, vec![])) };
    let mut rows = Vec::new();
    for rec in it {
        if rec.is_empty() { continue; }
        let mut d = DictRow { items: vec![] };
        for (k, v) in names.iter().zip(&rec) { d.set(Some(k), RowVal::Str(v.clone())); }
        if names.len() < rec.len() {
            d.set(None, RowVal::List(rec[names.len()..].to_vec()));
        } else if names.len() > rec.len() {
            for k in &names[rec.len()..] { d.set(Some(k), RowVal::None); }
        }
        rows.push(d);
    }
    Ok((Some(names), rows))
}

/// `csv.writer(...).writerow(fields)` text (fields already converted with `str`; None written as '').
pub fn format_record(fields: &[String]) -> String {
    let mut out = String::new();
    for (i, f) in fields.iter().enumerate() {
        if i > 0 { out.push(','); }
        if f.contains([',', '"', '\r', '\n']) {
            out.push('"');
            out.push_str(&f.replace('"', "\"\""));
            out.push('"');
        } else {
            out.push_str(f);
        }
    }
    if fields.len() == 1 && fields[0].is_empty() { out = "\"\"".into(); }
    out.push_str("\r\n");
    out
}

/// `DictWriter(f, fieldnames)._dict_to_list(row)` with extrasaction='raise' and restval ''.
/// Wrong keys in a set difference: a single wrong key is reported exactly; several are refused (Python's set order
/// depends on string hash randomisation).
pub fn dict_to_list(fieldnames: &[String], row: &DictRow) -> Result<Vec<String>, String> {
    let wrong: Vec<String> = row.items.iter().filter(|(k, _)| k.as_ref().is_none_or(|k| !fieldnames.contains(k)))
        .map(|(k, _)| match k { None => "None".to_string(), Some(k) => crate::pyyaml_dump::py_repr_string(k).unwrap_or_default() })
        .collect();
    if wrong.len() == 1 {
        return Err(format!("ValueError: dict contains fields not in fieldnames: {}", wrong[0]));
    }
    if wrong.len() > 1 {
        return Err("Unsupported: several fields not in fieldnames (Python set order is hash-randomised)".into());
    }
    Ok(fieldnames.iter().map(|k| match row.get(k) {
        Some(RowVal::Str(s)) => s.clone(),
        Some(RowVal::None) | None => String::new(),
        Some(RowVal::List(_)) => unreachable!(),
    }).collect())
}
