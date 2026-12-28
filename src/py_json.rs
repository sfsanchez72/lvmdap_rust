//! CPython 3.12 `json.loads(str)` with the default decoder (the C scanner of `_json.c`: `scan_once_unicode`,
//! `scanstring_unicode` with `strict=True`, `_parse_object_unicode`, `_parse_array_unicode`, `_match_number_unicode`),
//! returning `PyVal` values. Errors are `JSONDecodeError: <msg>: line L column C (char P)`, positions in code points.
//!
//! Refused as `Unsupported`: integers outside i64 (Python makes a big int), strings holding a lone surrogate (not
//! representable in a Rust `String`) and nesting deeper than 200 (Python raises RecursionError near its C recursion
//! limit).

use crate::pyyaml_dump::PyVal;

const MAX_DEPTH: usize = 200;

enum E { Stop(usize), Err(String), Raised(&'static str, usize) }

struct Doc<'a> { s: &'a [char] }

fn json_error(msg: &str, s: &[char], pos: usize) -> String {
    let lineno = s[..pos].iter().filter(|&&c| c == '\n').count() + 1;
    let colno = match s[..pos].iter().rposition(|&c| c == '\n') { Some(i) => pos - i, None => pos + 1 };
    format!("JSONDecodeError: {msg}: line {lineno} column {colno} (char {pos})")
}

fn ws(s: &[char], mut i: usize) -> usize {
    while i < s.len() && matches!(s[i], ' ' | '\t' | '\n' | '\r') { i += 1; }
    i
}

impl Doc<'_> {
    fn scanstring(&self, mut end: usize) -> Result<(String, usize), E> {
        let s = self.s;
        let len = s.len();
        let begin = end - 1;
        let mut out = String::new();
        loop {
            let mut next = end;
            let mut c = '\0';
            while next < len {
                c = s[next];
                if c == '"' || c == '\\' { break; }
                if (c as u32) <= 0x1f { return Err(E::Raised("Invalid control character at", next)); }
                next += 1;
            }
            if next >= len || !(c == '"' || c == '\\') { return Err(E::Raised("Unterminated string starting at", begin)); }
            out.extend(&s[end..next]);
            next += 1;
            if c == '"' { end = next; break; }
            if next == len { return Err(E::Raised("Unterminated string starting at", begin)); }
            let c = s[next];
            if c != 'u' {
                end = next + 1;
                let v = match c { '"' => '"', '\\' => '\\', '/' => '/', 'b' => '\u{8}', 'f' => '\u{c}', 'n' => '\n',
                                  'r' => '\r', 't' => '\t', _ => return Err(E::Raised("Invalid \\escape", end - 2)) };
                out.push(v);
                continue;
            }
            next += 1;
            end = next + 4;
            if end >= len { return Err(E::Raised("Invalid \\uXXXX escape", next - 1)); }
            let hex4 = |from: usize, end: usize| -> Result<u32, E> {
                let mut v = 0u32;
                for &d in &s[from..from + 4] {
                    v = (v << 4) | d.to_digit(16).ok_or(E::Raised("Invalid \\uXXXX escape", end - 5))?;
                }
                Ok(v)
            };
            let mut cp = hex4(next, end)?;
            if (0xd800..=0xdbff).contains(&cp) && end + 6 < len && s[end] == '\\' && s[end + 1] == 'u' {
                let end2 = end + 6;
                let c2 = hex4(end + 2, end2)?;
                if (0xdc00..=0xdfff).contains(&c2) {
                    cp = 0x10000 + (((cp - 0xd800) << 10) | (c2 - 0xdc00));
                    end = end2;
                }
            }
            match char::from_u32(cp) {
                Some(ch) => out.push(ch),
                None => return Err(E::Err("Unsupported: json string with a lone surrogate".into())),
            }
        }
        Ok((out, end))
    }

    fn number(&self, start: usize) -> Result<(PyVal, usize), E> {
        let s = self.s;
        let len = s.len();
        let mut idx = start;
        if idx < len && s[idx] == '-' {
            idx += 1;
            if idx >= len { return Err(E::Stop(start)); }
        }
        if idx < len && ('1'..='9').contains(&s[idx]) {
            idx += 1;
            while idx < len && s[idx].is_ascii_digit() { idx += 1; }
        } else if idx < len && s[idx] == '0' {
            idx += 1;
        } else {
            return Err(E::Stop(start));
        }
        let mut is_float = false;
        if idx + 1 < len && s[idx] == '.' && s[idx + 1].is_ascii_digit() {
            is_float = true;
            idx += 2;
            while idx < len && s[idx].is_ascii_digit() { idx += 1; }
        }
        if idx < len && (s[idx] == 'e' || s[idx] == 'E') {
            let e_start = idx;
            idx += 1;
            if idx < len && (s[idx] == '-' || s[idx] == '+') { idx += 1; }
            let d0 = idx;
            while idx < len && s[idx].is_ascii_digit() { idx += 1; }
            if idx > d0 { is_float = true; } else { idx = e_start; }
        }
        let text: String = s[start..idx].iter().collect();
        let v = if is_float {
            PyVal::Float(text.parse::<f64>().expect("JSON float syntax"))
        } else {
            PyVal::Int(text.parse::<i64>().map_err(|_| E::Err(format!("Unsupported: json integer {text} outside i64")))?)
        };
        Ok((v, idx))
    }

    fn scan_once(&self, idx: usize, depth: usize) -> Result<(PyVal, usize), E> {
        let s = self.s;
        let len = s.len();
        if idx >= len { return Err(E::Stop(idx)); }
        let lit = |w: &str| { let w: Vec<char> = w.chars().collect(); idx + w.len() <= len && s[idx..idx + w.len()] == w[..] };
        match s[idx] {
            '"' => { let (v, e) = self.scanstring(idx + 1)?; return Ok((PyVal::Str(v), e)); }
            '{' => return self.object(idx + 1, depth + 1),
            '[' => return self.array(idx + 1, depth + 1),
            'n' if lit("null") => return Ok((PyVal::None, idx + 4)),
            't' if lit("true") => return Ok((PyVal::Bool(true), idx + 4)),
            'f' if lit("false") => return Ok((PyVal::Bool(false), idx + 5)),
            'N' if lit("NaN") => return Ok((PyVal::Float(f64::NAN), idx + 3)),
            'I' if lit("Infinity") => return Ok((PyVal::Float(f64::INFINITY), idx + 8)),
            '-' if lit("-Infinity") => return Ok((PyVal::Float(f64::NEG_INFINITY), idx + 9)),
            _ => {}
        }
        self.number(idx)
    }

    fn object(&self, start: usize, depth: usize) -> Result<(PyVal, usize), E> {
        if depth > MAX_DEPTH { return Err(E::Err("Unsupported: json nesting deeper than 200".into())); }
        let s = self.s;
        let len = s.len();
        let mut d: Vec<(PyVal, PyVal)> = vec![];
        let mut idx = ws(s, start);
        if idx < len && s[idx] == '}' { return Ok((PyVal::Dict(d), idx + 1)); }
        loop {
            if idx >= len || s[idx] != '"' { return Err(E::Raised("Expecting property name enclosed in double quotes", idx)); }
            let (key, next) = self.scanstring(idx + 1)?;
            idx = ws(s, next);
            if idx >= len || s[idx] != ':' { return Err(E::Raised("Expecting ':' delimiter", idx)); }
            idx = ws(s, idx + 1);
            let (val, next) = self.scan_once(idx, depth)?;
            // dict(pairs): a repeated key keeps its first position and takes the last value
            match d.iter_mut().find(|(k, _)| matches!(k, PyVal::Str(x) if *x == key)) {
                Some(e) => e.1 = val,
                None => d.push((PyVal::Str(key), val)),
            }
            idx = ws(s, next);
            if idx < len && s[idx] == '}' { return Ok((PyVal::Dict(d), idx + 1)); }
            if idx >= len || s[idx] != ',' { return Err(E::Raised("Expecting ',' delimiter", idx)); }
            idx = ws(s, idx + 1);
        }
    }

    fn array(&self, start: usize, depth: usize) -> Result<(PyVal, usize), E> {
        if depth > MAX_DEPTH { return Err(E::Err("Unsupported: json nesting deeper than 200".into())); }
        let s = self.s;
        let len = s.len();
        let mut v = vec![];
        let mut idx = ws(s, start);
        if idx < len && s[idx] == ']' { return Ok((PyVal::List(v), idx + 1)); }
        if idx >= len { return Err(E::Stop(idx)); }
        loop {
            let (val, next) = self.scan_once(idx, depth)?;
            v.push(val);
            idx = ws(s, next);
            if idx < len && s[idx] == ']' { return Ok((PyVal::List(v), idx + 1)); }
            if idx >= len || s[idx] != ',' { return Err(E::Raised("Expecting ',' delimiter", idx)); }
            idx = ws(s, idx + 1);
            if idx >= len { return Err(E::Stop(idx)); }
        }
    }
}

/// `json.loads(text)`.
pub fn loads(text: &str) -> Result<PyVal, String> {
    let s: Vec<char> = text.chars().collect();
    if s.first() == Some(&'\u{feff}') { return Err(json_error("Unexpected UTF-8 BOM (decode using utf-8-sig)", &s, 0)); }
    let doc = Doc { s: &s };
    let fail = |e: E| match e {
        E::Stop(p) => json_error("Expecting value", &s, p),
        E::Raised(m, p) => json_error(m, &s, p),
        E::Err(m) => m,
    };
    let (obj, end) = doc.scan_once(ws(&s, 0), 0).map_err(fail)?;
    let end = ws(&s, end);
    if end != s.len() { return Err(json_error("Extra data", &s, end)); }
    Ok(obj)
}

fn encode_str_ascii(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""), '\\' => out.push_str("\\\\"), '\n' => out.push_str("\\n"), '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"), '\u{8}' => out.push_str("\\b"), '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) { out.push_str(&format!("\\u{:04x}", u)); }
            }
        }
    }
    out.push('"');
}

fn dump_into(v: &PyVal, allow_nan: bool, out: &mut String) -> Result<(), String> {
    match v {
        PyVal::None => out.push_str("null"),
        PyVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        PyVal::Int(i) => out.push_str(&i.to_string()),
        PyVal::Float(f) => {
            if !f.is_finite() {
                let r = if f.is_nan() { "nan" } else if *f > 0.0 { "inf" } else { "-inf" };
                if !allow_nan { return Err(format!("ValueError: Out of range float values are not JSON compliant: {r}")); }
                out.push_str(if f.is_nan() { "NaN" } else if *f > 0.0 { "Infinity" } else { "-Infinity" });
            } else {
                out.push_str(&crate::npcompat::py_repr_f64(*f));
            }
        }
        PyVal::Str(s) => encode_str_ascii(s, out),
        PyVal::List(l) | PyVal::Tuple(l) => {
            out.push('[');
            for (i, x) in l.iter().enumerate() { if i > 0 { out.push_str(", "); } dump_into(x, allow_nan, out)?; }
            out.push(']');
        }
        PyVal::Dict(d) => {
            out.push('{');
            for (i, (k, x)) in d.iter().enumerate() {
                if i > 0 { out.push_str(", "); }
                match k { PyVal::Str(s) => encode_str_ascii(s, out), _ => return Err("Unsupported: json.dumps of a non-str key".into()) }
                out.push_str(": ");
                dump_into(x, allow_nan, out)?;
            }
            out.push('}');
        }
        _ => return Err("Unsupported: json.dumps of this value type".into()),
    }
    Ok(())
}

/// `json.dumps(value, allow_nan=allow_nan)` with the default separators and `ensure_ascii=True` (C encoder).
pub fn dumps(v: &PyVal, allow_nan: bool) -> Result<String, String> {
    let mut out = String::new();
    dump_into(v, allow_nan, &mut out)?;
    Ok(out)
}
