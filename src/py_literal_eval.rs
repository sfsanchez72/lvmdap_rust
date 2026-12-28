//! CPython 3.12 `ast.literal_eval(s)` for the literal forms the YAML editor receives.
//!
//! Result: `Ok(Some(v))` when Python returns `v`; `Ok(None)` when Python raises (any `SyntaxError`/`ValueError`/
//! `TypeError`; `parse_value` swallows them all); `Err("Unsupported: ...")` when Python may *succeed* with an object
//! this port does not model (complex numbers, bytes, sets, Ellipsis, `\N{...}`, r/b/f string prefixes, line
//! continuations, tuple dict keys, integers outside i64, lone surrogates).
use crate::pyyaml_dump::{py_key_equal, PyVal};

type R<T> = Result<Option<T>, String>;

fn unsup(what: &str) -> String { format!("Unsupported: ast.literal_eval of {what} not modelled") }

struct P<'a> { s: &'a [char], i: usize }

impl<'a> P<'a> {
    fn ws(&mut self, depth: usize) -> Result<(), String> {
        while self.i < self.s.len() {
            let c = self.s[self.i];
            if c == ' ' || c == '\t' || c == '\x0c' || (depth > 0 && (c == '\n' || c == '\r')) { self.i += 1; }
            else if c == '#' { while self.i < self.s.len() && self.s[self.i] != '\n' && self.s[self.i] != '\r' { self.i += 1; } }
            else if c == '\\' { return Err(unsup("a line continuation")); }
            else { break; }
        }
        Ok(())
    }
    fn peek(&self) -> Option<char> { self.s.get(self.i).copied() }

    /// expression list: `a`, or `a, b, ...` (a tuple).
    fn exprlist(&mut self, depth: usize) -> R<(PyVal, bool)> {
        let Some(first) = self.expr(depth)? else { return Ok(None) };
        self.ws(depth)?;
        if self.peek() != Some(',') { return Ok(Some((first, false))); }
        let mut items = vec![first];
        while self.peek() == Some(',') {
            self.i += 1;
            self.ws(depth)?;
            match self.peek() {
                None | Some(')') | Some(']') | Some('}') => break,
                _ => {}
            }
            let Some(v) = self.expr(depth)? else { return Ok(None) };
            items.push(v);
            self.ws(depth)?;
        }
        Ok(Some((PyVal::Tuple(items), true)))
    }

    /// One expression: an optional single unary sign on a numeric constant, then a primary. A following binary
    /// `+`/`-` is only valid for complex literals (refused); any other operator fails.
    fn expr(&mut self, depth: usize) -> R<PyVal> {
        self.ws(depth)?;
        let mut signs = vec![];
        while let Some(c @ ('+' | '-')) = self.peek() { signs.push(c); self.i += 1; self.ws(depth)?; }
        let Some((v, is_const)) = self.primary(depth)? else { return Ok(None) };
        let v = match signs.len() {
            0 => v,
            1 => {
                if !is_const { return Ok(None); }
                match v {
                    PyVal::Int(i) => if signs[0] == '-' { PyVal::Int(i.checked_neg().ok_or_else(|| unsup("an integer outside i64"))?) } else { PyVal::Int(i) },
                    PyVal::Float(f) => PyVal::Float(if signs[0] == '-' { -f } else { f }),
                    _ => return Ok(None),
                }
            }
            _ => return Ok(None),
        };
        self.ws(depth)?;
        match self.peek() {
            None | Some(',') | Some(')') | Some(']') | Some('}') | Some(':') => Ok(Some(v)),
            Some('+') | Some('-') => {
                // valid only as `real +/- imaginary`; an imaginary literal later means Python may succeed
                if self.s[self.i..].iter().any(|c| *c == 'j' || *c == 'J') { Err(unsup("a complex expression")) } else { Ok(None) }
            }
            _ => Ok(None),
        }
    }

    /// Returns the value and whether it is a bare numeric Constant (for the unary rule).
    fn primary(&mut self, depth: usize) -> R<(PyVal, bool)> {
        let Some(c) = self.peek() else { return Ok(None) };
        match c {
            '(' => {
                self.i += 1;
                self.ws(depth + 1)?;
                if self.peek() == Some(')') { self.i += 1; return Ok(Some((PyVal::Tuple(vec![]), false))); }
                let Some((v, tuple)) = self.exprlist(depth + 1)? else { return Ok(None) };
                self.ws(depth + 1)?;
                if self.peek() != Some(')') { return Ok(None); }
                self.i += 1;
                let numeric = !tuple && matches!(v, PyVal::Int(_) | PyVal::Float(_));
                Ok(Some((v, numeric)))
            }
            '[' => {
                self.i += 1;
                let mut items = vec![];
                loop {
                    self.ws(depth + 1)?;
                    if self.peek() == Some(']') { self.i += 1; break; }
                    let Some(v) = self.expr(depth + 1)? else { return Ok(None) };
                    items.push(v);
                    self.ws(depth + 1)?;
                    match self.peek() { Some(',') => { self.i += 1; } Some(']') => { self.i += 1; break; } _ => return Ok(None) }
                }
                Ok(Some((PyVal::List(items), false)))
            }
            '{' => {
                self.i += 1;
                self.ws(depth + 1)?;
                if self.peek() == Some('}') { self.i += 1; return Ok(Some((PyVal::Dict(vec![]), false))); }
                let mut pairs: Vec<(PyVal, PyVal)> = vec![];
                loop {
                    self.ws(depth + 1)?;
                    if self.peek() == Some('}') { self.i += 1; break; }
                    let Some(k) = self.expr(depth + 1)? else { return Ok(None) };
                    self.ws(depth + 1)?;
                    if self.peek() != Some(':') {
                        // `{a, b}` is a set display
                        return if matches!(self.peek(), Some(',') | Some('}')) && pairs.is_empty() { Err(unsup("a set")) } else { Ok(None) };
                    }
                    self.i += 1;
                    let Some(v) = self.expr(depth + 1)? else { return Ok(None) };
                    pairs.push((k, v));
                    self.ws(depth + 1)?;
                    match self.peek() { Some(',') => { self.i += 1; } Some('}') => { self.i += 1; break; } _ => return Ok(None) }
                }
                let mut d: Vec<(PyVal, PyVal)> = vec![];
                for (k, v) in pairs {
                    match &k {
                        PyVal::List(_) | PyVal::Dict(_) => return Ok(None), // TypeError: unhashable
                        PyVal::Tuple(_) => return Err(unsup("a tuple dict key")),
                        _ => {}
                    }
                    match d.iter().position(|(kk, _)| py_key_equal(kk, &k)) { Some(p) => d[p].1 = v, None => d.push((k, v)) }
                }
                Ok(Some((PyVal::Dict(d), false)))
            }
            '\'' | '"' => self.strings(depth),
            '.' if self.s.get(self.i + 1).is_some_and(|d| d.is_ascii_digit()) => self.number(),
            '.' if self.s[self.i..].starts_with(&['.', '.', '.']) => Err(unsup("Ellipsis")),
            d if d.is_ascii_digit() => self.number(),
            a if a.is_alphabetic() || a == '_' => {
                let st = self.i;
                while self.peek().is_some_and(|c| c.is_alphanumeric() || c == '_') { self.i += 1; }
                let word: String = self.s[st..self.i].iter().collect();
                if self.peek().is_some_and(|c| c == '\'' || c == '"') && word.len() <= 2
                    && word.chars().all(|c| "rRbBuUfF".contains(c)) {
                    // u'' is an ordinary str literal; r/b/f prefixes are not modelled
                    if word == "u" || word == "U" { return self.strings(depth); }
                    return Err(unsup("a prefixed string"));
                }
                match word.as_str() {
                    "None" => Ok(Some((PyVal::None, false))),
                    "True" => Ok(Some((PyVal::Bool(true), false))),
                    "False" => Ok(Some((PyVal::Bool(false), false))),
                    "set" => { self.ws(depth)?; if self.peek() == Some('(') { Err(unsup("set()")) } else { Ok(None) } }
                    _ => Ok(None),
                }
            }
            _ => Ok(None),
        }
    }

    /// Adjacent string literals concatenate (an optional `u` prefix on later parts is the same literal kind).
    fn strings(&mut self, depth: usize) -> R<(PyVal, bool)> {
        let mut out = String::new();
        loop {
            let Some(part) = self.string()? else { return Ok(None) };
            out.push_str(&part);
            self.ws(depth)?;
            match self.peek() {
                Some('\'') | Some('"') => continue,
                Some(c) if "rRbBuUfF".contains(c) => {
                    let w: String = self.s[self.i..].iter().take_while(|c| c.is_alphanumeric() || **c == '_').collect();
                    if w.len() <= 2 && self.s.get(self.i + w.chars().count()).is_some_and(|c| *c == '\'' || *c == '"') {
                        if w == "u" || w == "U" { self.i += 1; continue; }
                        return Err(unsup("a prefixed string"));
                    }
                    break;
                }
                _ => break,
            }
        }
        Ok(Some((PyVal::Str(out), false)))
    }

    fn number(&mut self) -> R<(PyVal, bool)> {
        let st = self.i;
        let s = self.s;
        let digits = |p: &mut usize, ok: &dyn Fn(char) -> bool| -> bool {
            // digit (_? digit)*
            if !(*p < s.len() && ok(s[*p])) { return false; }
            *p += 1;
            loop {
                if *p < s.len() && ok(s[*p]) { *p += 1; continue; }
                if *p + 1 < s.len() && s[*p] == '_' && ok(s[*p + 1]) { *p += 2; continue; }
                break;
            }
            true
        };
        let mut p = self.i;
        let mut is_float = false;
        let lower = |c: char| c.to_ascii_lowercase();
        let radix = if s[p] == '0' && p + 1 < s.len() && "xXoObB".contains(s[p + 1]) {
            let r = match lower(s[p + 1]) { 'x' => 16, 'o' => 8, _ => 2 };
            p += 2;
            if p < s.len() && s[p] == '_' { p += 1; }
            if !digits(&mut p, &|c: char| c.is_digit(r)) { return Ok(None); }
            r
        } else {
            if s[p] != '.' { digits(&mut p, &|c: char| c.is_ascii_digit()); }
            if p < s.len() && s[p] == '.' {
                is_float = true;
                p += 1;
                if p < s.len() && s[p].is_ascii_digit() { digits(&mut p, &|c: char| c.is_ascii_digit()); }
            }
            if p < s.len() && (s[p] == 'e' || s[p] == 'E') {
                let mut q = p + 1;
                if q < s.len() && (s[q] == '+' || s[q] == '-') { q += 1; }
                if digits(&mut q, &|c: char| c.is_ascii_digit()) { is_float = true; p = q; }
            }
            10
        };
        if p < s.len() && (s[p] == 'j' || s[p] == 'J') { return Err(unsup("an imaginary literal")); }
        if p < s.len() && (s[p].is_alphanumeric() || s[p] == '_' || (s[p] == '.' && !is_float && radix != 10)) { return Ok(None); }
        let text: String = s[st..p].iter().filter(|&&c| c != '_').collect();
        self.i = p;
        if is_float {
            return Ok(Some((PyVal::Float(text.parse::<f64>().map_err(|_| unsup("a float literal"))?), true)));
        }
        let body = if radix == 10 { text.as_str() } else { &text[2..] };
        if radix == 10 && body.len() > 1 && body.starts_with('0') && body.chars().any(|c| c != '0') { return Ok(None); } // leading zeros
        let v = i64::from_str_radix(body, radix).map_err(|_| unsup("an integer outside i64"))?;
        Ok(Some((PyVal::Int(v), true)))
    }

    fn string(&mut self) -> R<String> {
        let q = self.s[self.i];
        let triple = self.s[self.i..].starts_with(&[q, q, q]);
        self.i += if triple { 3 } else { 1 };
        let mut out = String::new();
        loop {
            let Some(c) = self.peek() else { return Ok(None) };
            if triple && self.s[self.i..].starts_with(&[q, q, q]) { self.i += 3; return Ok(Some(out)); }
            self.i += 1;
            if c == q && !triple { return Ok(Some(out)); }
            if c == '\r' && triple { if self.peek() == Some('\n') { self.i += 1; } out.push('\n'); continue; }
            if (c == '\n' || c == '\r') && !triple { return Ok(None); }
            if c != '\\' { out.push(c); continue; }
            let Some(e) = self.peek() else { return Ok(None) };
            self.i += 1;
            match e {
                '\n' => {}
                '\r' => { if self.peek() == Some('\n') { self.i += 1; } }
                '\\' => out.push('\\'), '\'' => out.push('\''), '"' => out.push('"'), 'a' => out.push('\x07'), 'b' => out.push('\x08'),
                'f' => out.push('\x0c'), 'n' => out.push('\n'), 'r' => out.push('\r'), 't' => out.push('\t'), 'v' => out.push('\x0b'),
                '0'..='7' => {
                    let mut v = e.to_digit(8).unwrap();
                    for _ in 0..2 { match self.peek() { Some(d @ '0'..='7') => { v = v * 8 + d.to_digit(8).unwrap(); self.i += 1; } _ => break } }
                    out.push(char::from_u32(v).unwrap());
                }
                'x' | 'u' | 'U' => {
                    let n = match e { 'x' => 2, 'u' => 4, _ => 8 };
                    if self.i + n > self.s.len() || !self.s[self.i..self.i + n].iter().all(|c| c.is_ascii_hexdigit()) { return Ok(None); }
                    let v = u32::from_str_radix(&self.s[self.i..self.i + n].iter().collect::<String>(), 16).unwrap();
                    self.i += n;
                    if v > 0x10ffff { return Ok(None); }
                    out.push(char::from_u32(v).ok_or_else(|| unsup("a lone surrogate"))?);
                }
                'N' => return Err(unsup("a \\N{...} escape")),
                other => { out.push('\\'); out.push(other); }
            }
        }
    }
}

/// `ast.literal_eval(s)` (see the module documentation for the three outcomes).
pub fn literal_eval(s: &str) -> R<PyVal> {
    let t: Vec<char> = s.trim_start_matches([' ', '\t']).chars().collect();
    if t.iter().any(|&c| c == '\0') { return Ok(None); }
    let mut p = P { s: &t, i: 0 };
    p.ws(0)?;
    let Some((v, _)) = p.exprlist(0)? else { return Ok(None) };
    // trailing whitespace / a final newline are accepted by the eval-mode parser
    loop {
        while p.i < t.len() && (t[p.i] == ' ' || t[p.i] == '\t' || t[p.i] == '\x0c' || t[p.i] == '\n' || t[p.i] == '\r') { p.i += 1; }
        if p.i < t.len() && t[p.i] == '#' { while p.i < t.len() && t[p.i] != '\n' && t[p.i] != '\r' { p.i += 1; } } else { break; }
    }
    if p.i < t.len() {
        if t[p.i] == '\\' { return Err(unsup("a line continuation")); }
        return Ok(None);
    }
    Ok(Some(v))
}
