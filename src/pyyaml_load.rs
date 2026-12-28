//! PyYAML 6.0.3 `yaml.safe_load` (pure-Python `SafeLoader`: `Reader`, `Scanner`, `Parser`, `Composer`,
//! `SafeConstructor`, `Resolver`) transcribed method by method, including the lazy token/event pulling that fixes
//! which error is reported first, the reader's 4096-character chunked printable check for file streams, marks
//! with snippets, and the constructor's deferred (generator) filling of collections.
//!
//! Values are produced as [`PyVal`]. Python succeeds but this port refuses (`Unsupported:`) for: timestamps,
//! `!!binary`, `!!set`, `!!omap`, `!!pairs`, integers outside i64, and recursive or shared (aliased) collections,
//! whose object identity a tree cannot express. Shared aliased *scalars* are fine.
use crate::pyyaml_dump::{py_repr_string, PyVal};
use std::collections::HashMap;

// ------------------------------------------------------------------ errors and marks

#[derive(Clone, Debug)]
pub struct Mark {
    name: String,
    index: usize,
    line: usize,
    column: usize,
    /// Pointer into the buffer, string streams only (file streams carry no snippet).
    pointer: Option<usize>,
}

pub struct YamlErr {
    kind: &'static str,
    context: Option<String>,
    context_mark: Option<Mark>,
    problem: Option<String>,
    problem_mark: Option<Mark>,
}

type R<T> = Result<T, String>;

fn chr_repr(c: char) -> String { py_repr_string(&c.to_string()).unwrap_or_else(|e| e) }

const BR_Z: &str = "\0\r\n\u{85}\u{2028}\u{2029}";
const WS_Z: &str = "\0 \t\r\n\u{85}\u{2028}\u{2029}";

// ------------------------------------------------------------------ reader

struct Reader {
    text: Vec<char>,
    name: String,
    file: bool,
    ptr: usize,
    line: usize,
    column: usize,
    /// Absolute length of the decoded buffer (including the final NUL once appended).
    blen: usize,
    eof: bool,
    raw_none: bool,
    raw_pending: usize,
    read_pos: usize,
}

const NON_PRINTABLE_OK: fn(char) -> bool = |c| {
    let u = c as u32;
    u == 0x09 || u == 0x0a || u == 0x0d || (0x20..=0x7e).contains(&u) || u == 0x85 || (0xa0..=0xd7ff).contains(&u)
        || (0xe000..=0xfffd).contains(&u) || (0x10000..=0x10ffff).contains(&u)
};

impl Reader {
    fn from_str(s: &str) -> R<Reader> {
        let text: Vec<char> = s.chars().collect();
        if let Some(p) = text.iter().position(|&c| !NON_PRINTABLE_OK(c)) {
            return Err(format!("ReaderError: unacceptable character #x{:04x}: special characters are not allowed\n  in \"<unicode string>\", position {p}", text[p] as u32));
        }
        let n = text.len();
        Ok(Reader { text, name: "<unicode string>".into(), file: false, ptr: 0, line: 0, column: 0, blen: n + 1, eof: true, raw_none: true, raw_pending: 0, read_pos: n })
    }

    /// A text-mode file (universal newlines already applied by the caller), read in 4096-character chunks.
    fn from_file(text: Vec<char>, name: &str) -> R<Reader> {
        let mut r = Reader { text, name: name.into(), file: true, ptr: 0, line: 0, column: 0, blen: 0, eof: false, raw_none: true, raw_pending: 0, read_pos: 0 };
        // determine_encoding
        let mut raw_len: Option<usize> = None;
        while !r.eof && raw_len.is_none_or(|l| l < 2) { r.update_raw(); raw_len = Some(r.raw_pending); r.raw_none = false; }
        r.raw_none = false;
        r.update(1)?;
        Ok(r)
    }

    fn update_raw(&mut self) {
        let n = (self.text.len() - self.read_pos).min(4096);
        self.read_pos += n;
        self.raw_pending += n;
        if n == 0 { self.eof = true; }
    }

    fn update(&mut self, length: usize) -> R<()> {
        if self.raw_none { return Ok(()); }
        while self.blen - self.ptr < length {
            if !self.eof { self.update_raw(); }
            let start = self.blen;
            let data = self.raw_pending;
            if let Some(off) = (start..start + data).position(|i| !NON_PRINTABLE_OK(self.text[i])) {
                return Err(format!("ReaderError: unacceptable character #x{:04x}: special characters are not allowed\n  in \"{}\", position {}",
                                   self.text[start + off] as u32, self.name, start + off));
            }
            self.blen += data;
            self.raw_pending = 0;
            if self.eof { self.blen += 1; self.raw_none = true; break; }
        }
        Ok(())
    }

    fn at(&self, i: usize) -> char { if i < self.text.len() && i < self.blen { self.text[i] } else { '\0' } }

    fn peek(&mut self, i: usize) -> R<char> {
        if self.ptr + i >= self.blen { self.update(i + 1)?; }
        Ok(self.at(self.ptr + i))
    }

    fn prefix(&mut self, length: usize) -> R<String> {
        if self.ptr + length >= self.blen { self.update(length)?; }
        let end = (self.ptr + length).min(self.blen);
        Ok((self.ptr..end).map(|i| self.at(i)).collect())
    }

    fn forward(&mut self, mut length: usize) -> R<()> {
        if self.ptr + length + 1 >= self.blen { self.update(length + 1)?; }
        while length > 0 {
            let ch = self.at(self.ptr);
            self.ptr += 1;
            if "\n\u{85}\u{2028}\u{2029}".contains(ch) || (ch == '\r' && self.at(self.ptr) != '\n') {
                self.line += 1;
                self.column = 0;
            } else if ch != '\u{feff}' {
                self.column += 1;
            }
            length -= 1;
        }
        Ok(())
    }

    fn mark(&self) -> Mark {
        Mark { name: self.name.clone(), index: self.ptr, line: self.line, column: self.column, pointer: if self.file { None } else { Some(self.ptr) } }
    }

    fn snippet(&self, m: &Mark) -> Option<String> {
        let pointer = m.pointer?;
        let buf = |i: usize| -> char { if i < self.text.len() { self.text[i] } else { '\0' } };
        let blen = self.text.len() + 1;
        let (indent, max_half) = (4usize, 75.0 / 2.0 - 1.0);
        let mut head = "";
        let mut start = pointer;
        while start > 0 && !BR_Z.contains(buf(start - 1)) {
            start -= 1;
            if (pointer - start) as f64 > max_half { head = " ... "; start += 5; break; }
        }
        let mut tail = "";
        let mut end = pointer;
        while end < blen && !BR_Z.contains(buf(end)) {
            end += 1;
            if (end - pointer) as f64 > max_half { tail = " ... "; end -= 5; break; }
        }
        let snippet: String = (start..end).map(buf).collect();
        Some(format!("{}{}{}{}\n{}^", " ".repeat(indent), head, snippet, tail, " ".repeat(indent + pointer - start + head.len())))
    }

    fn mark_str(&self, m: &Mark) -> String {
        let mut w = format!("  in \"{}\", line {}, column {}", m.name, m.line + 1, m.column + 1);
        if let Some(s) = self.snippet(m) { w.push_str(":\n"); w.push_str(&s); }
        w
    }

    fn err(&self, e: YamlErr) -> String {
        let mut lines = vec![];
        if let Some(c) = &e.context { lines.push(c.clone()); }
        if let Some(cm) = &e.context_mark {
            let differ = match (&e.problem, &e.problem_mark) {
                (Some(_), Some(pm)) => cm.name != pm.name || cm.line != pm.line || cm.column != pm.column,
                _ => true,
            };
            if differ { lines.push(self.mark_str(cm)); }
        }
        if let Some(p) = &e.problem { lines.push(p.clone()); }
        if let Some(pm) = &e.problem_mark { lines.push(self.mark_str(pm)); }
        format!("{}: {}", e.kind, lines.join("\n"))
    }
}

/// `str(UnicodeDecodeError)` for CPython's strict UTF-8 decoder at the first malformed sequence.
fn utf8_decode_error(b: &[u8]) -> String {
    let n = b.len();
    let mut i = 0;
    while i < n {
        let c = b[i];
        let (need, lo, hi) = match c {
            0x00..=0x7f => { i += 1; continue; }
            0xc2..=0xdf => (1, 0x80, 0xbf),
            0xe0 => (2, 0xa0, 0xbf),
            0xed => (2, 0x80, 0x9f),
            0xe1..=0xef => (2, 0x80, 0xbf),
            0xf0 => (3, 0x90, 0xbf),
            0xf4 => (3, 0x80, 0x8f),
            0xf1..=0xf3 => (3, 0x80, 0xbf),
            _ => return format!("'utf-8' codec can't decode byte 0x{c:02x} in position {i}: invalid start byte"),
        };
        let mut j = 1;
        while j <= need {
            if i + j >= n {
                let end = n;
                return if end - i == 1 { format!("'utf-8' codec can't decode byte 0x{c:02x} in position {i}: unexpected end of data") }
                       else { format!("'utf-8' codec can't decode bytes in position {}-{}: unexpected end of data", i, end - 1) };
            }
            let d = b[i + j];
            let (l, h) = if j == 1 { (lo, hi) } else { (0x80, 0xbf) };
            if d < l || d > h {
                return if j == 1 { format!("'utf-8' codec can't decode byte 0x{c:02x} in position {i}: invalid continuation byte") }
                       else { format!("'utf-8' codec can't decode bytes in position {}-{}: invalid continuation byte", i, i + j - 1) };
            }
            j += 1;
        }
        i += need + 1;
    }
    String::new()
}

// ------------------------------------------------------------------ tokens

#[derive(Clone, Copy, PartialEq, Debug)]
enum TK {
    Directive, DocumentStart, DocumentEnd, StreamStart, StreamEnd, BlockSequenceStart, BlockMappingStart, BlockEnd,
    FlowSequenceStart, FlowMappingStart, FlowSequenceEnd, FlowMappingEnd, Key, Value, BlockEntry, FlowEntry, Alias, Anchor, Tag, Scalar,
}

impl TK {
    fn id(self) -> &'static str {
        match self {
            TK::Directive => "<directive>", TK::DocumentStart => "<document start>", TK::DocumentEnd => "<document end>",
            TK::StreamStart => "<stream start>", TK::StreamEnd => "<stream end>", TK::BlockSequenceStart => "<block sequence start>",
            TK::BlockMappingStart => "<block mapping start>", TK::BlockEnd => "<block end>", TK::FlowSequenceStart => "[",
            TK::FlowMappingStart => "{", TK::FlowSequenceEnd => "]", TK::FlowMappingEnd => "}", TK::Key => "?", TK::Value => ":",
            TK::BlockEntry => "-", TK::FlowEntry => ",", TK::Alias => "<alias>", TK::Anchor => "<anchor>", TK::Tag => "<tag>", TK::Scalar => "<scalar>",
        }
    }
}

#[derive(Clone, Debug)]
struct Token {
    kind: TK,
    start: Mark,
    end: Mark,
    value: String,
    plain: bool,
    style: Option<char>,
    tag: Option<(Option<String>, String)>,
    dname: String,
    yaml_version: Option<(i64, i64)>,
    tag_directive: Option<(String, String)>,
}

fn tok(kind: TK, start: Mark, end: Mark) -> Token {
    Token { kind, start, end, value: String::new(), plain: false, style: None, tag: None, dname: String::new(), yaml_version: None, tag_directive: None }
}

struct SimpleKey { token_number: usize, required: bool, index: usize, line: usize, mark: Mark }

// ------------------------------------------------------------------ scanner

struct Scanner {
    r: Reader,
    done: bool,
    flow_level: usize,
    tokens: Vec<Token>,
    tokens_taken: usize,
    indent: i64,
    indents: Vec<i64>,
    allow_simple_key: bool,
    possible: Vec<(usize, SimpleKey)>,
}

macro_rules! serr {
    ($s:expr, $ctx:expr, $cm:expr, $prob:expr, $pm:expr) => {
        return Err($s.r.err(YamlErr { kind: "ScannerError", context: $ctx, context_mark: $cm, problem: Some($prob), problem_mark: Some($pm) }))
    };
}

impl Scanner {
    fn new(r: Reader) -> Scanner {
        let mut s = Scanner { r, done: false, flow_level: 0, tokens: vec![], tokens_taken: 0, indent: -1, indents: vec![], allow_simple_key: true, possible: vec![] };
        let m = s.r.mark();
        s.tokens.push(tok(TK::StreamStart, m.clone(), m));
        s
    }

    fn peek(&mut self, i: usize) -> R<char> { self.r.peek(i) }
    fn forward(&mut self, n: usize) -> R<()> { self.r.forward(n) }
    fn col(&self) -> usize { self.r.column }

    fn check_token(&mut self, choices: &[TK]) -> R<bool> {
        while self.need_more_tokens()? { self.fetch_more_tokens()?; }
        Ok(match self.tokens.first() { Some(t) => choices.is_empty() || choices.contains(&t.kind), None => false })
    }

    fn peek_token(&mut self) -> R<Option<Token>> {
        while self.need_more_tokens()? { self.fetch_more_tokens()?; }
        Ok(self.tokens.first().cloned())
    }

    fn get_token(&mut self) -> R<Option<Token>> {
        while self.need_more_tokens()? { self.fetch_more_tokens()?; }
        if self.tokens.is_empty() { return Ok(None); }
        self.tokens_taken += 1;
        Ok(Some(self.tokens.remove(0)))
    }

    fn need_more_tokens(&mut self) -> R<bool> {
        if self.done { return Ok(false); }
        if self.tokens.is_empty() { return Ok(true); }
        self.stale_possible_simple_keys()?;
        Ok(self.next_possible_simple_key() == Some(self.tokens_taken))
    }

    fn fetch_more_tokens(&mut self) -> R<()> {
        self.scan_to_next_token()?;
        self.stale_possible_simple_keys()?;
        self.unwind_indent(self.col() as i64);
        let ch = self.peek(0)?;
        if ch == '\0' { return self.fetch_stream_end(); }
        if ch == '%' && self.col() == 0 { return self.fetch_directive(); }
        if ch == '-' && self.check_document_indicator("---")? { return self.fetch_document_indicator(TK::DocumentStart); }
        if ch == '.' && self.check_document_indicator("...")? { return self.fetch_document_indicator(TK::DocumentEnd); }
        if ch == '[' { return self.fetch_flow_collection_start(TK::FlowSequenceStart); }
        if ch == '{' { return self.fetch_flow_collection_start(TK::FlowMappingStart); }
        if ch == ']' { return self.fetch_flow_collection_end(TK::FlowSequenceEnd); }
        if ch == '}' { return self.fetch_flow_collection_end(TK::FlowMappingEnd); }
        if ch == ',' { return self.fetch_flow_entry(); }
        if ch == '-' && WS_Z.contains(self.peek(1)?) { return self.fetch_block_entry(); }
        if ch == '?' && (self.flow_level > 0 || WS_Z.contains(self.peek(1)?)) { return self.fetch_key(); }
        if ch == ':' && (self.flow_level > 0 || WS_Z.contains(self.peek(1)?)) { return self.fetch_value(); }
        if ch == '*' { return self.fetch_anchor(TK::Alias); }
        if ch == '&' { return self.fetch_anchor(TK::Anchor); }
        if ch == '!' { return self.fetch_tag(); }
        if ch == '|' && self.flow_level == 0 { return self.fetch_block_scalar('|'); }
        if ch == '>' && self.flow_level == 0 { return self.fetch_block_scalar('>'); }
        if ch == '\'' { return self.fetch_flow_scalar('\''); }
        if ch == '"' { return self.fetch_flow_scalar('"'); }
        if self.check_plain()? { return self.fetch_plain(); }
        let m = self.r.mark();
        serr!(self, Some("while scanning for the next token".into()), None, format!("found character {} that cannot start any token", chr_repr(ch)), m)
    }

    fn next_possible_simple_key(&self) -> Option<usize> { self.possible.iter().map(|(_, k)| k.token_number).min() }

    fn stale_possible_simple_keys(&mut self) -> R<()> {
        let mut i = 0;
        while i < self.possible.len() {
            let k = &self.possible[i].1;
            if k.line != self.r.line || self.r.ptr - k.index > 1024 {
                if k.required {
                    let (km, m) = (k.mark.clone(), self.r.mark());
                    serr!(self, Some("while scanning a simple key".into()), Some(km), "could not find expected ':'".into(), m)
                }
                self.possible.remove(i);
            } else { i += 1; }
        }
        Ok(())
    }

    fn save_possible_simple_key(&mut self) -> R<()> {
        let required = self.flow_level == 0 && self.indent == self.col() as i64;
        if self.allow_simple_key {
            self.remove_possible_simple_key()?;
            let token_number = self.tokens_taken + self.tokens.len();
            let key = SimpleKey { token_number, required, index: self.r.ptr, line: self.r.line, mark: self.r.mark() };
            self.possible.push((self.flow_level, key));
        }
        Ok(())
    }

    fn remove_possible_simple_key(&mut self) -> R<()> {
        if let Some(p) = self.possible.iter().position(|(l, _)| *l == self.flow_level) {
            if self.possible[p].1.required {
                let (km, m) = (self.possible[p].1.mark.clone(), self.r.mark());
                serr!(self, Some("while scanning a simple key".into()), Some(km), "could not find expected ':'".into(), m)
            }
            self.possible.remove(p);
        }
        Ok(())
    }

    fn unwind_indent(&mut self, column: i64) {
        if self.flow_level > 0 { return; }
        while self.indent > column {
            let m = self.r.mark();
            self.indent = self.indents.pop().unwrap();
            self.tokens.push(tok(TK::BlockEnd, m.clone(), m));
        }
    }

    fn add_indent(&mut self, column: i64) -> bool {
        if self.indent < column { self.indents.push(self.indent); self.indent = column; true } else { false }
    }

    fn fetch_stream_end(&mut self) -> R<()> {
        self.unwind_indent(-1);
        self.remove_possible_simple_key()?;
        self.allow_simple_key = false;
        self.possible.clear();
        let m = self.r.mark();
        self.tokens.push(tok(TK::StreamEnd, m.clone(), m));
        self.done = true;
        Ok(())
    }

    fn fetch_directive(&mut self) -> R<()> {
        self.unwind_indent(-1);
        self.remove_possible_simple_key()?;
        self.allow_simple_key = false;
        let t = self.scan_directive()?;
        self.tokens.push(t);
        Ok(())
    }

    fn check_document_indicator(&mut self, ind: &str) -> R<bool> {
        Ok(self.col() == 0 && self.r.prefix(3)? == ind && WS_Z.contains(self.peek(3)?))
    }

    fn fetch_document_indicator(&mut self, k: TK) -> R<()> {
        self.unwind_indent(-1);
        self.remove_possible_simple_key()?;
        self.allow_simple_key = false;
        let s = self.r.mark();
        self.forward(3)?;
        let e = self.r.mark();
        self.tokens.push(tok(k, s, e));
        Ok(())
    }

    fn fetch_flow_collection_start(&mut self, k: TK) -> R<()> {
        self.save_possible_simple_key()?;
        self.flow_level = self.flow_level.wrapping_add(1);
        self.allow_simple_key = true;
        let s = self.r.mark(); self.forward(1)?; let e = self.r.mark();
        self.tokens.push(tok(k, s, e));
        Ok(())
    }

    fn fetch_flow_collection_end(&mut self, k: TK) -> R<()> {
        self.remove_possible_simple_key()?;
        self.flow_level = self.flow_level.wrapping_sub(1);
        self.allow_simple_key = false;
        let s = self.r.mark(); self.forward(1)?; let e = self.r.mark();
        self.tokens.push(tok(k, s, e));
        Ok(())
    }

    fn fetch_flow_entry(&mut self) -> R<()> {
        self.allow_simple_key = true;
        self.remove_possible_simple_key()?;
        let s = self.r.mark(); self.forward(1)?; let e = self.r.mark();
        self.tokens.push(tok(TK::FlowEntry, s, e));
        Ok(())
    }

    fn fetch_block_entry(&mut self) -> R<()> {
        if self.flow_level == 0 {
            if !self.allow_simple_key { let m = self.r.mark(); serr!(self, None, None, "sequence entries are not allowed here".into(), m) }
            if self.add_indent(self.col() as i64) { let m = self.r.mark(); self.tokens.push(tok(TK::BlockSequenceStart, m.clone(), m)); }
        }
        self.allow_simple_key = true;
        self.remove_possible_simple_key()?;
        let s = self.r.mark(); self.forward(1)?; let e = self.r.mark();
        self.tokens.push(tok(TK::BlockEntry, s, e));
        Ok(())
    }

    fn fetch_key(&mut self) -> R<()> {
        if self.flow_level == 0 {
            if !self.allow_simple_key { let m = self.r.mark(); serr!(self, None, None, "mapping keys are not allowed here".into(), m) }
            if self.add_indent(self.col() as i64) { let m = self.r.mark(); self.tokens.push(tok(TK::BlockMappingStart, m.clone(), m)); }
        }
        self.allow_simple_key = self.flow_level == 0;
        self.remove_possible_simple_key()?;
        let s = self.r.mark(); self.forward(1)?; let e = self.r.mark();
        self.tokens.push(tok(TK::Key, s, e));
        Ok(())
    }

    fn fetch_value(&mut self) -> R<()> {
        if let Some(p) = self.possible.iter().position(|(l, _)| *l == self.flow_level) {
            let (_, key) = self.possible.remove(p);
            let at = key.token_number - self.tokens_taken;
            self.tokens.insert(at, tok(TK::Key, key.mark.clone(), key.mark.clone()));
            if self.flow_level == 0 && self.add_indent(key.mark.column as i64) {
                self.tokens.insert(at, tok(TK::BlockMappingStart, key.mark.clone(), key.mark.clone()));
            }
            self.allow_simple_key = false;
        } else {
            if self.flow_level == 0 && !self.allow_simple_key {
                let m = self.r.mark(); serr!(self, None, None, "mapping values are not allowed here".into(), m)
            }
            if self.flow_level == 0 && self.add_indent(self.col() as i64) {
                let m = self.r.mark(); self.tokens.push(tok(TK::BlockMappingStart, m.clone(), m));
            }
            self.allow_simple_key = self.flow_level == 0;
            self.remove_possible_simple_key()?;
        }
        let s = self.r.mark(); self.forward(1)?; let e = self.r.mark();
        self.tokens.push(tok(TK::Value, s, e));
        Ok(())
    }

    fn fetch_anchor(&mut self, k: TK) -> R<()> {
        self.save_possible_simple_key()?;
        self.allow_simple_key = false;
        let t = self.scan_anchor(k)?;
        self.tokens.push(t);
        Ok(())
    }

    fn fetch_tag(&mut self) -> R<()> {
        self.save_possible_simple_key()?;
        self.allow_simple_key = false;
        let t = self.scan_tag()?;
        self.tokens.push(t);
        Ok(())
    }

    fn fetch_block_scalar(&mut self, style: char) -> R<()> {
        self.allow_simple_key = true;
        self.remove_possible_simple_key()?;
        let t = self.scan_block_scalar(style)?;
        self.tokens.push(t);
        Ok(())
    }

    fn fetch_flow_scalar(&mut self, style: char) -> R<()> {
        self.save_possible_simple_key()?;
        self.allow_simple_key = false;
        let t = self.scan_flow_scalar(style)?;
        self.tokens.push(t);
        Ok(())
    }

    fn fetch_plain(&mut self) -> R<()> {
        self.save_possible_simple_key()?;
        self.allow_simple_key = false;
        let t = self.scan_plain()?;
        self.tokens.push(t);
        Ok(())
    }

    fn check_plain(&mut self) -> R<bool> {
        let ch = self.peek(0)?;
        Ok(!"\0 \t\r\n\u{85}\u{2028}\u{2029}-?:,[]{}#&*!|>'\"%@`".contains(ch)
            || (!WS_Z.contains(self.peek(1)?) && (ch == '-' || (self.flow_level == 0 && "?:".contains(ch)))))
    }

    fn scan_to_next_token(&mut self) -> R<()> {
        if self.r.ptr == 0 && self.peek(0)? == '\u{feff}' { self.forward(1)?; }
        loop {
            while self.peek(0)? == ' ' { self.forward(1)?; }
            if self.peek(0)? == '#' { while !BR_Z.contains(self.peek(0)?) { self.forward(1)?; } }
            if !self.scan_line_break()?.is_empty() {
                if self.flow_level == 0 { self.allow_simple_key = true; }
            } else { return Ok(()); }
        }
    }

    fn is_ns_word(c: char) -> bool { c.is_ascii_alphanumeric() || c == '-' || c == '_' }

    fn scan_directive(&mut self) -> R<Token> {
        let start = self.r.mark();
        self.forward(1)?;
        let name = self.scan_directive_name(&start)?;
        let mut t;
        if name == "YAML" {
            let v = self.scan_yaml_directive_value(&start)?;
            t = tok(TK::Directive, start.clone(), self.r.mark());
            t.yaml_version = Some(v);
        } else if name == "TAG" {
            let v = self.scan_tag_directive_value(&start)?;
            t = tok(TK::Directive, start.clone(), self.r.mark());
            t.tag_directive = Some(v);
        } else {
            t = tok(TK::Directive, start.clone(), self.r.mark());
            while !BR_Z.contains(self.peek(0)?) { self.forward(1)?; }
        }
        t.dname = name;
        self.scan_directive_ignored_line(&start)?;
        Ok(t)
    }

    fn scan_directive_name(&mut self, start: &Mark) -> R<String> {
        let mut length = 0;
        let mut ch = self.peek(length)?;
        while Self::is_ns_word(ch) { length += 1; ch = self.peek(length)?; }
        if length == 0 {
            let m = self.r.mark();
            serr!(self, Some("while scanning a directive".into()), Some(start.clone()), format!("expected alphabetic or numeric character, but found {}", chr_repr(ch)), m)
        }
        let value = self.r.prefix(length)?;
        self.forward(length)?;
        let ch = self.peek(0)?;
        if !"\0 \r\n\u{85}\u{2028}\u{2029}".contains(ch) {
            let m = self.r.mark();
            serr!(self, Some("while scanning a directive".into()), Some(start.clone()), format!("expected alphabetic or numeric character, but found {}", chr_repr(ch)), m)
        }
        Ok(value)
    }

    fn scan_yaml_directive_value(&mut self, start: &Mark) -> R<(i64, i64)> {
        while self.peek(0)? == ' ' { self.forward(1)?; }
        let major = self.scan_yaml_directive_number(start)?;
        if self.peek(0)? != '.' {
            let (c, m) = (self.peek(0)?, self.r.mark());
            serr!(self, Some("while scanning a directive".into()), Some(start.clone()), format!("expected a digit or '.', but found {}", chr_repr(c)), m)
        }
        self.forward(1)?;
        let minor = self.scan_yaml_directive_number(start)?;
        if !"\0 \r\n\u{85}\u{2028}\u{2029}".contains(self.peek(0)?) {
            let (c, m) = (self.peek(0)?, self.r.mark());
            serr!(self, Some("while scanning a directive".into()), Some(start.clone()), format!("expected a digit or ' ', but found {}", chr_repr(c)), m)
        }
        Ok((major, minor))
    }

    fn scan_yaml_directive_number(&mut self, start: &Mark) -> R<i64> {
        let ch = self.peek(0)?;
        if !ch.is_ascii_digit() {
            let m = self.r.mark();
            serr!(self, Some("while scanning a directive".into()), Some(start.clone()), format!("expected a digit, but found {}", chr_repr(ch)), m)
        }
        let mut length = 0;
        while self.peek(length)?.is_ascii_digit() { length += 1; }
        let s = self.r.prefix(length)?;
        let v = s.parse::<i64>().map_err(|_| "Unsupported: YAML directive number outside i64".to_string())?;
        self.forward(length)?;
        Ok(v)
    }

    fn scan_tag_directive_value(&mut self, start: &Mark) -> R<(String, String)> {
        while self.peek(0)? == ' ' { self.forward(1)?; }
        let handle = self.scan_tag_handle("directive", start)?;
        if self.peek(0)? != ' ' {
            let (c, m) = (self.peek(0)?, self.r.mark());
            serr!(self, Some("while scanning a directive".into()), Some(start.clone()), format!("expected ' ', but found {}", chr_repr(c)), m)
        }
        while self.peek(0)? == ' ' { self.forward(1)?; }
        let prefix = self.scan_tag_uri("directive", start)?;
        if !"\0 \r\n\u{85}\u{2028}\u{2029}".contains(self.peek(0)?) {
            let (c, m) = (self.peek(0)?, self.r.mark());
            serr!(self, Some("while scanning a directive".into()), Some(start.clone()), format!("expected ' ', but found {}", chr_repr(c)), m)
        }
        Ok((handle, prefix))
    }

    fn scan_directive_ignored_line(&mut self, start: &Mark) -> R<()> {
        while self.peek(0)? == ' ' { self.forward(1)?; }
        if self.peek(0)? == '#' { while !BR_Z.contains(self.peek(0)?) { self.forward(1)?; } }
        let ch = self.peek(0)?;
        if !BR_Z.contains(ch) {
            let m = self.r.mark();
            serr!(self, Some("while scanning a directive".into()), Some(start.clone()), format!("expected a comment or a line break, but found {}", chr_repr(ch)), m)
        }
        self.scan_line_break()?;
        Ok(())
    }

    fn scan_anchor(&mut self, k: TK) -> R<Token> {
        let start = self.r.mark();
        let name = if self.peek(0)? == '*' { "alias" } else { "anchor" };
        self.forward(1)?;
        let mut length = 0;
        let mut ch = self.peek(length)?;
        while Self::is_ns_word(ch) { length += 1; ch = self.peek(length)?; }
        if length == 0 {
            let m = self.r.mark();
            serr!(self, Some(format!("while scanning an {name}")), Some(start), format!("expected alphabetic or numeric character, but found {}", chr_repr(ch)), m)
        }
        let value = self.r.prefix(length)?;
        self.forward(length)?;
        let ch = self.peek(0)?;
        if !"\0 \t\r\n\u{85}\u{2028}\u{2029}?:,]}%@`".contains(ch) {
            let m = self.r.mark();
            serr!(self, Some(format!("while scanning an {name}")), Some(start), format!("expected alphabetic or numeric character, but found {}", chr_repr(ch)), m)
        }
        let mut t = tok(k, start, self.r.mark());
        t.value = value;
        Ok(t)
    }

    fn scan_tag(&mut self) -> R<Token> {
        let start = self.r.mark();
        let mut ch = self.peek(1)?;
        let (handle, suffix);
        if ch == '<' {
            handle = None;
            self.forward(2)?;
            suffix = self.scan_tag_uri("tag", &start)?;
            if self.peek(0)? != '>' {
                let (c, m) = (self.peek(0)?, self.r.mark());
                serr!(self, Some("while parsing a tag".into()), Some(start), format!("expected '>', but found {}", chr_repr(c)), m)
            }
            self.forward(1)?;
        } else if WS_Z.contains(ch) {
            handle = None;
            suffix = "!".to_string();
            self.forward(1)?;
        } else {
            let mut length = 1;
            let mut use_handle = false;
            while !"\0 \r\n\u{85}\u{2028}\u{2029}".contains(ch) {
                if ch == '!' { use_handle = true; break; }
                length += 1;
                ch = self.peek(length)?;
            }
            if use_handle { handle = Some(self.scan_tag_handle("tag", &start)?); } else { handle = Some("!".into()); self.forward(1)?; }
            suffix = self.scan_tag_uri("tag", &start)?;
        }
        let ch = self.peek(0)?;
        if !"\0 \r\n\u{85}\u{2028}\u{2029}".contains(ch) {
            let m = self.r.mark();
            serr!(self, Some("while scanning a tag".into()), Some(start), format!("expected ' ', but found {}", chr_repr(ch)), m)
        }
        let mut t = tok(TK::Tag, start, self.r.mark());
        t.tag = Some((handle, suffix));
        Ok(t)
    }

    fn scan_block_scalar(&mut self, style: char) -> R<Token> {
        let folded = style == '>';
        let mut chunks: Vec<String> = vec![];
        let start = self.r.mark();
        self.forward(1)?;
        let (chomping, increment) = self.scan_block_scalar_indicators(&start)?;
        self.scan_block_scalar_ignored_line(&start)?;
        let mut min_indent = self.indent + 1;
        if min_indent < 1 { min_indent = 1; }
        let (mut breaks, mut end_mark, indent);
        match increment {
            None => {
                let (b, max_indent, e) = self.scan_block_scalar_indentation()?;
                breaks = b; end_mark = e;
                indent = min_indent.max(max_indent as i64);
            }
            Some(inc) => {
                indent = min_indent + inc - 1;
                let (b, e) = self.scan_block_scalar_breaks(indent)?;
                breaks = b; end_mark = e;
            }
        }
        let mut line_break = String::new();
        while self.col() as i64 == indent && self.peek(0)? != '\0' {
            chunks.extend(breaks.drain(..));
            let leading_non_space = !" \t".contains(self.peek(0)?);
            let mut length = 0;
            while !BR_Z.contains(self.peek(length)?) { length += 1; }
            chunks.push(self.r.prefix(length)?);
            self.forward(length)?;
            line_break = self.scan_line_break()?;
            let (b, e) = self.scan_block_scalar_breaks(indent)?;
            breaks = b; end_mark = e;
            if self.col() as i64 == indent && self.peek(0)? != '\0' {
                if folded && line_break == "\n" && leading_non_space && !" \t".contains(self.peek(0)?) {
                    if breaks.is_empty() { chunks.push(" ".into()); }
                } else {
                    chunks.push(line_break.clone());
                }
            } else { break; }
        }
        if chomping != Some(false) { chunks.push(line_break); }
        if chomping == Some(true) { chunks.extend(breaks); }
        let mut t = tok(TK::Scalar, start, end_mark);
        t.value = chunks.concat();
        t.style = Some(style);
        Ok(t)
    }

    fn scan_block_scalar_indicators(&mut self, start: &Mark) -> R<(Option<bool>, Option<i64>)> {
        let mut chomping = None;
        let mut increment = None;
        let ch = self.peek(0)?;
        let zero_err = |s: &mut Self| -> R<()> {
            let m = s.r.mark();
            serr!(s, Some("while scanning a block scalar".into()), Some(start.clone()), "expected indentation indicator in the range 1-9, but found 0".into(), m)
        };
        if "+-".contains(ch) {
            chomping = Some(ch == '+');
            self.forward(1)?;
            let ch = self.peek(0)?;
            if ch.is_ascii_digit() {
                let inc = ch as i64 - '0' as i64;
                if inc == 0 { zero_err(self)?; }
                increment = Some(inc);
                self.forward(1)?;
            }
        } else if ch.is_ascii_digit() {
            let inc = ch as i64 - '0' as i64;
            if inc == 0 { zero_err(self)?; }
            increment = Some(inc);
            self.forward(1)?;
            let ch = self.peek(0)?;
            if "+-".contains(ch) { chomping = Some(ch == '+'); self.forward(1)?; }
        }
        let ch = self.peek(0)?;
        if !"\0 \r\n\u{85}\u{2028}\u{2029}".contains(ch) {
            let m = self.r.mark();
            serr!(self, Some("while scanning a block scalar".into()), Some(start.clone()), format!("expected chomping or indentation indicators, but found {}", chr_repr(ch)), m)
        }
        Ok((chomping, increment))
    }

    fn scan_block_scalar_ignored_line(&mut self, start: &Mark) -> R<()> {
        while self.peek(0)? == ' ' { self.forward(1)?; }
        if self.peek(0)? == '#' { while !BR_Z.contains(self.peek(0)?) { self.forward(1)?; } }
        let ch = self.peek(0)?;
        if !BR_Z.contains(ch) {
            let m = self.r.mark();
            serr!(self, Some("while scanning a block scalar".into()), Some(start.clone()), format!("expected a comment or a line break, but found {}", chr_repr(ch)), m)
        }
        self.scan_line_break()?;
        Ok(())
    }

    fn scan_block_scalar_indentation(&mut self) -> R<(Vec<String>, usize, Mark)> {
        let mut chunks = vec![];
        let mut max_indent = 0;
        let mut end = self.r.mark();
        while " \r\n\u{85}\u{2028}\u{2029}".contains(self.peek(0)?) {
            if self.peek(0)? != ' ' {
                chunks.push(self.scan_line_break()?);
                end = self.r.mark();
            } else {
                self.forward(1)?;
                if self.col() > max_indent { max_indent = self.col(); }
            }
        }
        Ok((chunks, max_indent, end))
    }

    fn scan_block_scalar_breaks(&mut self, indent: i64) -> R<(Vec<String>, Mark)> {
        let mut chunks = vec![];
        let mut end = self.r.mark();
        while (self.col() as i64) < indent && self.peek(0)? == ' ' { self.forward(1)?; }
        while "\r\n\u{85}\u{2028}\u{2029}".contains(self.peek(0)?) {
            chunks.push(self.scan_line_break()?);
            end = self.r.mark();
            while (self.col() as i64) < indent && self.peek(0)? == ' ' { self.forward(1)?; }
        }
        Ok((chunks, end))
    }

    fn scan_flow_scalar(&mut self, style: char) -> R<Token> {
        let double = style == '"';
        let mut chunks: Vec<String> = vec![];
        let start = self.r.mark();
        let quote = self.peek(0)?;
        self.forward(1)?;
        chunks.extend(self.scan_flow_scalar_non_spaces(double, &start)?);
        while self.peek(0)? != quote {
            chunks.extend(self.scan_flow_scalar_spaces(double, &start)?);
            chunks.extend(self.scan_flow_scalar_non_spaces(double, &start)?);
        }
        self.forward(1)?;
        let mut t = tok(TK::Scalar, start, self.r.mark());
        t.value = chunks.concat();
        t.style = Some(style);
        Ok(t)
    }

    fn scan_flow_scalar_non_spaces(&mut self, double: bool, start: &Mark) -> R<Vec<String>> {
        let mut chunks = vec![];
        loop {
            let mut length = 0;
            while !"'\"\\\0 \t\r\n\u{85}\u{2028}\u{2029}".contains(self.peek(length)?) { length += 1; }
            if length > 0 { chunks.push(self.r.prefix(length)?); self.forward(length)?; }
            let ch = self.peek(0)?;
            if !double && ch == '\'' && self.peek(1)? == '\'' {
                chunks.push("'".into());
                self.forward(2)?;
            } else if (double && ch == '\'') || (!double && "\"\\".contains(ch)) {
                chunks.push(ch.to_string());
                self.forward(1)?;
            } else if double && ch == '\\' {
                self.forward(1)?;
                let ch = self.peek(0)?;
                let rep = match ch {
                    '0' => Some('\0'), 'a' => Some('\x07'), 'b' => Some('\x08'), 't' | '\t' => Some('\x09'), 'n' => Some('\x0a'),
                    'v' => Some('\x0b'), 'f' => Some('\x0c'), 'r' => Some('\x0d'), 'e' => Some('\x1b'), ' ' => Some(' '),
                    '"' => Some('"'), '\\' => Some('\\'), '/' => Some('/'), 'N' => Some('\u{85}'), '_' => Some('\u{a0}'),
                    'L' => Some('\u{2028}'), 'P' => Some('\u{2029}'), _ => None,
                };
                let code_len = match ch { 'x' => Some(2), 'u' => Some(4), 'U' => Some(8), _ => None };
                if let Some(c) = rep {
                    chunks.push(c.to_string());
                    self.forward(1)?;
                } else if let Some(length) = code_len {
                    self.forward(1)?;
                    for k in 0..length {
                        let c = self.peek(k)?;
                        if !c.is_ascii_hexdigit() {
                            let m = self.r.mark();
                            serr!(self, Some("while scanning a double-quoted scalar".into()), Some(start.clone()),
                                  format!("expected escape sequence of {length} hexadecimal numbers, but found {}", chr_repr(c)), m)
                        }
                    }
                    let code = u32::from_str_radix(&self.r.prefix(length)?, 16).unwrap();
                    match char::from_u32(code) {
                        Some(c) => chunks.push(c.to_string()),
                        None => return Err(if code > 0x10ffff { "ValueError: chr() arg not in range(0x110000)".into() } else { "Unsupported: lone surrogate escape".into() }),
                    }
                    self.forward(length)?;
                } else if "\r\n\u{85}\u{2028}\u{2029}".contains(ch) {
                    self.scan_line_break()?;
                    chunks.extend(self.scan_flow_scalar_breaks(double, start)?);
                } else {
                    let m = self.r.mark();
                    serr!(self, Some("while scanning a double-quoted scalar".into()), Some(start.clone()), format!("found unknown escape character {}", chr_repr(ch)), m)
                }
            } else {
                return Ok(chunks);
            }
        }
    }

    fn scan_flow_scalar_spaces(&mut self, double: bool, start: &Mark) -> R<Vec<String>> {
        let mut chunks = vec![];
        let mut length = 0;
        while " \t".contains(self.peek(length)?) { length += 1; }
        let whitespaces = self.r.prefix(length)?;
        self.forward(length)?;
        let ch = self.peek(0)?;
        if ch == '\0' {
            let m = self.r.mark();
            serr!(self, Some("while scanning a quoted scalar".into()), Some(start.clone()), "found unexpected end of stream".into(), m)
        } else if "\r\n\u{85}\u{2028}\u{2029}".contains(ch) {
            let line_break = self.scan_line_break()?;
            let breaks = self.scan_flow_scalar_breaks(double, start)?;
            if line_break != "\n" { chunks.push(line_break); } else if breaks.is_empty() { chunks.push(" ".into()); }
            chunks.extend(breaks);
        } else {
            chunks.push(whitespaces);
        }
        Ok(chunks)
    }

    fn scan_flow_scalar_breaks(&mut self, _double: bool, start: &Mark) -> R<Vec<String>> {
        let mut chunks = vec![];
        loop {
            let prefix = self.r.prefix(3)?;
            if (prefix == "---" || prefix == "...") && WS_Z.contains(self.peek(3)?) {
                let m = self.r.mark();
                serr!(self, Some("while scanning a quoted scalar".into()), Some(start.clone()), "found unexpected document separator".into(), m)
            }
            while " \t".contains(self.peek(0)?) { self.forward(1)?; }
            if "\r\n\u{85}\u{2028}\u{2029}".contains(self.peek(0)?) { chunks.push(self.scan_line_break()?); } else { return Ok(chunks); }
        }
    }

    fn scan_plain(&mut self) -> R<Token> {
        let mut chunks: Vec<String> = vec![];
        let start = self.r.mark();
        let mut end = start.clone();
        let indent = self.indent + 1;
        let mut spaces: Vec<String> = vec![];
        loop {
            let mut length = 0;
            if self.peek(0)? == '#' { break; }
            loop {
                let ch = self.peek(length)?;
                let stop_after_colon = if self.flow_level > 0 { "\0 \t\r\n\u{85}\u{2028}\u{2029},[]{}" } else { WS_Z };
                if WS_Z.contains(ch) || (ch == ':' && stop_after_colon.contains(self.peek(length + 1)?)) || (self.flow_level > 0 && ",?[]{}".contains(ch)) {
                    break;
                }
                length += 1;
            }
            if length == 0 { break; }
            self.allow_simple_key = false;
            chunks.append(&mut spaces);
            chunks.push(self.r.prefix(length)?);
            self.forward(length)?;
            end = self.r.mark();
            match self.scan_plain_spaces(indent, &start)? {
                None => break,
                Some(sp) => {
                    spaces = sp;
                    if spaces.is_empty() || self.peek(0)? == '#' || (self.flow_level == 0 && (self.col() as i64) < indent) { break; }
                }
            }
        }
        let mut t = tok(TK::Scalar, start, end);
        t.value = chunks.concat();
        t.plain = true;
        Ok(t)
    }

    /// `None` is Python's bare `return` (a document separator follows), which ends the plain scalar.
    fn scan_plain_spaces(&mut self, _indent: i64, _start: &Mark) -> R<Option<Vec<String>>> {
        let mut chunks = vec![];
        let mut length = 0;
        while self.peek(length)? == ' ' { length += 1; }
        let whitespaces = self.r.prefix(length)?;
        self.forward(length)?;
        let ch = self.peek(0)?;
        if "\r\n\u{85}\u{2028}\u{2029}".contains(ch) {
            let line_break = self.scan_line_break()?;
            self.allow_simple_key = true;
            let prefix = self.r.prefix(3)?;
            if (prefix == "---" || prefix == "...") && WS_Z.contains(self.peek(3)?) { return Ok(None); }
            let mut breaks = vec![];
            while " \r\n\u{85}\u{2028}\u{2029}".contains(self.peek(0)?) {
                if self.peek(0)? == ' ' { self.forward(1)?; } else {
                    breaks.push(self.scan_line_break()?);
                    let prefix = self.r.prefix(3)?;
                    if (prefix == "---" || prefix == "...") && WS_Z.contains(self.peek(3)?) { return Ok(None); }
                }
            }
            if line_break != "\n" { chunks.push(line_break); } else if breaks.is_empty() { chunks.push(" ".into()); }
            chunks.extend(breaks);
        } else if !whitespaces.is_empty() {
            chunks.push(whitespaces);
        }
        Ok(Some(chunks))
    }

    fn scan_tag_handle(&mut self, name: &str, start: &Mark) -> R<String> {
        let ch = self.peek(0)?;
        if ch != '!' {
            let m = self.r.mark();
            serr!(self, Some(format!("while scanning a {name}")), Some(start.clone()), format!("expected '!', but found {}", chr_repr(ch)), m)
        }
        let mut length = 1;
        let mut ch = self.peek(length)?;
        if ch != ' ' {
            while Self::is_ns_word(ch) { length += 1; ch = self.peek(length)?; }
            if ch != '!' {
                self.forward(length)?;
                let m = self.r.mark();
                serr!(self, Some(format!("while scanning a {name}")), Some(start.clone()), format!("expected '!', but found {}", chr_repr(ch)), m)
            }
            length += 1;
        }
        let value = self.r.prefix(length)?;
        self.forward(length)?;
        Ok(value)
    }

    fn scan_tag_uri(&mut self, name: &str, start: &Mark) -> R<String> {
        let mut chunks: Vec<String> = vec![];
        let mut length = 0;
        let mut ch = self.peek(length)?;
        while ch.is_ascii_alphanumeric() || "-;/?:@&=+$,_.!~*'()[]%".contains(ch) {
            if ch == '%' {
                chunks.push(self.r.prefix(length)?);
                self.forward(length)?;
                length = 0;
                chunks.push(self.scan_uri_escapes(name, start)?);
            } else { length += 1; }
            ch = self.peek(length)?;
        }
        if length > 0 { chunks.push(self.r.prefix(length)?); self.forward(length)?; }
        if chunks.is_empty() {
            let m = self.r.mark();
            serr!(self, Some(format!("while parsing a {name}")), Some(start.clone()), format!("expected URI, but found {}", chr_repr(ch)), m)
        }
        Ok(chunks.concat())
    }

    fn scan_uri_escapes(&mut self, name: &str, start: &Mark) -> R<String> {
        let mut codes: Vec<u8> = vec![];
        let mark = self.r.mark();
        while self.peek(0)? == '%' {
            self.forward(1)?;
            for k in 0..2 {
                let c = self.peek(k)?;
                if !c.is_ascii_hexdigit() {
                    let m = self.r.mark();
                    serr!(self, Some(format!("while scanning a {name}")), Some(start.clone()),
                          format!("expected URI escape sequence of 2 hexadecimal numbers, but found {}", chr_repr(c)), m)
                }
            }
            codes.push(u8::from_str_radix(&self.r.prefix(2)?, 16).unwrap());
            self.forward(2)?;
        }
        match String::from_utf8(codes.clone()) {
            Ok(v) => Ok(v),
            Err(_) => {
                let prob = utf8_decode_error(&codes);
                Err(self.r.err(YamlErr { kind: "ScannerError", context: Some(format!("while scanning a {name}")), context_mark: Some(start.clone()), problem: Some(prob), problem_mark: Some(mark) }))
            }
        }
    }

    fn scan_line_break(&mut self) -> R<String> {
        let ch = self.peek(0)?;
        if "\r\n\u{85}".contains(ch) {
            if self.r.prefix(2)? == "\r\n" { self.forward(2)?; } else { self.forward(1)?; }
            return Ok("\n".into());
        } else if "\u{2028}\u{2029}".contains(ch) {
            self.forward(1)?;
            return Ok(ch.to_string());
        }
        Ok(String::new())
    }
}

// ------------------------------------------------------------------ parser

#[derive(Clone, Copy, PartialEq, Debug)]
enum EK { StreamStart, StreamEnd, DocumentStart, DocumentEnd, Alias, Scalar, SequenceStart, SequenceEnd, MappingStart, MappingEnd }

#[derive(Clone, Debug)]
struct Event {
    kind: EK,
    anchor: Option<String>,
    tag: Option<String>,
    implicit: (bool, bool),
    value: String,
    start: Mark,
    style: Option<char>,
}

fn ev(kind: EK, start: Mark) -> Event { Event { kind, anchor: None, tag: None, implicit: (false, false), value: String::new(), start, style: None } }

#[derive(Clone, Copy, PartialEq, Debug)]
enum PS {
    StreamStart, ImplicitDocumentStart, DocumentStart, DocumentEnd, DocumentContent, BlockNode,
    BlockSequenceFirstEntry, BlockSequenceEntry, IndentlessSequenceEntry, BlockMappingFirstKey, BlockMappingKey, BlockMappingValue,
    FlowSequenceFirstEntry, FlowSequenceEntry, FlowSequenceEntryMappingKey, FlowSequenceEntryMappingValue, FlowSequenceEntryMappingEnd,
    FlowMappingFirstKey, FlowMappingKey, FlowMappingValue, FlowMappingEmptyValue,
}

struct Parser {
    s: Scanner,
    current: Option<Event>,
    tag_handles: Vec<(String, String)>,
    states: Vec<PS>,
    marks: Vec<Mark>,
    state: Option<PS>,
}

macro_rules! perr {
    ($p:expr, $ctx:expr, $cm:expr, $prob:expr, $pm:expr) => {
        return Err($p.s.r.err(YamlErr { kind: "ParserError", context: $ctx, context_mark: $cm, problem: Some($prob), problem_mark: Some($pm) }))
    };
}

fn default_tags() -> Vec<(String, String)> { vec![("!".into(), "!".into()), ("!!".into(), "tag:yaml.org,2002:".into())] }

impl Parser {
    fn check_event(&mut self, choices: &[EK]) -> R<bool> {
        if self.current.is_none() { if let Some(st) = self.state { self.current = Some(self.run(st)?); } }
        Ok(match &self.current { Some(e) => choices.is_empty() || choices.contains(&e.kind), None => false })
    }
    fn peek_event(&mut self) -> R<Event> {
        if self.current.is_none() { if let Some(st) = self.state { self.current = Some(self.run(st)?); } }
        Ok(self.current.clone().unwrap())
    }
    fn get_event(&mut self) -> R<Event> {
        if self.current.is_none() { if let Some(st) = self.state { self.current = Some(self.run(st)?); } }
        Ok(self.current.take().unwrap())
    }

    fn tok(&mut self) -> R<Token> { Ok(self.s.peek_token()?.unwrap()) }
    fn get(&mut self) -> R<Token> { Ok(self.s.get_token()?.unwrap()) }
    fn pop_state(&mut self) -> PS { self.states.pop().unwrap() }

    fn run(&mut self, st: PS) -> R<Event> {
        match st {
            PS::StreamStart => {
                let t = self.get()?;
                self.state = Some(PS::ImplicitDocumentStart);
                Ok(ev(EK::StreamStart, t.start))
            }
            PS::ImplicitDocumentStart => {
                if !self.s.check_token(&[TK::Directive, TK::DocumentStart, TK::StreamEnd])? {
                    self.tag_handles = default_tags();
                    let t = self.tok()?;
                    self.states.push(PS::DocumentEnd);
                    self.state = Some(PS::BlockNode);
                    Ok(ev(EK::DocumentStart, t.start))
                } else { self.run(PS::DocumentStart) }
            }
            PS::DocumentStart => {
                while self.s.check_token(&[TK::DocumentEnd])? { self.get()?; }
                if !self.s.check_token(&[TK::StreamEnd])? {
                    let start = self.tok()?.start;
                    self.process_directives()?;
                    if !self.s.check_token(&[TK::DocumentStart])? {
                        let t = self.tok()?;
                        perr!(self, None, None, format!("expected '<document start>', but found {}", py_repr_string(t.kind.id()).unwrap()), t.start)
                    }
                    self.get()?;
                    self.states.push(PS::DocumentEnd);
                    self.state = Some(PS::DocumentContent);
                    Ok(ev(EK::DocumentStart, start))
                } else {
                    let t = self.get()?;
                    self.state = None;
                    Ok(ev(EK::StreamEnd, t.start))
                }
            }
            PS::DocumentEnd => {
                let t = self.tok()?;
                if self.s.check_token(&[TK::DocumentEnd])? { self.get()?; }
                self.state = Some(PS::DocumentStart);
                Ok(ev(EK::DocumentEnd, t.start))
            }
            PS::DocumentContent => {
                if self.s.check_token(&[TK::Directive, TK::DocumentStart, TK::DocumentEnd, TK::StreamEnd])? {
                    let m = self.tok()?.start;
                    self.state = Some(self.pop_state());
                    Ok(self.empty_scalar(m))
                } else { self.parse_node(true, false) }
            }
            PS::BlockNode => self.parse_node(true, false),
            PS::BlockSequenceFirstEntry => { let t = self.get()?; self.marks.push(t.start); self.run(PS::BlockSequenceEntry) }
            PS::BlockSequenceEntry => {
                if self.s.check_token(&[TK::BlockEntry])? {
                    let t = self.get()?;
                    if !self.s.check_token(&[TK::BlockEntry, TK::BlockEnd])? {
                        self.states.push(PS::BlockSequenceEntry);
                        return self.parse_node(true, false);
                    }
                    self.state = Some(PS::BlockSequenceEntry);
                    return Ok(self.empty_scalar(t.end));
                }
                if !self.s.check_token(&[TK::BlockEnd])? {
                    let t = self.tok()?;
                    let m = self.marks.last().cloned();
                    perr!(self, Some("while parsing a block collection".into()), m, format!("expected <block end>, but found {}", py_repr_string(t.kind.id()).unwrap()), t.start)
                }
                let t = self.get()?;
                self.state = Some(self.pop_state());
                self.marks.pop();
                Ok(ev(EK::SequenceEnd, t.start))
            }
            PS::IndentlessSequenceEntry => {
                if self.s.check_token(&[TK::BlockEntry])? {
                    let t = self.get()?;
                    if !self.s.check_token(&[TK::BlockEntry, TK::Key, TK::Value, TK::BlockEnd])? {
                        self.states.push(PS::IndentlessSequenceEntry);
                        return self.parse_node(true, false);
                    }
                    self.state = Some(PS::IndentlessSequenceEntry);
                    return Ok(self.empty_scalar(t.end));
                }
                let t = self.tok()?;
                self.state = Some(self.pop_state());
                Ok(ev(EK::SequenceEnd, t.start))
            }
            PS::BlockMappingFirstKey => { let t = self.get()?; self.marks.push(t.start); self.run(PS::BlockMappingKey) }
            PS::BlockMappingKey => {
                if self.s.check_token(&[TK::Key])? {
                    let t = self.get()?;
                    if !self.s.check_token(&[TK::Key, TK::Value, TK::BlockEnd])? {
                        self.states.push(PS::BlockMappingValue);
                        return self.parse_node(true, true);
                    }
                    self.state = Some(PS::BlockMappingValue);
                    return Ok(self.empty_scalar(t.end));
                }
                if !self.s.check_token(&[TK::BlockEnd])? {
                    let t = self.tok()?;
                    let m = self.marks.last().cloned();
                    perr!(self, Some("while parsing a block mapping".into()), m, format!("expected <block end>, but found {}", py_repr_string(t.kind.id()).unwrap()), t.start)
                }
                let t = self.get()?;
                self.state = Some(self.pop_state());
                self.marks.pop();
                Ok(ev(EK::MappingEnd, t.start))
            }
            PS::BlockMappingValue => {
                if self.s.check_token(&[TK::Value])? {
                    let t = self.get()?;
                    if !self.s.check_token(&[TK::Key, TK::Value, TK::BlockEnd])? {
                        self.states.push(PS::BlockMappingKey);
                        return self.parse_node(true, true);
                    }
                    self.state = Some(PS::BlockMappingKey);
                    return Ok(self.empty_scalar(t.end));
                }
                self.state = Some(PS::BlockMappingKey);
                let t = self.tok()?;
                Ok(self.empty_scalar(t.start))
            }
            PS::FlowSequenceFirstEntry => { let t = self.get()?; self.marks.push(t.start); self.flow_sequence_entry(true) }
            PS::FlowSequenceEntry => self.flow_sequence_entry(false),
            PS::FlowSequenceEntryMappingKey => {
                let t = self.get()?;
                if !self.s.check_token(&[TK::Value, TK::FlowEntry, TK::FlowSequenceEnd])? {
                    self.states.push(PS::FlowSequenceEntryMappingValue);
                    return self.parse_node(false, false);
                }
                self.state = Some(PS::FlowSequenceEntryMappingValue);
                Ok(self.empty_scalar(t.end))
            }
            PS::FlowSequenceEntryMappingValue => {
                if self.s.check_token(&[TK::Value])? {
                    let t = self.get()?;
                    if !self.s.check_token(&[TK::FlowEntry, TK::FlowSequenceEnd])? {
                        self.states.push(PS::FlowSequenceEntryMappingEnd);
                        return self.parse_node(false, false);
                    }
                    self.state = Some(PS::FlowSequenceEntryMappingEnd);
                    return Ok(self.empty_scalar(t.end));
                }
                self.state = Some(PS::FlowSequenceEntryMappingEnd);
                let t = self.tok()?;
                Ok(self.empty_scalar(t.start))
            }
            PS::FlowSequenceEntryMappingEnd => {
                self.state = Some(PS::FlowSequenceEntry);
                let t = self.tok()?;
                Ok(ev(EK::MappingEnd, t.start))
            }
            PS::FlowMappingFirstKey => { let t = self.get()?; self.marks.push(t.start); self.flow_mapping_key(true) }
            PS::FlowMappingKey => self.flow_mapping_key(false),
            PS::FlowMappingValue => {
                if self.s.check_token(&[TK::Value])? {
                    let t = self.get()?;
                    if !self.s.check_token(&[TK::FlowEntry, TK::FlowMappingEnd])? {
                        self.states.push(PS::FlowMappingKey);
                        return self.parse_node(false, false);
                    }
                    self.state = Some(PS::FlowMappingKey);
                    return Ok(self.empty_scalar(t.end));
                }
                self.state = Some(PS::FlowMappingKey);
                let t = self.tok()?;
                Ok(self.empty_scalar(t.start))
            }
            PS::FlowMappingEmptyValue => {
                self.state = Some(PS::FlowMappingKey);
                let t = self.tok()?;
                Ok(self.empty_scalar(t.start))
            }
        }
    }

    fn flow_sequence_entry(&mut self, first: bool) -> R<Event> {
        if !self.s.check_token(&[TK::FlowSequenceEnd])? {
            if !first {
                if self.s.check_token(&[TK::FlowEntry])? { self.get()?; } else {
                    let t = self.tok()?;
                    let m = self.marks.last().cloned();
                    perr!(self, Some("while parsing a flow sequence".into()), m, format!("expected ',' or ']', but got {}", py_repr_string(t.kind.id()).unwrap()), t.start)
                }
            }
            if self.s.check_token(&[TK::Key])? {
                let t = self.tok()?;
                self.state = Some(PS::FlowSequenceEntryMappingKey);
                let mut e = ev(EK::MappingStart, t.start);
                e.implicit = (true, true);
                return Ok(e);
            } else if !self.s.check_token(&[TK::FlowSequenceEnd])? {
                self.states.push(PS::FlowSequenceEntry);
                return self.parse_node(false, false);
            }
        }
        let t = self.get()?;
        self.state = Some(self.pop_state());
        self.marks.pop();
        Ok(ev(EK::SequenceEnd, t.start))
    }

    fn flow_mapping_key(&mut self, first: bool) -> R<Event> {
        if !self.s.check_token(&[TK::FlowMappingEnd])? {
            if !first {
                if self.s.check_token(&[TK::FlowEntry])? { self.get()?; } else {
                    let t = self.tok()?;
                    let m = self.marks.last().cloned();
                    perr!(self, Some("while parsing a flow mapping".into()), m, format!("expected ',' or '}}', but got {}", py_repr_string(t.kind.id()).unwrap()), t.start)
                }
            }
            if self.s.check_token(&[TK::Key])? {
                let t = self.get()?;
                if !self.s.check_token(&[TK::Value, TK::FlowEntry, TK::FlowMappingEnd])? {
                    self.states.push(PS::FlowMappingValue);
                    return self.parse_node(false, false);
                }
                self.state = Some(PS::FlowMappingValue);
                return Ok(self.empty_scalar(t.end));
            } else if !self.s.check_token(&[TK::FlowMappingEnd])? {
                self.states.push(PS::FlowMappingEmptyValue);
                return self.parse_node(false, false);
            }
        }
        let t = self.get()?;
        self.state = Some(self.pop_state());
        self.marks.pop();
        Ok(ev(EK::MappingEnd, t.start))
    }

    fn empty_scalar(&self, m: Mark) -> Event {
        let mut e = ev(EK::Scalar, m);
        e.implicit = (true, false);
        e
    }

    fn process_directives(&mut self) -> R<()> {
        let mut yaml_version: Option<(i64, i64)> = None;
        self.tag_handles = vec![];
        while self.s.check_token(&[TK::Directive])? {
            let t = self.get()?;
            if t.dname == "YAML" {
                if yaml_version.is_some() { perr!(self, None, None, "found duplicate YAML directive".into(), t.start) }
                let (major, _minor) = t.yaml_version.unwrap();
                if major != 1 { perr!(self, None, None, "found incompatible YAML document (version 1.* is required)".into(), t.start) }
                yaml_version = t.yaml_version;
            } else if t.dname == "TAG" {
                let (handle, prefix) = t.tag_directive.clone().unwrap();
                if self.tag_handles.iter().any(|(h, _)| *h == handle) {
                    perr!(self, None, None, format!("duplicate tag handle {}", py_repr_string(&handle)?), t.start)
                }
                self.tag_handles.push((handle, prefix));
            }
        }
        for (k, v) in default_tags() { if !self.tag_handles.iter().any(|(h, _)| *h == k) { self.tag_handles.push((k, v)); } }
        Ok(())
    }

    fn parse_node(&mut self, block: bool, indentless_sequence: bool) -> R<Event> {
        if self.s.check_token(&[TK::Alias])? {
            let t = self.get()?;
            let mut e = ev(EK::Alias, t.start);
            e.anchor = Some(t.value);
            self.state = Some(self.pop_state());
            return Ok(e);
        }
        let mut anchor = None;
        let mut tag_tok: Option<(Option<String>, String)> = None;
        let mut start_mark: Option<Mark> = None;
        let mut tag_mark: Option<Mark> = None;
        if self.s.check_token(&[TK::Anchor])? {
            let t = self.get()?;
            start_mark = Some(t.start.clone());
            anchor = Some(t.value);
            if self.s.check_token(&[TK::Tag])? {
                let t = self.get()?;
                tag_mark = Some(t.start.clone());
                tag_tok = t.tag;
            }
        } else if self.s.check_token(&[TK::Tag])? {
            let t = self.get()?;
            start_mark = Some(t.start.clone());
            tag_mark = Some(t.start.clone());
            tag_tok = t.tag;
            if self.s.check_token(&[TK::Anchor])? {
                let t = self.get()?;
                anchor = Some(t.value);
            }
        }
        let mut tag: Option<String> = None;
        if let Some((handle, suffix)) = tag_tok {
            match handle {
                Some(h) => match self.tag_handles.iter().find(|(k, _)| *k == h) {
                    Some((_, p)) => tag = Some(format!("{p}{suffix}")),
                    None => perr!(self, Some("while parsing a node".into()), start_mark.clone(), format!("found undefined tag handle {}", py_repr_string(&h)?), tag_mark.unwrap()),
                },
                None => tag = Some(suffix),
            }
        }
        let start_mark = match start_mark { Some(m) => m, None => self.tok()?.start };
        let implicit = tag.is_none() || tag.as_deref() == Some("!");
        if indentless_sequence && self.s.check_token(&[TK::BlockEntry])? {
            let mut e = ev(EK::SequenceStart, start_mark);
            e.anchor = anchor; e.tag = tag; e.implicit = (implicit, implicit);
            self.state = Some(PS::IndentlessSequenceEntry);
            return Ok(e);
        }
        if self.s.check_token(&[TK::Scalar])? {
            let t = self.get()?;
            let imp = if (t.plain && tag.is_none()) || tag.as_deref() == Some("!") { (true, false) } else if tag.is_none() { (false, true) } else { (false, false) };
            let mut e = ev(EK::Scalar, start_mark);
            e.anchor = anchor; e.tag = tag; e.implicit = imp; e.value = t.value; e.style = t.style;
            self.state = Some(self.pop_state());
            return Ok(e);
        }
        let coll = if self.s.check_token(&[TK::FlowSequenceStart])? { Some((EK::SequenceStart, PS::FlowSequenceFirstEntry)) }
            else if self.s.check_token(&[TK::FlowMappingStart])? { Some((EK::MappingStart, PS::FlowMappingFirstKey)) }
            else if block && self.s.check_token(&[TK::BlockSequenceStart])? { Some((EK::SequenceStart, PS::BlockSequenceFirstEntry)) }
            else if block && self.s.check_token(&[TK::BlockMappingStart])? { Some((EK::MappingStart, PS::BlockMappingFirstKey)) }
            else { None };
        if let Some((k, st)) = coll {
            let mut e = ev(k, start_mark);
            e.anchor = anchor; e.tag = tag; e.implicit = (implicit, implicit);
            self.state = Some(st);
            return Ok(e);
        }
        if anchor.is_some() || tag.is_some() {
            let mut e = ev(EK::Scalar, start_mark);
            e.anchor = anchor; e.tag = tag; e.implicit = (implicit, false);
            self.state = Some(self.pop_state());
            return Ok(e);
        }
        let node = if block { "block" } else { "flow" };
        let t = self.tok()?;
        perr!(self, Some(format!("while parsing a {node} node")), Some(start_mark), format!("expected the node content, but found {}", py_repr_string(t.kind.id()).unwrap()), t.start)
    }
}

// ------------------------------------------------------------------ composer

#[derive(Clone, Debug)]
enum NodeVal { Scalar(String), Seq(Vec<usize>), Map(Vec<(usize, usize)>) }

#[derive(Clone, Debug)]
struct Node { tag: String, val: NodeVal, start: Mark }

impl Node {
    fn id(&self) -> &'static str { match self.val { NodeVal::Scalar(_) => "scalar", NodeVal::Seq(_) => "sequence", NodeVal::Map(_) => "mapping" } }
}

struct Composer { p: Parser, nodes: Vec<Node>, anchors: HashMap<String, usize> }

macro_rules! cerr {
    ($c:expr, $kind:expr, $ctx:expr, $cm:expr, $prob:expr, $pm:expr) => {
        return Err($c.p.s.r.err(YamlErr { kind: $kind, context: $ctx, context_mark: $cm, problem: Some($prob), problem_mark: Some($pm) }))
    };
}

/// `Resolver.resolve(kind, value, implicit)` for the loader.
fn resolve(kind: &str, value: &str, implicit: (bool, bool)) -> String {
    if kind == "scalar" && implicit.0 {
        let t = crate::pyyaml_dump::resolve_implicit_tag(value);
        if t != "str" { return format!("tag:yaml.org,2002:{t}"); }
    }
    match kind { "scalar" => "tag:yaml.org,2002:str", "sequence" => "tag:yaml.org,2002:seq", _ => "tag:yaml.org,2002:map" }.into()
}

impl Composer {
    fn get_single_node(&mut self) -> R<Option<usize>> {
        self.p.get_event()?;
        let mut document = None;
        if !self.p.check_event(&[EK::StreamEnd])? { document = Some(self.compose_document()?); }
        if !self.p.check_event(&[EK::StreamEnd])? {
            let e = self.p.get_event()?;
            let dm = self.nodes[document.unwrap()].start.clone();
            cerr!(self, "ComposerError", Some("expected a single document in the stream".into()), Some(dm), "but found another document".into(), e.start)
        }
        self.p.get_event()?;
        Ok(document)
    }

    fn compose_document(&mut self) -> R<usize> {
        self.p.get_event()?;
        let n = self.compose_node()?;
        self.p.get_event()?;
        self.anchors.clear();
        Ok(n)
    }

    fn compose_node(&mut self) -> R<usize> {
        if self.p.check_event(&[EK::Alias])? {
            let e = self.p.get_event()?;
            let a = e.anchor.unwrap();
            return match self.anchors.get(&a) {
                Some(&n) => Ok(n),
                None => cerr!(self, "ComposerError", None, None, format!("found undefined alias {}", py_repr_string(&a)?), e.start),
            };
        }
        let e = self.p.peek_event()?;
        if let Some(a) = &e.anchor {
            if let Some(&n) = self.anchors.get(a) {
                let first = self.nodes[n].start.clone();
                cerr!(self, "ComposerError", Some(format!("found duplicate anchor {}; first occurrence", py_repr_string(a)?)), Some(first), "second occurrence".into(), e.start)
            }
        }
        let anchor = e.anchor.clone();
        if self.p.check_event(&[EK::Scalar])? {
            let e = self.p.get_event()?;
            let tag = match e.tag.as_deref() { None | Some("!") => resolve("scalar", &e.value, e.implicit), Some(t) => t.to_string() };
            self.nodes.push(Node { tag, val: NodeVal::Scalar(e.value), start: e.start });
            let id = self.nodes.len() - 1;
            if let Some(a) = anchor { self.anchors.insert(a, id); }
            Ok(id)
        } else if self.p.check_event(&[EK::SequenceStart])? {
            let e = self.p.get_event()?;
            let tag = match e.tag.as_deref() { None | Some("!") => resolve("sequence", "", e.implicit), Some(t) => t.to_string() };
            self.nodes.push(Node { tag, val: NodeVal::Seq(vec![]), start: e.start });
            let id = self.nodes.len() - 1;
            if let Some(a) = anchor { self.anchors.insert(a, id); }
            while !self.p.check_event(&[EK::SequenceEnd])? {
                let c = self.compose_node()?;
                if let NodeVal::Seq(v) = &mut self.nodes[id].val { v.push(c); }
            }
            self.p.get_event()?;
            Ok(id)
        } else {
            let e = self.p.get_event()?;
            let tag = match e.tag.as_deref() { None | Some("!") => resolve("mapping", "", e.implicit), Some(t) => t.to_string() };
            self.nodes.push(Node { tag, val: NodeVal::Map(vec![]), start: e.start });
            let id = self.nodes.len() - 1;
            if let Some(a) = anchor { self.anchors.insert(a, id); }
            while !self.p.check_event(&[EK::MappingEnd])? {
                let k = self.compose_node()?;
                let v = self.compose_node()?;
                if let NodeVal::Map(m) = &mut self.nodes[id].val { m.push((k, v)); }
            }
            self.p.get_event()?;
            Ok(id)
        }
    }
}

// ------------------------------------------------------------------ constructor

#[derive(Clone, Debug)]
enum Obj { V(PyVal), List(Vec<usize>), Dict(Vec<(usize, usize)>) }

struct Constructor { c: Composer, objs: Vec<Obj>, constructed: HashMap<usize, usize>, recursive: Vec<usize>, pending: Vec<(usize, usize)>,
                     /// astropy `TableLoader` (`AstropyLoader` + `!!omap` -> OrderedDict); node ids of `!!omap` nodes.
                     astropy: bool, omaps: Vec<usize> }

const T: &str = "tag:yaml.org,2002:";

fn py_ws_trim(s: &str) -> &str { s.trim_matches(|c: char| c.is_whitespace()) }

fn py_int(s: &str, base: u32) -> R<i64> {
    let err = || format!("ValueError: invalid literal for int() with base {base}: {}", py_repr_string(s).unwrap_or_default());
    let t = py_ws_trim(s);
    let (neg, mut d) = match t.strip_prefix('-') { Some(r) => (true, r), None => (false, t.strip_prefix('+').unwrap_or(t)) };
    let pre = match base { 16 => Some(["0x", "0X"]), 8 => Some(["0o", "0O"]), 2 => Some(["0b", "0B"]), _ => None };
    if let Some(p) = pre { for q in p { if let Some(r) = d.strip_prefix(q) { d = r; break; } } }
    if d.is_empty() || !d.chars().all(|c| c.is_digit(base)) { return Err(err()); }
    let v = i128::from_str_radix(d, base).map_err(|_| "Unsupported: integer outside i64".to_string())?;
    let v = if neg { -v } else { v };
    i64::try_from(v).map_err(|_| "Unsupported: integer outside i64".to_string())
}

fn py_float(s: &str) -> R<f64> {
    let t = py_ws_trim(s);
    let ok = !t.is_empty() && t.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c));
    match t.parse::<f64>() {
        Ok(v) if ok => Ok(v),
        _ => Err(format!("ValueError: could not convert string to float: {}", py_repr_string(s)?)),
    }
}

impl Constructor {
    fn node(&self, n: usize) -> &Node { &self.c.nodes[n] }

    fn cerr(&self, ctx: Option<String>, cm: Option<Mark>, prob: String, pm: Mark) -> String {
        self.c.p.s.r.err(YamlErr { kind: "ConstructorError", context: ctx, context_mark: cm, problem: Some(prob), problem_mark: Some(pm) })
    }

    fn construct_document(&mut self, n: usize) -> R<usize> {
        let data = self.construct_object(n)?;
        while !self.pending.is_empty() {
            let gens = std::mem::take(&mut self.pending);
            for (obj, node) in gens { self.fill(obj, node)?; }
        }
        Ok(data)
    }

    fn construct_scalar(&self, n: usize) -> R<String> {
        let node = self.node(n);
        if let NodeVal::Map(m) = &node.val {
            for &(k, v) in m { if self.node(k).tag == format!("{T}value") { return self.construct_scalar(v); } }
        }
        match &node.val {
            NodeVal::Scalar(s) => Ok(s.clone()),
            _ => Err(self.cerr(None, None, format!("expected a scalar node, but found {}", node.id()), node.start.clone())),
        }
    }

    fn construct_object(&mut self, n: usize) -> R<usize> {
        if let Some(&o) = self.constructed.get(&n) { return Ok(o); }
        if self.recursive.contains(&n) {
            return Err(self.cerr(None, None, "found unconstructable recursive node".into(), self.node(n).start.clone()));
        }
        self.recursive.push(n);
        let tag = self.node(n).tag.clone();
        let short = tag.strip_prefix(T).unwrap_or("");
        let obj = match (tag.starts_with(T), short) {
            (true, "null") => { self.construct_scalar(n)?; Obj::V(PyVal::None) }
            (true, "bool") => {
                let v = self.construct_scalar(n)?;
                match v.to_lowercase().as_str() {
                    "yes" | "true" | "on" => Obj::V(PyVal::Bool(true)),
                    "no" | "false" | "off" => Obj::V(PyVal::Bool(false)),
                    l => return Err(format!("KeyError: {}", py_repr_string(l)?)),
                }
            }
            (true, "int") => Obj::V(PyVal::Int(self.construct_int(n)?)),
            (true, "float") => Obj::V(PyVal::Float(self.construct_float(n)?)),
            (true, "str") => Obj::V(PyVal::Str(self.construct_scalar(n)?)),
            (true, "seq") => { let o = self.alloc(Obj::List(vec![])); self.pending.push((o, n)); self.constructed.insert(n, o); self.recursive.retain(|&x| x != n); return Ok(o); }
            (true, "map") => { let o = self.alloc(Obj::Dict(vec![])); self.pending.push((o, n)); self.constructed.insert(n, o); self.recursive.retain(|&x| x != n); return Ok(o); }
            (true, "omap") if self.astropy => {
                let o = self.alloc(Obj::Dict(vec![])); self.omaps.push(n); self.pending.push((o, n)); self.constructed.insert(n, o); self.recursive.retain(|&x| x != n); return Ok(o);
            }
            _ if self.astropy && (tag.starts_with('!') || tag.starts_with("tag:yaml.org,2002:python/")) =>
                return Err(format!("Unsupported: astropy YAML tag {tag} (AstropyLoader constructor not modelled)")),
            (true, "binary" | "timestamp" | "omap" | "pairs" | "set") => return Err(format!("Unsupported: PyYAML constructs !!{short} (bytes/datetime/ordered pairs/set) which this port does not model")),
            _ => return Err(self.cerr(None, None, format!("could not determine a constructor for the tag {}", py_repr_string(&tag)?), self.node(n).start.clone())),
        };
        let o = self.alloc(obj);
        self.constructed.insert(n, o);
        self.recursive.retain(|&x| x != n);
        Ok(o)
    }

    fn alloc(&mut self, o: Obj) -> usize { self.objs.push(o); self.objs.len() - 1 }

    fn construct_int(&self, n: usize) -> R<i64> {
        let raw = self.construct_scalar(n)?;
        let mut value: String = raw.replace('_', "");
        let first = value.chars().next().ok_or("IndexError: string index out of range")?;
        let sign: i64 = if first == '-' { -1 } else { 1 };
        if "+-".contains(first) { value = value[1..].to_string(); }
        let mul = |v: i64| v.checked_mul(sign).ok_or_else(|| "Unsupported: integer outside i64".to_string());
        if value == "0" { return Ok(0); }
        if let Some(r) = value.strip_prefix("0b") { return mul(py_int(r, 2)?); }
        if let Some(r) = value.strip_prefix("0x") { return mul(py_int(r, 16)?); }
        let f = value.chars().next().ok_or("IndexError: string index out of range")?;
        if f == '0' { return mul(py_int(&value, 8)?); }
        if value.contains(':') {
            let mut digits: Vec<i64> = value.split(':').map(|p| py_int(p, 10)).collect::<R<_>>()?;
            digits.reverse();
            let (mut base, mut v) = (1i64, 0i64);
            for d in digits {
                v = d.checked_mul(base).and_then(|x| x.checked_add(v)).ok_or("Unsupported: integer outside i64")?;
                base = base.checked_mul(60).ok_or("Unsupported: integer outside i64")?;
            }
            return mul(v);
        }
        mul(py_int(&value, 10)?)
    }

    fn construct_float(&self, n: usize) -> R<f64> {
        let raw = self.construct_scalar(n)?;
        let mut value = raw.replace('_', "").to_lowercase();
        let first = value.chars().next().ok_or("IndexError: string index out of range")?;
        let sign = if first == '-' { -1.0 } else { 1.0 };
        if "+-".contains(first) { value = value[1..].to_string(); }
        if value == ".inf" { return Ok(sign * f64::INFINITY); }
        // nan_value = -inf_value/inf_value evaluated by CPython on x86-64: the default NaN 0xfff8000000000000
        if value == ".nan" { return Ok(f64::from_bits(0xfff8_0000_0000_0000)); }
        if value.contains(':') {
            let mut digits: Vec<f64> = value.split(':').map(py_float).collect::<R<_>>()?;
            digits.reverse();
            let (mut base, mut v) = (1.0f64, 0.0f64);
            for d in digits { v += d * base; base *= 60.0; }
            return Ok(sign * v);
        }
        Ok(sign * py_float(&value)?)
    }

    /// SafeConstructor.flatten_mapping (mutates the node, as Python does).
    fn flatten_mapping(&mut self, n: usize) -> R<()> {
        let mut merge: Vec<(usize, usize)> = vec![];
        let mut index = 0;
        loop {
            let pairs = match &self.c.nodes[n].val { NodeVal::Map(m) => m.clone(), _ => unreachable!() };
            if index >= pairs.len() { break; }
            let (k, v) = pairs[index];
            if self.node(k).tag == format!("{T}merge") {
                if let NodeVal::Map(m) = &mut self.c.nodes[n].val { m.remove(index); }
                match self.node(v).val.clone() {
                    NodeVal::Map(_) => {
                        self.flatten_mapping(v)?;
                        if let NodeVal::Map(m) = &self.node(v).val { merge.extend(m.iter().copied()); }
                    }
                    NodeVal::Seq(subs) => {
                        let mut submerge = vec![];
                        for s in subs {
                            if !matches!(self.node(s).val, NodeVal::Map(_)) {
                                let (nm, sid, sm) = (self.node(n).start.clone(), self.node(s).id(), self.node(s).start.clone());
                                return Err(self.cerr(Some("while constructing a mapping".into()), Some(nm), format!("expected a mapping for merging, but found {sid}"), sm));
                            }
                            self.flatten_mapping(s)?;
                            if let NodeVal::Map(m) = &self.node(s).val { submerge.push(m.clone()); }
                        }
                        submerge.reverse();
                        for m in submerge { merge.extend(m); }
                    }
                    _ => {
                        let (nm, vid, vm) = (self.node(n).start.clone(), self.node(v).id(), self.node(v).start.clone());
                        return Err(self.cerr(Some("while constructing a mapping".into()), Some(nm), format!("expected a mapping or list of mappings for merging, but found {vid}"), vm));
                    }
                }
            } else if self.node(k).tag == format!("{T}value") {
                self.c.nodes[k].tag = format!("{T}str");
                index += 1;
            } else { index += 1; }
        }
        if !merge.is_empty() {
            if let NodeVal::Map(m) = &mut self.c.nodes[n].val { let rest = std::mem::take(m); *m = merge; m.extend(rest); }
        }
        Ok(())
    }

    fn key_eq(&self, a: usize, b: usize) -> bool {
        if a == b { return true; }
        match (&self.objs[a], &self.objs[b]) {
            (Obj::V(x), Obj::V(y)) => crate::pyyaml_dump::py_key_equal(x, y),
            _ => false,
        }
    }

    fn fill(&mut self, obj: usize, n: usize) -> R<()> {
        let is_map = matches!(self.objs[obj], Obj::Dict(_));
        if !is_map {
            // construct_sequence
            let node = self.node(n).clone();
            let kids = match &node.val { NodeVal::Seq(v) => v.clone(), _ => return Err(self.cerr(None, None, format!("expected a sequence node, but found {}", node.id()), node.start)) };
            let mut out = vec![];
            for k in kids { out.push(self.construct_object(k)?); }
            if let Obj::List(l) = &mut self.objs[obj] { l.extend(out); }
            return Ok(());
        }
        if self.omaps.contains(&n) {
            // astropy.table.meta._construct_odict: a sequence of single-item mappings, `omap[key] = value`.
            let node = self.node(n).clone();
            let kids = match &node.val { NodeVal::Seq(v) => v.clone(), _ => return Err(self.cerr(Some("while constructing an ordered map".into()), Some(node.start.clone()), format!("expected a sequence, but found {}", node.id()), node.start)) };
            for k in kids {
                let sub = self.node(k).clone();
                let pairs = match &sub.val { NodeVal::Map(m) => m.clone(), _ => return Err(self.cerr(Some("while constructing an ordered map".into()), Some(node.start.clone()), format!("expected a mapping of length 1, but found {}", sub.id()), sub.start)) };
                if pairs.len() != 1 {
                    return Err(self.cerr(Some("while constructing an ordered map".into()), Some(node.start.clone()), format!("expected a single mapping item, but found {} items", pairs.len()), sub.start));
                }
                let key = self.construct_object(pairs[0].0)?;
                if matches!(self.objs[key], Obj::List(_) | Obj::Dict(_)) { return Err("TypeError: unhashable type".into()); }
                let value = self.construct_object(pairs[0].1)?;
                let mut cur = match &self.objs[obj] { Obj::Dict(d) => d.clone(), _ => unreachable!() };
                match cur.iter().position(|&(kk, _)| self.key_eq(kk, key)) { Some(p) => cur[p].1 = value, None => cur.push((key, value)) }
                self.objs[obj] = Obj::Dict(cur);
            }
            return Ok(());
        }
        // construct_mapping
        if matches!(self.node(n).val, NodeVal::Map(_)) { self.flatten_mapping(n)?; }
        let node = self.node(n).clone();
        let pairs = match &node.val { NodeVal::Map(m) => m.clone(), _ => return Err(self.cerr(None, None, format!("expected a mapping node, but found {}", node.id()), node.start)) };
        let mut mapping: Vec<(usize, usize)> = vec![];
        for (kn, vn) in pairs {
            let key = self.construct_object(kn)?;
            if matches!(self.objs[key], Obj::List(_) | Obj::Dict(_)) {
                return Err(self.cerr(Some("while constructing a mapping".into()), Some(node.start.clone()), "found unhashable key".into(), self.node(kn).start.clone()));
            }
            let value = self.construct_object(vn)?;
            match mapping.iter().position(|&(k, _)| self.key_eq(k, key)) { Some(p) => mapping[p].1 = value, None => mapping.push((key, value)) }
        }
        // data.update(mapping)
        let mut cur = match &self.objs[obj] { Obj::Dict(d) => d.clone(), _ => unreachable!() };
        for (k, v) in mapping {
            match cur.iter().position(|&(kk, _)| self.key_eq(kk, k)) { Some(p) => cur[p].1 = v, None => cur.push((k, v)) }
        }
        self.objs[obj] = Obj::Dict(cur);
        Ok(())
    }

    /// Convert the object graph to a tree; shared or recursive collections are refused.
    fn to_pyval(&self, o: usize, seen: &mut Vec<usize>) -> R<PyVal> {
        match &self.objs[o] {
            Obj::V(v) => Ok(v.clone()),
            Obj::List(l) => {
                if seen.contains(&o) { return Err("Unsupported: aliased/recursive YAML collection (shared object identity)".into()); }
                seen.push(o);
                Ok(PyVal::List(l.iter().map(|&x| self.to_pyval(x, seen)).collect::<R<_>>()?))
            }
            Obj::Dict(d) => {
                if seen.contains(&o) { return Err("Unsupported: aliased/recursive YAML collection (shared object identity)".into()); }
                seen.push(o);
                Ok(PyVal::Dict(d.iter().map(|&(k, v)| Ok((self.to_pyval(k, seen)?, self.to_pyval(v, seen)?))).collect::<R<_>>()?))
            }
        }
    }
}

fn load(r: Reader) -> R<PyVal> { load_with(r, false) }

fn load_with(r: Reader, astropy: bool) -> R<PyVal> {
    let s = Scanner::new(r);
    let p = Parser { s, current: None, tag_handles: vec![], states: vec![], marks: vec![], state: Some(PS::StreamStart) };
    let c = Composer { p, nodes: vec![], anchors: HashMap::new() };
    let mut k = Constructor { c, objs: vec![], constructed: HashMap::new(), recursive: vec![], pending: vec![], astropy, omaps: vec![] };
    let node = k.c.get_single_node()?;
    match node {
        None => Ok(PyVal::None),
        Some(n) => { let o = k.construct_document(n)?; k.to_pyval(o, &mut vec![]) }
    }
}

/// `yaml.safe_load(text)` for a Python `str`.
pub fn safe_load_str(text: &str) -> R<PyVal> { load(Reader::from_str(text)?) }

/// `yaml.load(text, Loader=TableLoader)` of `astropy.table.meta.get_header_from_yaml`: SafeLoader plus `!!omap` as
/// an ordered dict (`_construct_odict`). AstropyLoader's own tags (units, ndarrays, tuples, complex, serialized
/// columns) are refused as Unsupported.
pub fn astropy_table_load_str(text: &str) -> R<PyVal> { load_with(Reader::from_str(text)?, true) }

/// `yaml.safe_load(f)` for `f = open(path, "r", encoding="utf-8")` (universal newlines, 4096-character reads,
/// marks without snippets, the reader named by `path` as given).
pub fn safe_load_file(path: &str) -> R<PyVal> {
    let bytes = std::fs::read(path).map_err(|e| {
        let p = py_repr_string(path).unwrap_or_default();
        match e.raw_os_error() {
            Some(2) => format!("FileNotFoundError: [Errno 2] No such file or directory: {p}"),
            Some(13) => format!("PermissionError: [Errno 13] Permission denied: {p}"),
            Some(21) => format!("IsADirectoryError: [Errno 21] Is a directory: {p}"),
            Some(20) => format!("NotADirectoryError: [Errno 20] Not a directory: {p}"),
            _ => format!("OSError: {e}"),
        }
    })?;
    let s = String::from_utf8(bytes).map_err(|_| "Unsupported: invalid UTF-8 input (UnicodeDecodeError text not replicated)".to_string())?;
    let s = s.replace("\r\n", "\n").replace('\r', "\n");
    load(Reader::from_file(s.chars().collect(), path)?)
}
