//! astropy 7.2 `io.fits` semantics needed by `pyFIT3D/common/io.py` (`get_data_from_fits`,
//! `get_wave_from_header`, `array_to_fits`, `write_img_header`): header cards keep their original
//! image until modified, `Header.set`/`append`/`insert`/`_relativeinsert` place cards exactly as
//! astropy does (including the use of trailing blank cards), image HDUs are written with astropy's
//! `update_header` and card formatting, data big-endian with 2880-byte padding.
//!
//! Supported: primary and IMAGE extension HDUs with BITPIX 8/16/32/64/-32/-64 and no BZERO/BSCALE
//! scaling; HIERARCH and commentary cards are preserved verbatim. Anything else (long-string
//! CONTINUE values being modified, complex values, scaled data, tables as data) returns `Unsupported`
//! instead of guessing.
use std::path::Path;

pub const BLANK_CARD: &str = "                                                                                ";
const COMMENTARY: [&str; 3] = ["", "COMMENT", "HISTORY"];

#[derive(Debug)]
pub enum FitsError {
    Io(std::io::Error),
    /// KeyError (missing keyword).
    Key(String),
    /// IndexError (extension or card index out of range).
    Index,
    /// astropy ValueError (e.g. NaN header value, non-ASCII string).
    Value(String),
    /// VerifyError raised by `writeto(output_verify='exception')`.
    Verify(String),
    /// OSError: file exists and overwrite is False, or not a valid FITS file.
    Os(String),
    Unsupported(String),
}

impl From<std::io::Error> for FitsError { fn from(e: std::io::Error) -> Self { FitsError::Io(e) } }

/// A header value with the Python type that astropy's `Card.value` setter distinguishes
/// (`not isinstance(value, type(oldvalue))`): Python `int`/`float` versus NumPy scalars.
#[derive(Clone, Debug)]
pub enum Value {
    Bool(bool),
    Int(i64),
    NpInt(i64),
    Float(f64),
    NpFloat(f64),
    Str(String),
    Undefined,
}

impl Value {
    fn num(&self) -> Option<f64> {
        match self {
            Value::Bool(b) => Some(*b as i64 as f64),
            Value::Int(v) | Value::NpInt(v) => Some(*v as f64),
            Value::Float(v) | Value::NpFloat(v) => Some(*v),
            _ => None,
        }
    }
    fn py_eq(&self, o: &Value) -> bool {
        match (self, o) {
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Undefined, Value::Undefined) => true,
            (Value::Int(a) | Value::NpInt(a), Value::Int(b) | Value::NpInt(b)) => a == b,
            _ => match (self.num(), o.num()) { (Some(a), Some(b)) => a == b, _ => false },
        }
    }
    /// `isinstance(new, type(old))`.
    fn isinstance_of(&self, old: &Value) -> bool {
        matches!((self, old),
            (Value::Int(_), Value::Int(_)) | (Value::NpInt(_), Value::NpInt(_))
            | (Value::Float(_) | Value::NpFloat(_), Value::Float(_)) | (Value::NpFloat(_), Value::NpFloat(_))
            | (Value::Str(_), Value::Str(_)) | (Value::Undefined, Value::Undefined)
            | (Value::Bool(_), Value::Int(_)))
    }
    pub fn as_f64(&self) -> Option<f64> { self.num() }
}

/// astropy `_format_float`: `str(value)` with `e`→`E`, truncated to 20 characters.
fn format_float(v: f64) -> String {
    let s = crate::npcompat::py_repr_f64(v).replace('e', "E");
    if s.len() > 20 {
        match s.find('E') {
            None => s[..20].to_string(),
            Some(idx) => format!("{}{}", &s[..20 - (s.len() - idx)], &s[idx..]),
        }
    } else { s }
}

/// astropy `card._format_value`.
fn format_value(v: &Value) -> String {
    match v {
        Value::Str(s) if s.is_empty() => "''".into(),
        Value::Str(s) => { let q = format!("'{:8}'", s.replace('\'', "''")); format!("{q:20}") }
        Value::Bool(b) => format!("{:>20}", if *b { "T" } else { "F" }),
        Value::Int(i) | Value::NpInt(i) => format!("{i:>20}"),
        Value::Float(f) | Value::NpFloat(f) => format!("{:>20}", format_float(*f)),
        Value::Undefined => String::new(),
    }
}

#[derive(Clone, Debug)]
pub struct Card {
    pub keyword: String,
    pub value: Value,
    pub comment: String,
    image: Option<String>,
    modified: bool,
    value_modified: bool,
    valuestring: Option<String>,
    hierarch: bool,
}

fn is_digits(s: &[u8]) -> bool { !s.is_empty() && s.iter().all(u8::is_ascii_digit) }

/// Parses `_numr_NFSC` at the start of `s`; returns the Python value and the consumed length.
fn parse_number(s: &str) -> Option<(Value, usize)> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut sign = "";
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') { sign = if b[i] == b'-' { "-" } else { "+" }; i += 1; }
    while i < b.len() && b[i] == b' ' { i += 1; }
    let start = i;
    // (\.\d+|\d+(\.\d*)?)
    if i < b.len() && b[i] == b'.' {
        let j = i + 1;
        let mut k = j;
        while k < b.len() && b[k].is_ascii_digit() { k += 1; }
        if k == j { return None; }
        i = k;
    } else {
        let mut k = i;
        while k < b.len() && b[k].is_ascii_digit() { k += 1; }
        if k == i { return None; }
        i = k;
        if i < b.len() && b[i] == b'.' {
            i += 1;
            while i < b.len() && b[i].is_ascii_digit() { i += 1; }
        }
    }
    let mantissa_end = i;
    // optional ' *([deDE] *[+-]? *\d+)'
    let mut exp = String::new();
    let mut j = i;
    while j < b.len() && b[j] == b' ' { j += 1; }
    if j < b.len() && matches!(b[j], b'd' | b'e' | b'D' | b'E') {
        let mut k = j + 1;
        while k < b.len() && b[k] == b' ' { k += 1; }
        let mut esign = "";
        if k < b.len() && (b[k] == b'+' || b[k] == b'-') { esign = if b[k] == b'-' { "-" } else { "+" }; k += 1; }
        while k < b.len() && b[k] == b' ' { k += 1; }
        let ds = k;
        while k < b.len() && b[k].is_ascii_digit() { k += 1; }
        if k > ds {
            exp = format!("E{esign}{}", &s[ds..k]);
            i = k;
        }
    }
    let digits = &s[start..mantissa_end];
    let text = format!("{sign}{digits}{exp}");
    // _str_to_num: int(s), else float(s)
    let v = if exp.is_empty() && is_digits(digits.as_bytes()) {
        match text.parse::<i64>() { Ok(v) => Value::Int(v), Err(_) => return None }
    } else {
        Value::Float(text.parse::<f64>().ok()?)
    };
    Some((v, i))
}

impl Card {
    pub fn new(keyword: &str, value: Value, comment: &str) -> Self {
        Card { keyword: keyword.trim().to_uppercase(), value, comment: comment.into(), image: None,
               modified: true, value_modified: false, valuestring: None, hierarch: false }
    }

    /// `Card.fromstring(image)` for an 80-character card (already split by the header parser).
    pub fn parse(image: &str) -> Result<Self, FitsError> {
        let kw8 = image[..8].to_uppercase();
        let mut card = Card { keyword: String::new(), value: Value::Undefined, comment: String::new(),
                              image: Some(image.to_string()), modified: false, value_modified: false,
                              valuestring: None, hierarch: false };
        let kw_trim = kw8.trim_end().to_string();
        if COMMENTARY.contains(&kw_trim.as_str()) {
            card.keyword = kw_trim;
            card.value = Value::Str(image[8..].trim_end().to_string());
            return Ok(card);
        }
        let valuecomment: &str;
        if kw8 == "HIERARCH" && image.as_bytes()[8] == b' ' && image.contains('=') {
            let eq = image.find('=').unwrap();
            card.keyword = image[9..eq].trim().to_string();
            card.hierarch = true;
            valuecomment = &image[eq + 1..];
        } else if &image[8..10] == "= " {
            card.keyword = image[..8].trim().to_string();
            valuecomment = &image[10..];
        } else {
            // keyword without value indicator: astropy treats the rest as an undefined value
            card.keyword = image[..8].trim().to_string();
            return Ok(card);
        }
        let (value, rest) = parse_value_field(valuecomment)
            .ok_or_else(|| FitsError::Unsupported(format!("unparsable card {image:?}")))?;
        card.valuestring = value.1;
        card.value = value.0;
        card.comment = rest;
        Ok(card)
    }

    /// The original 80-character card image (None once the card was created or modified in memory).
    pub fn raw_image(&self) -> Option<&str> { if self.modified { None } else { self.image.as_deref() } }

    pub fn is_blank(&self) -> bool {
        match &self.image {
            Some(img) if !self.modified => img == BLANK_CARD,
            _ => self.keyword.is_empty() && matches!(&self.value, Value::Str(s) if s.is_empty()) && self.comment.is_empty(),
        }
    }

    fn is_commentary(&self) -> bool { COMMENTARY.contains(&self.keyword.as_str()) }

    /// `Card.value = value` (returns whether the card was modified).
    pub fn set_value(&mut self, value: Value) -> Result<(), FitsError> {
        if let Value::Float(f) | Value::NpFloat(f) = value {
            if !f.is_finite() {
                return Err(FitsError::Value(format!("Floating point {} values are not allowed in FITS headers.",
                                                    crate::npcompat::py_repr_f64(f))));
            }
        }
        if let Value::Str(s) = &value {
            if !s.bytes().all(|c| (0x20..=0x7e).contains(&c)) {
                let r = crate::pyyaml_dump::py_repr_string(s).map_err(FitsError::Unsupported)?;
                return Err(FitsError::Value(format!("FITS header values must contain standard printable ASCII characters; {r} contains \
                                                     characters not representable in ASCII or non-printable characters.")));
            }
        }
        let old = self.value.clone();
        let different = match (&old, &value) {
            (Value::Str(a), Value::Str(b)) => a.trim_end() != b.trim_end(),
            (Value::Bool(a), Value::Bool(b)) => a != b,
            (Value::Bool(_), _) | (_, Value::Bool(_)) => true,
            _ => !old.py_eq(&value) || !value.isinstance_of(&old),
        };
        if different {
            self.value = value;
            self.modified = true;
            self.valuestring = None;
            self.value_modified = true;
        }
        Ok(())
    }

    pub fn set_comment(&mut self, comment: &str) -> Result<(), FitsError> {
        if !comment.bytes().all(|c| (0x20..=0x7e).contains(&c)) {
            let r = crate::pyyaml_dump::py_repr_string(comment).map_err(FitsError::Unsupported)?;
            return Err(FitsError::Value(format!("FITS header comments must contain standard printable ASCII characters; {r} contains \
                                                 characters not representable in ASCII or non-printable characters.")));
        }
        if comment != self.comment {
            self.comment = comment.to_string();
            self.modified = true;
        }
        Ok(())
    }

    /// `Card.image`.
    pub fn image(&self) -> Result<String, FitsError> {
        if let Some(img) = &self.image {
            if !self.modified { return Ok(img.clone()); }
        }
        let commentary = self.is_commentary();
        if self.hierarch || (self.keyword.len() > 8 && !commentary) {
            // astropy `Card._format_image` for a HIERARCH card (created automatically, with a VerifyWarning, for a
            // keyword longer than 8 characters): "HIERARCH KEY " + "= " + stripped value + comment; one character
            // over 80 drops the space before "="; more raises ValueError.
            let keyword = format!("HIERARCH {} ", self.keyword);
            let value = if let (Some(vs), false, Value::Float(_) | Value::NpFloat(_)) = (&self.valuestring, self.value_modified, &self.value) {
                format!("{vs:>20}")
            } else {
                format_value(&self.value)
            };
            let value = value.trim().to_string();
            let comment = if self.comment.is_empty() { String::new() } else { format!(" / {}", self.comment) };
            let kv = keyword.len() + 2 + value.len();
            let output = if kv > 80 {
                if kv == 81 { format!("{}= {value}{comment}", &keyword[..keyword.len() - 1]) } else {
                    return Err(FitsError::Value(format!("The header keyword {:?} with its value is too long", self.keyword)));
                }
            } else { format!("{keyword}= {value}{comment}") };
            if output.len() <= 80 { return Ok(format!("{output:80}")); }
            if matches!(self.value, Value::Str(_)) && value.len() > 80 - keyword.len() - 2 {
                return Err(FitsError::Unsupported("long string value (CONTINUE cards)".into()));
            }
            return Ok(output[..80].to_string());
        }
        let keyword = format!("{:8}", self.keyword);
        let value = if commentary {
            match &self.value { Value::Str(s) => s.clone(), _ => String::new() }
        } else if let (Some(vs), false, Value::Float(_) | Value::NpFloat(_)) = (&self.valuestring, self.value_modified, &self.value) {
            format!("{vs:>20}")
        } else {
            format_value(&self.value)
        };
        let comment = if commentary || self.comment.is_empty() { String::new() } else { format!(" / {}", self.comment) };
        let delimiter = if commentary { "" } else { "= " };
        let output = format!("{keyword}{delimiter}{value}{comment}");
        if output.len() <= 80 {
            Ok(format!("{output:80}"))
        } else if matches!(self.value, Value::Str(_)) && value.len() > 80 - keyword.len() - 2 {
            match &self.value { Value::Str(v) => format_long_image(&keyword, v, &self.comment), _ => unreachable!() }
        } else {
            // VerifyWarning: Card is too long, comment will be truncated.
            Ok(output[..80].to_string())
        }
    }
}

/// astropy `util._words_group(s, width, first_width)`: pieces of at most `width` characters (the first at most
/// `first_width`), broken after a blank where possible, a word longer than the width cut in the middle.
fn words_group(s: &str, width: usize, first_width: usize) -> Vec<String> {
    let b = s.as_bytes();
    let slen = b.len();
    // one blank appended: the "last" blank is always beyond the end
    let blank_loc: Vec<usize> = b.iter().chain(std::iter::once(&b' ')).enumerate().filter(|(_, &c)| c == b' ').map(|(i, _)| i).collect();
    let (mut cur, mut offset, mut xoffset) = (first_width, 0usize, 0usize);
    let mut words = Vec::new();
    loop {
        let loc = blank_loc.iter().position(|&l| l >= cur + offset).unwrap_or(blank_loc.len());
        let off: i64 = if loc > 0 { blank_loc[loc - 1] as i64 + 1 } else { -1 };
        offset = if off <= xoffset as i64 { (xoffset + cur).min(slen) } else { off as usize };
        // Python slicing clamps: offset can be slen + 1 (the appended blank)
        words.push(s[xoffset.min(slen)..offset.min(slen)].to_string());
        if offset >= slen { break; }
        xoffset = offset;
        cur = width;
    }
    words
}

/// astropy `Card._format_long_image` for a non-HIERARCH, non-commentary string card: the value (quotes doubled)
/// in 67-character pieces on the card and its CONTINUE cards ('&' marks a continued piece), then the comment in
/// 64-character pieces on `CONTINUE  '&' / ` cards (the last one `CONTINUE  '' / `).
fn format_long_image(keyword8: &str, value: &str, comment: &str) -> Result<String, FitsError> {
    if !value.is_ascii() || !comment.is_ascii() {
        return Err(FitsError::Unsupported("non-ASCII long string value (CONTINUE cards)".into()));
    }
    let mut headstr = format!("{keyword8}= ");
    let first = 67 + 8 + 2 - headstr.len();
    let words = words_group(&value.replace('\'', "''"), 67, first);
    let mut out = String::new();
    for (idx, w) in words.iter().enumerate() {
        if idx > 0 { headstr = "CONTINUE  ".into(); }
        let v = if comment.is_empty() && idx == words.len() - 1 { format!("'{w}'") } else { format!("'{w}&'") };
        out.push_str(&format!("{:80}", headstr.clone() + &v));
    }
    if !comment.is_empty() {
        let cw = words_group(comment, 64, 64);
        for (idx, w) in cw.iter().enumerate() {
            let h = if idx == cw.len() - 1 { "CONTINUE  '' / " } else { "CONTINUE  '&' / " };
            out.push_str(&format!("{:80}", format!("{h}{w}")));
        }
    }
    Ok(out)
}

/// `_value_NFSC_RE` on the value/comment field: ((value, valuestring), comment).
fn parse_value_field(s: &str) -> Option<((Value, Option<String>), String)> {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i] == b' ' { i += 1; }
    let vstart = i;
    let mut value = Value::Undefined;
    if i < b.len() && b[i] == b'\'' {
        let mut j = i + 1;
        let mut out = String::new();
        loop {
            if j >= b.len() { return None; }
            if b[j] == b'\'' {
                if j + 1 < b.len() && b[j + 1] == b'\'' { out.push('\''); j += 2; continue; }
                if j + 1 == b.len() || b[j + 1] == b'/' || b[j + 1] == b' ' { break; }
            }
            out.push(b[j] as char);
            j += 1;
        }
        value = Value::Str(out);
        i = j + 1;
    } else if i < b.len() && (b[i] == b'T' || b[i] == b'F')
        && (i + 1 == b.len() || b[i + 1] == b' ' || b[i + 1] == b'/') {
        value = Value::Bool(b[i] == b'T');
        i += 1;
    } else if i < b.len() && (b[i] == b'+' || b[i] == b'-' || b[i] == b'.' || b[i].is_ascii_digit()) {
        let (v, n) = parse_number(&s[i..])?;
        value = v;
        i += n;
    } else if i < b.len() && b[i] == b'(' {
        return None;
    }
    let valuestring = if i > vstart { Some(s[vstart..i].to_string()) } else { None };
    while i < b.len() && b[i] == b' ' { i += 1; }
    let mut comment = String::new();
    if i < b.len() {
        if b[i] != b'/' { return None; }
        i += 1;
        while i < b.len() && b[i] == b' ' { i += 1; }
        comment = s[i..].trim_end().to_string();
    }
    Some(((value, valuestring), comment))
}

/// Position argument of `Header.set(..., before=, after=)`.
#[derive(Clone, Debug)]
pub enum Pos { Key(String), Index(i64) }

#[derive(Clone, Debug, Default)]
pub struct Header {
    pub cards: Vec<Card>,
}

impl Header {
    pub fn index_of(&self, key: &str) -> Option<usize> {
        // astropy keeps the case of HIERARCH keywords; lookups ignore case
        let k = key.trim();
        self.cards.iter().position(|c| c.keyword.eq_ignore_ascii_case(k))
    }
    pub fn contains(&self, key: &str) -> bool { self.index_of(key).is_some() }
    pub fn get(&self, key: &str) -> Option<&Value> { self.index_of(key).map(|i| &self.cards[i].value) }
    pub fn comment(&self, key: &str) -> Option<&str> { self.index_of(key).map(|i| self.cards[i].comment.as_str()) }

    fn cardindex(&self, p: &Pos) -> Result<usize, FitsError> {
        match p {
            Pos::Key(k) => self.index_of(k).ok_or_else(|| FitsError::Key(format!("Keyword '{}' not found.", k.to_uppercase()))),
            Pos::Index(i) => {
                let n = self.cards.len() as i64;
                let j = if *i < 0 { i + n } else { *i };
                if j < 0 || j >= n { Err(FitsError::Index) } else { Ok(j as usize) }
            }
        }
    }

    fn countblanks(&self) -> usize {
        let n = self.cards.len();
        for idx in 1..n {
            if !self.cards[n - idx].is_blank() { return idx - 1; }
        }
        0
    }

    fn useblanks(&mut self, count: usize) {
        for _ in 0..count {
            if self.cards.last().is_some_and(Card::is_blank) { self.cards.pop(); } else { break; }
        }
    }

    /// `Header.append(card, useblanks=True, bottom=False, end=False)`.
    pub fn append(&mut self, card: Card, bottom: bool, end: bool) {
        let end = end || card.is_blank();
        if end {
            self.cards.push(card);
            return;
        }
        let mut idx = self.cards.len() as i64 - 1;
        while idx >= 0 && self.cards[idx as usize].is_blank() { idx -= 1; }
        if !bottom && !card.is_commentary() {
            while idx >= 0 && self.cards[idx as usize].is_commentary() { idx -= 1; }
        }
        self.cards.insert((idx + 1) as usize, card);
        if self.countblanks() > 0 { self.useblanks(1); }
    }

    /// `Header.insert(idx, card, useblanks=True)` for an integer index.
    fn insert(&mut self, idx: usize, card: Card) {
        if idx >= self.cards.len() {
            self.append(card, false, true);
            return;
        }
        self.cards.insert(idx, card);
        self.useblanks(1);
    }

    /// `Header._relativeinsert(card, before, after, replace)`.
    fn relativeinsert(&mut self, card: Card, before: Option<&Pos>, after: Option<&Pos>, replace: bool)
                      -> Result<(), FitsError> {
        let key = before.or(after).unwrap();
        let ins = |h: &Header| -> Result<usize, FitsError> {
            let mut idx = match key {
                Pos::Index(i) if *i >= h.cards.len() as i64 => *i as usize,
                _ => h.cardindex(key)?,
            };
            if before.is_none() { idx += 1; }
            Ok(idx)
        };
        let card = if replace {
            let old = self.cardindex(&Pos::Key(card.keyword.clone()))?;
            let insertion = ins(self)?;
            if insertion >= self.cards.len() && old == self.cards.len() - 1 { return Ok(()); }
            if before.is_some() {
                if old + 1 == insertion { return Ok(()); }
            } else if old == insertion {
                return Ok(());
            }
            self.cards.remove(old)
        } else { card };
        let idx = ins(self)?;
        if card.is_commentary() {
            return Err(FitsError::Unsupported("relative insert of commentary card".into()));
        }
        self.insert(idx, card);
        Ok(())
    }

    /// `header[key] = value` (no comment) for an existing or new keyword.
    pub fn setitem(&mut self, key: &str, value: Value) -> Result<(), FitsError> {
        match self.index_of(key) {
            Some(i) => self.cards[i].set_value(value),
            None => { self.set(key, Some(value), None, None, None) }
        }
    }

    /// `Header.set(keyword, value=None, comment=None, before=None, after=None)`.
    pub fn set(&mut self, key: &str, value: Option<Value>, comment: Option<&str>,
               before: Option<Pos>, after: Option<Pos>) -> Result<(), FitsError> {
        let nk = key.trim().to_uppercase();
        if COMMENTARY.contains(&nk.as_str()) {
            // astropy: `self[keyword] = (value, comment)` -> `_update`: after the last card of the same keyword,
            // or appended with bottom=True. Only short string values without before/after are supported.
            let text = match &value { None => String::new(), Some(Value::Str(t)) => t.clone(),
                                      _ => return Err(FitsError::Unsupported("Header.set on commentary keywords with a non-string value".into())) };
            if before.is_some() || after.is_some() || text.len() > 72 || !text.is_ascii() {
                return Err(FitsError::Unsupported("Header.set on commentary keywords".into()));
            }
            let card = Card::new(&nk, Value::Str(text.clone()), "");
            match self.cards.iter().rposition(|c| c.keyword.trim().eq_ignore_ascii_case(&nk)) {
                Some(i) if !nk.is_empty() => self.insert(i + 1, card),
                Some(_) => return Err(FitsError::Unsupported("Header.set on blank commentary keywords".into())),
                None => self.append(card, true, false),
            }
            return Ok(());
        }
        if let Some(i) = self.index_of(&nk) {
            let comment = comment.map_or_else(|| self.cards[i].comment.clone(), str::to_string);
            let value = value.unwrap_or_else(|| self.cards[i].value.clone());
            self.cards[i].set_value(value)?;
            self.cards[i].set_comment(&comment)?;
            if before.is_some() || after.is_some() {
                let card = self.cards[i].clone();
                // _relativeinsert works on the card object; reinsert the up-to-date copy
                return self.relativeinsert(card, before.as_ref(), after.as_ref(), true);
            }
            return Ok(());
        }
        let mut card = Card::new(&nk, Value::Undefined, "");
        if let Some(v) = value { card.set_value(v)?; }
        if let Some(c) = comment { card.set_comment(c)?; }
        card.modified = true;
        if before.is_some() || after.is_some() {
            self.relativeinsert(card, before.as_ref(), after.as_ref(), false)
        } else {
            self.append(card, false, false);
            Ok(())
        }
    }

    /// `header['HIERARCH ' + key] = value` (or `= (value, comment)`): astropy stores the keyword without the prefix,
    /// in the case given when the card is created (an update keeps the existing card's case), as a HIERARCH card,
    /// also when it has eight characters or fewer.
    pub fn set_hierarch(&mut self, key: &str, value: Value, comment: Option<&str>) -> Result<(), FitsError> {
        let k = key.trim();
        let existed = self.contains(k);
        self.set(k, Some(value), comment, None, None)?;
        let i = self.index_of(k).unwrap();
        if !existed { self.cards[i].keyword = k.to_string(); }
        self.cards[i].hierarch = true;
        Ok(())
    }

    /// `Header.remove(keyword, ignore_missing)`.
    pub fn remove(&mut self, key: &str, ignore_missing: bool) -> Result<(), FitsError> {
        match self.index_of(key) {
            Some(i) => { self.cards.remove(i); Ok(()) }
            None if ignore_missing => Ok(()),
            None => Err(FitsError::Key(format!("Keyword '{}' not found.", key.to_uppercase()))),
        }
    }

    /// `Header.tostring(sep='', endcard=True, padding=True)`.
    pub fn tostring(&self) -> Result<String, FitsError> {
        let mut s = String::new();
        for c in &self.cards { s.push_str(&c.image()?); }
        s.push_str(&format!("{:80}", "END"));
        let pad = (2880 - s.len() % 2880) % 2880;
        s.push_str(&" ".repeat(pad));
        Ok(s)
    }
}

/// Image pixel arrays by NumPy dtype (C order, NumPy shape).
#[derive(Clone, Debug, PartialEq)]
pub enum Pixels { U8(Vec<u8>), I16(Vec<i16>), I32(Vec<i32>), I64(Vec<i64>), F32(Vec<f32>), F64(Vec<f64>) }

impl Pixels {
    pub fn bitpix(&self) -> i64 {
        match self { Pixels::U8(_) => 8, Pixels::I16(_) => 16, Pixels::I32(_) => 32, Pixels::I64(_) => 64,
                     Pixels::F32(_) => -32, Pixels::F64(_) => -64 }
    }
    pub fn len(&self) -> usize {
        match self { Pixels::U8(v) => v.len(), Pixels::I16(v) => v.len(), Pixels::I32(v) => v.len(),
                     Pixels::I64(v) => v.len(), Pixels::F32(v) => v.len(), Pixels::F64(v) => v.len() }
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    fn to_be_bytes(&self) -> Vec<u8> {
        match self {
            Pixels::U8(v) => v.clone(),
            Pixels::I16(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
            Pixels::I32(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
            Pixels::I64(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
            Pixels::F32(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
            Pixels::F64(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
        }
    }
    pub fn from_be_bytes(bitpix: i64, b: &[u8]) -> Result<Self, FitsError> {
        Ok(match bitpix {
            8 => Pixels::U8(b.to_vec()),
            16 => Pixels::I16(b.chunks_exact(2).map(|c| i16::from_be_bytes(c.try_into().unwrap())).collect()),
            32 => Pixels::I32(b.chunks_exact(4).map(|c| i32::from_be_bytes(c.try_into().unwrap())).collect()),
            64 => Pixels::I64(b.chunks_exact(8).map(|c| i64::from_be_bytes(c.try_into().unwrap())).collect()),
            -32 => Pixels::F32(b.chunks_exact(4).map(|c| f32::from_be_bytes(c.try_into().unwrap())).collect()),
            -64 => Pixels::F64(b.chunks_exact(8).map(|c| f64::from_be_bytes(c.try_into().unwrap())).collect()),
            _ => return Err(FitsError::Unsupported(format!("BITPIX {bitpix}"))),
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Image { pub shape: Vec<usize>, pub pixels: Pixels }

#[derive(Clone, Debug)]
pub struct Hdu { pub header: Header, pub data: Option<Image> }

fn int_of(h: &Header, k: &str, default: i64) -> Result<i64, FitsError> {
    match h.get(k) {
        None => Ok(default),
        Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v),
        Some(v) => Err(FitsError::Unsupported(format!("{k} = {v:?}"))),
    }
}

/// Reads all HDUs of a FITS file (headers verbatim; image data for primary/IMAGE HDUs).
/// Every HDU of a FITS file as (header, raw data bytes without block padding).
pub fn read_hdus_raw(path: &Path) -> Result<Vec<(Header, Vec<u8>)>, FitsError> {
    let bytes = crate::gzip_read::read_maybe_gzip(path)?;
    hdus_raw_from_bytes(&bytes)
}

/// [`read_hdus_raw`] on the bytes of a FITS file held in memory.
pub fn hdus_raw_from_bytes(bytes: &[u8]) -> Result<Vec<(Header, Vec<u8>)>, FitsError> {
    let mut pos = 0;
    let mut hdus = Vec::new();
    while pos + 2880 <= bytes.len() {
        let mut header = Header::default();
        let mut ended = false;
        while !ended {
            if pos + 2880 > bytes.len() { return Err(FitsError::Os("truncated header".into())); }
            let block = std::str::from_utf8(&bytes[pos..pos + 2880]).map_err(|_| FitsError::Os("non-ASCII header".into()))?;
            pos += 2880;
            for i in 0..36 {
                let img = &block[i * 80..(i + 1) * 80];
                if img.starts_with("END") && img[3..].trim().is_empty() { ended = true; break; }
                header.cards.push(Card::parse(img)?);
            }
        }
        if header.cards.is_empty() { break; }
        let bitpix = int_of(&header, "BITPIX", 8)?;
        let naxis = int_of(&header, "NAXIS", 0)?;
        let mut axes = Vec::new();
        for i in 1..=naxis { axes.push(int_of(&header, &format!("NAXIS{i}"), 0)? as usize); }
        let gcount = int_of(&header, "GCOUNT", 1)?;
        let pcount = int_of(&header, "PCOUNT", 0)?;
        let n: usize = if naxis == 0 { 0 } else { axes.iter().product() };
        let nbytes = (bitpix.unsigned_abs() as usize / 8) * gcount as usize * (pcount as usize + n);
        let end = (pos + nbytes).min(bytes.len());
        hdus.push((header, bytes[pos..end].to_vec()));
        pos += nbytes.div_ceil(2880) * 2880;
    }
    Ok(hdus)
}

pub fn read_hdus(path: &Path) -> Result<Vec<Hdu>, FitsError> {
    hdus_from_raw(read_hdus_raw(path)?)
}

/// [`read_hdus`] on the bytes of a FITS file held in memory.
pub fn hdus_from_bytes(bytes: &[u8]) -> Result<Vec<Hdu>, FitsError> { hdus_from_raw(hdus_raw_from_bytes(bytes)?) }

fn hdus_from_raw(raw_hdus: Vec<(Header, Vec<u8>)>) -> Result<Vec<Hdu>, FitsError> {
    let mut hdus = Vec::new();
    for (header, raw) in raw_hdus {
        let first = header.cards[0].keyword.clone();
        let bitpix = int_of(&header, "BITPIX", 8)?;
        let naxis = int_of(&header, "NAXIS", 0)?;
        let mut axes = Vec::new();
        for i in 1..=naxis { axes.push(int_of(&header, &format!("NAXIS{i}"), 0)? as usize); }
        let n: usize = if naxis == 0 { 0 } else { axes.iter().product() };
        let is_image = first == "SIMPLE" || matches!(header.get("XTENSION"), Some(Value::Str(s)) if s.trim_end() == "IMAGE");
        let data = if is_image && naxis > 0 && n > 0 {
            if header.contains("BZERO") || header.contains("BSCALE") || header.contains("BLANK") {
                return Err(FitsError::Unsupported("scaled image data (BZERO/BSCALE/BLANK)".into()));
            }
            let nb = n * (bitpix.unsigned_abs() as usize / 8);
            if nb > raw.len() { return Err(FitsError::Os("truncated data".into())); }
            let pixels = Pixels::from_be_bytes(bitpix, &raw[..nb])?;
            Some(Image { shape: axes.iter().rev().copied().collect(), pixels })
        } else { None };
        hdus.push(Hdu { header, data });
    }
    Ok(hdus)
}

/// One scalar column of a FITS binary table (repeat count 1).
#[derive(Clone, Debug, PartialEq)]
pub enum Column { Bool(Vec<bool>), U8(Vec<u8>), I16(Vec<i16>), I32(Vec<i32>), I64(Vec<i64>), F32(Vec<f32>), F64(Vec<f64>) }

/// Columns of a BINTABLE HDU as astropy's `FITS_rec` exposes them for scalar numeric columns
/// (no TSCAL/TZERO scaling: refused). Names are TTYPEn; astropy field lookup is case-insensitive.
pub fn bintable_columns(header: &Header, raw: &[u8]) -> Result<Vec<(String, Column)>, FitsError> {
    if !matches!(header.get("XTENSION"), Some(Value::Str(s)) if s.trim_end() == "BINTABLE") {
        return Err(FitsError::Unsupported("not a BINTABLE".into()));
    }
    let row = int_of(header, "NAXIS1", 0)? as usize;
    let nrows = int_of(header, "NAXIS2", 0)? as usize;
    let nf = int_of(header, "TFIELDS", 0)? as usize;
    let mut cols = Vec::new();
    let mut off = 0usize;
    for k in 1..=nf {
        if header.contains(&format!("TSCAL{k}")) || header.contains(&format!("TZERO{k}")) {
            return Err(FitsError::Unsupported("scaled table column".into()));
        }
        let name = match header.get(&format!("TTYPE{k}")) { Some(Value::Str(s)) => s.trim_end().to_string(), _ => format!("col{}", k - 1) };
        let form = match header.get(&format!("TFORM{k}")) { Some(Value::Str(s)) => s.trim().to_string(), _ => return Err(FitsError::Unsupported("TFORM".into())) };
        let split = form.find(|c: char| c.is_ascii_alphabetic()).ok_or(FitsError::Unsupported("TFORM".into()))?;
        let repeat: usize = if split == 0 { 1 } else { form[..split].parse().map_err(|_| FitsError::Unsupported("TFORM".into()))? };
        let code = form.as_bytes()[split];
        let size = match code { b'L' | b'B' | b'A' => 1, b'I' => 2, b'J' | b'E' => 4, b'K' | b'D' => 8,
                                _ => return Err(FitsError::Unsupported(format!("TFORM {form}"))) };
        if repeat != 1 || code == b'A' {
            off += repeat * size;
            continue; // only scalar numeric columns are decoded
        }
        let cell = |r: usize| -> Result<&[u8], FitsError> {
            raw.get(r * row + off..r * row + off + size).ok_or(FitsError::Os("truncated table".into()))
        };
        let mut col = match code {
            b'L' => Column::Bool(vec![]), b'B' => Column::U8(vec![]), b'I' => Column::I16(vec![]), b'J' => Column::I32(vec![]),
            b'K' => Column::I64(vec![]), b'E' => Column::F32(vec![]), _ => Column::F64(vec![]),
        };
        for r in 0..nrows {
            let b = cell(r)?;
            match &mut col {
                Column::Bool(v) => v.push(b[0] == b'T'),
                Column::U8(v) => v.push(b[0]),
                Column::I16(v) => v.push(i16::from_be_bytes(b.try_into().unwrap())),
                Column::I32(v) => v.push(i32::from_be_bytes(b.try_into().unwrap())),
                Column::I64(v) => v.push(i64::from_be_bytes(b.try_into().unwrap())),
                Column::F32(v) => v.push(f32::from_be_bytes(b.try_into().unwrap())),
                Column::F64(v) => v.push(f64::from_be_bytes(b.try_into().unwrap())),
            }
        }
        cols.push((name, col));
        off += size;
    }
    Ok(cols)
}

/// `_ImageBaseHDU.update_header` (+ `PrimaryHDU.update_header` when `primary`).
fn update_header(h: &mut Header, bitpix: i64, axes: &[usize], primary: bool) -> Result<(), FitsError> {
    let old_naxis = match h.get("NAXIS") { Some(Value::Int(v) | Value::NpInt(v)) => *v, None => 0,
                                           Some(_) => return Err(FitsError::Unsupported("NAXIS type".into())) };
    let bc = h.comment("BITPIX").map_or("array data type".to_string(), str::to_string);
    h.set("BITPIX", Some(Value::Int(bitpix)), Some(&bc), None, Some(Pos::Index(0)))?;
    let nc = h.comment("NAXIS").map_or("number of array dimensions".to_string(), str::to_string);
    h.set("NAXIS", Some(Value::Int(axes.len() as i64)), Some(&nc), None, Some(Pos::Key("BITPIX".into())))?;
    for (idx, &axis) in axes.iter().enumerate() {
        let key = format!("NAXIS{}", idx + 1);
        if h.contains(&key) {
            h.setitem(&key, Value::Int(axis as i64))?;
        } else {
            let after = if idx == 0 { "NAXIS".to_string() } else { format!("NAXIS{idx}") };
            h.set(&key, Some(Value::Int(axis as i64)), None, None, Some(Pos::Key(after)))?;
        }
    }
    for idx in (axes.len() as i64 + 1)..=old_naxis {
        h.remove(&format!("NAXIS{idx}"), true)?;
    }
    if primary && h.contains("EXTEND") {
        let after = if axes.is_empty() { "NAXIS".to_string() } else { format!("NAXIS{}", axes.len()) };
        h.set("EXTEND", None, None, None, Some(Pos::Key(after)))?;
    }
    Ok(())
}

/// Fresh `PrimaryHDU(data)` / `PrimaryHDU()` header.
fn new_primary_header(data: Option<&Image>) -> Result<Header, FitsError> {
    let mut h = Header::default();
    h.cards.push(Card::new("SIMPLE", Value::Bool(true), "conforms to FITS standard"));
    h.cards.push(Card::new("BITPIX", Value::Int(8), "array data type"));
    h.cards.push(Card::new("NAXIS", Value::Int(0), "number of array dimensions"));
    if let Some(d) = data {
        let axes: Vec<usize> = d.shape.iter().rev().copied().collect();
        update_header(&mut h, d.pixels.bitpix(), &axes, true)?;
    }
    let dim = match h.get("NAXIS") { Some(Value::Int(0)) | None => String::new(), Some(Value::Int(v)) => v.to_string(), _ => String::new() };
    h.set("EXTEND", Some(Value::Bool(true)), None, None, Some(Pos::Key(format!("NAXIS{dim}"))))?;
    Ok(h)
}

fn new_image_header(data: &Image) -> Result<Header, FitsError> {
    let mut h = Header::default();
    h.cards.push(Card::new("XTENSION", Value::Str("IMAGE".into()), "Image extension"));
    h.cards.push(Card::new("BITPIX", Value::Int(8), "array data type"));
    h.cards.push(Card::new("NAXIS", Value::Int(0), "number of array dimensions"));
    h.cards.push(Card::new("PCOUNT", Value::Int(0), "number of parameters"));
    h.cards.push(Card::new("GCOUNT", Value::Int(1), "number of groups"));
    let axes: Vec<usize> = data.shape.iter().rev().copied().collect();
    update_header(&mut h, data.pixels.bitpix(), &axes, false)?;
    Ok(h)
}

fn verify_primary(h: &Header, naxis: usize) -> Result<(), FitsError> {
    let at = |k: &str, i: usize| h.cards.get(i).is_some_and(|c| c.keyword == k);
    if !at("SIMPLE", 0) { return Err(FitsError::Verify("'SIMPLE' card does not exist.".into())); }
    if !at("BITPIX", 1) || !at("NAXIS", 2) { return Err(FitsError::Verify("mandatory keywords out of order".into())); }
    for i in 1..=naxis { if !at(&format!("NAXIS{i}"), 2 + i) { return Err(FitsError::Verify(format!("NAXIS{i} out of order"))); } }
    if h.contains("EXTEND") && !at("EXTEND", naxis + 3) { return Err(FitsError::Verify("EXTEND out of order".into())); }
    Ok(())
}

fn data_bytes(d: Option<&Image>) -> Vec<u8> {
    let mut b = d.map_or_else(Vec::new, |d| d.pixels.to_be_bytes());
    let pad = (2880 - b.len() % 2880) % 2880;
    b.extend(std::iter::repeat_n(0u8, pad));
    b
}

/// `HDUList.writeto` of an opened list of image HDUs, some with replaced data (`hdu.data = array`). The data
/// setter and `_prewriteto` run `update_header` on every HDU (`PrimaryHDU.update_header` for the first), the
/// primary is verified, then each header and its big-endian, 2880-padded data are written. Refused
/// (Unsupported): HDUs without data, non-IMAGE extensions, and scaled data (BSCALE/BZERO/BLANK cards).
pub fn image_hdulist_bytes(hdus: &mut [Hdu]) -> Result<Vec<u8>, FitsError> {
    let mut out = Vec::new();
    for (k, hdu) in hdus.iter_mut().enumerate() {
        let data = hdu.data.as_ref().ok_or(FitsError::Unsupported("HDU without data".into()))?;
        if ["BSCALE", "BZERO", "BLANK"].iter().any(|c| hdu.header.contains(c)) {
            return Err(FitsError::Unsupported("scaled image data".into()));
        }
        if k > 0 && !matches!(hdu.header.get("XTENSION"), Some(Value::Str(x)) if x.trim_end() == "IMAGE") {
            return Err(FitsError::Unsupported("non-IMAGE extension".into()));
        }
        let axes: Vec<usize> = data.shape.iter().rev().copied().collect();
        update_header(&mut hdu.header, data.pixels.bitpix(), &axes, k == 0)?;
        if k == 0 { verify_primary(&hdu.header, axes.len())?; }
        out.extend(hdu.header.tostring()?.into_bytes());
        out.extend(data_bytes(Some(data)));
    }
    Ok(out)
}

/// `fits.PrimaryHDU(data=arr, header=header).writeto(...)` bytes for a fresh `fits.Header()` holding `cards`
/// (set as `header[k] = v`): SIMPLE/BITPIX/NAXIS, `header.extend(cards)`, then the data setter's `update_header`.
/// No EXTEND card is added when a header is given.
pub fn primary_with_header_bytes(arr: &Image, cards: &[(&str, Value)]) -> Result<Vec<u8>, FitsError> {
    let mut h = Header::default();
    h.cards.push(Card::new("SIMPLE", Value::Bool(true), "conforms to FITS standard"));
    h.cards.push(Card::new("BITPIX", Value::Int(8), "array data type"));
    h.cards.push(Card::new("NAXIS", Value::Int(0), "number of array dimensions"));
    for (k, v) in cards { h.set(k, Some(v.clone()), None, None, None)?; }
    let axes: Vec<usize> = arr.shape.iter().rev().copied().collect();
    update_header(&mut h, arr.pixels.bitpix(), &axes, true)?;
    verify_primary(&h, axes.len())?;
    let mut out = h.tostring()?.into_bytes();
    out.extend(data_bytes(Some(arr)));
    Ok(out)
}

/// `str(datetime.fromtimestamp(now))` in the local time zone (microseconds rounded half-even as
/// CPython does; omitted when zero) and `int(now)`.
pub fn py_local_datetime(now: f64) -> String {
    #[repr(C)]
    struct Tm { sec: i32, min: i32, hour: i32, mday: i32, mon: i32, year: i32, wday: i32, yday: i32,
                isdst: i32, gmtoff: i64, zone: *const i8 }
    extern "C" { fn localtime_r(t: *const i64, tm: *mut Tm) -> *mut Tm; }
    let mut int = now.trunc();
    let mut frac = ((now - int) * 1e6).round_ties_even();
    if frac >= 1e6 { frac -= 1e6; int += 1.0; } else if frac < 0.0 { frac += 1e6; int -= 1.0; }
    let t = int as i64;
    let mut tm = Tm { sec: 0, min: 0, hour: 0, mday: 0, mon: 0, year: 0, wday: 0, yday: 0, isdst: 0, gmtoff: 0,
                      zone: std::ptr::null() };
    unsafe { localtime_r(&t, &mut tm); }
    let base = format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", tm.year + 1900, tm.mon + 1, tm.mday, tm.hour, tm.min, tm.sec);
    if frac == 0.0 { base } else { format!("{base}.{:06}", frac as i64) }
}

/// Header argument of `array_to_fits`.
/// `Header` is the caller's object: like astropy (`hdu.header = header`) the write mutates it
/// (update_header, PIPELINE, UNIXTIME), which later calls with the same header observe.
pub enum HeaderArg<'a> { None, Header(&'a mut Header), Dict(&'a [(String, Value)]) }

/// `io.array_to_fits(filename, arr, new_card, header, overwrite, sort_dict_header)` with the
/// timestamp `now` (`time.time()`) as an argument; `version` is `__version__`.
#[allow(clippy::too_many_arguments)]
pub fn array_to_fits(filename: &Path, arr: &Image, new_card: bool, header: HeaderArg, overwrite: bool,
                     sort_dict_header: bool, version: &str, now: f64) -> Result<(), FitsError> {
    let out = build_hdul(arr, new_card, header, sort_dict_header, version, None, now)?;
    if filename.exists() && !overwrite {
        return Err(FitsError::Os(format!("File {:?} already exists. If you mean to replace it then use the argument \"overwrite=True\".", filename)));
    }
    crate::gzip_read::write_fits_file(filename, out, now)?;
    Ok(())
}

/// `io.array_to_hdu(label, arr, new_card, header, overwrite, sort_dict_header)` with `time.time()` = `now`: the returned
/// HDUList, represented by the bytes `hdul.writeto` produces for it (the same construction as `array_to_fits`, with
/// `LABEL` set after `PIPELINE`; `overwrite` is unused by the function).
pub fn array_to_hdu(label: &Value, arr: &Image, new_card: bool, header: HeaderArg, _overwrite: bool, sort_dict_header: bool,
                    version: &str, now: f64) -> Result<Vec<u8>, FitsError> {
    build_hdul(arr, new_card, header, sort_dict_header, version, Some(label), now)
}

/// The HDUList of `array_to_fits` / `array_to_hdu`, serialised as `writeto` does (`_prewriteto`, verify, then the
/// primary and optional image HDU).
fn build_hdul(arr: &Image, new_card: bool, header: HeaderArg, sort_dict_header: bool, version: &str, label: Option<&Value>,
              now: f64) -> Result<Vec<u8>, FitsError> {
    build_hdul_updated(arr, new_card, header, sort_dict_header, version, label, now, &[])
}

/// `build_hdul`, then `hdul[0].header.update(dict(updates))` on the returned HDUList, serialised as its `writeto`.
/// - `_update` of `Card(k, v)` replaces an existing keyword's value and blanks its comment ('' is not None).
/// - A new keyword is appended; a commentary keyword follows the same path as `Header.set`.
#[allow(clippy::too_many_arguments)]
pub fn array_to_hdu_updated(label: &Value, arr: &Image, new_card: bool, header: HeaderArg, sort_dict_header: bool, version: &str,
                            now: f64, updates: &[(&str, Value)]) -> Result<Vec<u8>, FitsError> {
    build_hdul_updated(arr, new_card, header, sort_dict_header, version, Some(label), now, updates)
}

#[allow(clippy::too_many_arguments)]
fn build_hdul_updated(arr: &Image, new_card: bool, header: HeaderArg, sort_dict_header: bool, version: &str, label: Option<&Value>,
              now: f64, updates: &[(&str, Value)]) -> Result<Vec<u8>, FitsError> {
    let (mut h0, data0, ext) = if new_card {
        (new_primary_header(None)?, None, Some(arr))
    } else {
        (new_primary_header(Some(arr))?, Some(arr), None)
    };
    let (bitpix0, axes0): (i64, Vec<usize>) = match data0 {
        Some(d) => (d.pixels.bitpix(), d.shape.iter().rev().copied().collect()),
        None => (8, vec![]),
    };
    let h0: &mut Header = match header {
        HeaderArg::None => &mut h0,
        HeaderArg::Dict(items) => {
            let mut items: Vec<&(String, Value)> = items.iter().collect();
            if sort_dict_header { items.sort_by(|a, b| a.0.cmp(&b.0)); }
            for (k, v) in items {
                // Header.set on a commentary keyword falls through to `header[k] = (v, None)`, which appends a card
                if COMMENTARY.contains(&k.trim().to_uppercase().as_str()) {
                    match v { Value::Str(_) => h0.append(Card::new(k, v.clone(), ""), false, false),
                              _ => return Err(FitsError::Unsupported("non-string commentary value".into())) }
                } else { h0.set(k, Some(v.clone()), None, None, None)?; }
            }
            &mut h0
        }
        HeaderArg::Header(h) => { update_header(h, bitpix0, &axes0, true)?; h }
    };
    h0.set("PIPELINE", Some(Value::Str(version.into())), None, None, None)?;
    if let Some(l) = label { h0.set("LABEL", Some(l.clone()), None, None, None)?; }
    h0.set("UNIXTIME", Some(Value::Int(now.trunc() as i64)), Some(&py_local_datetime(now)), None, None)?;
    // _prewriteto: update_header again, then verify('exception')
    update_header(h0, bitpix0, &axes0, true)?;
    verify_primary(h0, axes0.len())?;
    for (k, v) in updates {
        h0.set(k, Some(v.clone()), Some(""), None, None)?;
    }
    if !updates.is_empty() {
        // writeto of the updated HDUList: _prewriteto + verify again
        update_header(h0, bitpix0, &axes0, true)?;
        verify_primary(h0, axes0.len())?;
    }
    let mut out = h0.tostring()?.into_bytes();
    out.extend(data_bytes(data0));
    if let Some(e) = ext {
        out.extend(new_image_header(e)?.tostring()?.into_bytes());
        out.extend(data_bytes(Some(e)));
    }
    Ok(out)
}

/// Result of `io.get_data_from_fits(filename, extension, header=True)` for an existing FITS file.
pub fn get_data_from_fits(filename: &Path, extension: usize) -> Result<(Option<Image>, Header, usize), FitsError> {
    let hdus = read_hdus(filename)?;
    let n = hdus.len();
    let hdu = hdus.into_iter().nth(extension).ok_or(FitsError::Index)?;
    Ok((hdu.data, hdu.header, n))
}

/// Wavelength vector of `io.get_wave_from_header`: integer when CRVAL, CDELT and CRPIX are all ints.
#[derive(Clone, Debug, PartialEq)]
pub enum Wave { Int(Vec<i64>), Float(Vec<f64>) }

pub fn get_wave_from_header(h: &Header, wave_axis: Option<usize>) -> Result<Wave, FitsError> {
    let ax = wave_axis.unwrap_or(1);
    let get = |k: String| h.get(&k).cloned().ok_or(FitsError::Key(format!("Keyword '{k}' not found.")));
    let crval = get(format!("CRVAL{ax}"))?;
    let mut cdelt = get(format!("CDELT{ax}"))?;
    let naxis = get(format!("NAXIS{ax}"))?;
    let crpix = get(format!("CRPIX{ax}"))?;
    if cdelt.num() == Some(0.0) { cdelt = Value::Int(1); }
    let n = match naxis { Value::Int(v) | Value::NpInt(v) if v >= 0 => v as usize,
                          _ => return Err(FitsError::Unsupported("NAXIS type".into())) };
    let is_int = |v: &Value| matches!(v, Value::Int(_) | Value::NpInt(_) | Value::Bool(_));
    let f = |v: &Value| v.num().ok_or_else(|| FitsError::Unsupported("non-numeric WCS keyword".into()));
    if is_int(&crval) && is_int(&cdelt) && is_int(&crpix) {
        let (a, b, c) = (f(&crval)? as i64, f(&cdelt)? as i64, f(&crpix)? as i64);
        return Ok(Wave::Int((0..n as i64).map(|i| a + b * (i + 1 - c)).collect()));
    }
    let (a, b, c) = (f(&crval)?, f(&cdelt)?, f(&crpix)?);
    let ints = is_int(&crpix);
    Ok(Wave::Float((0..n).map(|i| {
        let t = if ints { ((i as i64 + 1) - c as i64) as f64 } else { (i as i64 + 1) as f64 - c };
        a + b * t
    }).collect()))
}

/// `io.write_img_header(input_fits, keyword, value, comment, before, after, output)` for list
/// arguments (one entry per keyword); `now` as in `array_to_fits`.
#[allow(clippy::too_many_arguments)]
pub fn write_img_header(input: &Path, keywords: &[&str], values: &[Option<Value>], comments: &[Option<&str>],
                        output: Option<&Path>, version: &str, now: f64) -> Result<(), FitsError> {
    let (data, mut h, _) = get_data_from_fits(input, 0)?;
    for (i, k) in keywords.iter().enumerate() {
        h.set(k, values.get(i).cloned().flatten(), comments.get(i).copied().flatten(), None, None)?;
    }
    let data = data.ok_or_else(|| FitsError::Unsupported("header-only primary HDU".into()))?;
    array_to_fits(output.unwrap_or(input), &data, false, HeaderArg::Header(&mut h), true, true, version, now)
}

/// Outcome of `io.get_data_from_fits(filename, extension, header=True, return_n_extensions=True)`.
#[derive(Debug)]
pub enum FitsInput {
    Loaded { data: Option<Image>, header: Header, n_ext: usize },
    /// Not a file or not a valid FITS file: the reference prints a message and returns the input
    /// value as data, `None` header and 0 extensions.
    Input,
}

/// `io.get_data_from_fits` including its messages (`argv0` is `sys.argv[0]`). An extension index
/// out of range raises IndexError as in astropy.
pub fn get_data_from_fits_py(filename: Option<&Path>, extension: usize, argv0: &str) -> Result<FitsInput, FitsError> {
    match filename {
        Some(p) if p.is_file() => match read_hdus(p) {
            Ok(hdus) => {
                let n_ext = hdus.len();
                let hdu = hdus.into_iter().nth(extension).ok_or(FitsError::Index)?;
                Ok(FitsInput::Loaded { data: hdu.data, header: hdu.header, n_ext })
            }
            Err(FitsError::Os(_)) => {
                println!("{argv0}: {}: not a valid FITS file.", p.display());
                Ok(FitsInput::Input)
            }
            Err(e) => Err(e),
        },
        _ => {
            let name = filename.map_or("None".to_string(), |p| p.display().to_string());
            println!("{argv0}: {name}: not a valid file. Returning the input value.");
            Ok(FitsInput::Input)
        }
    }
}
