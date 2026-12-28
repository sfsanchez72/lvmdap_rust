//! PyYAML 6.0.3 `yaml.safe_dump(data, sort_keys=False)` (pure-Python `SafeDumper`: `SafeRepresenter`, `Serializer`,
//! `Resolver`, `Emitter`) replayed for the Python value kinds `dap_core._info_yaml_value` can produce, plus
//! `dap_core._info_yaml_value`, `dap_core.dap_info_table` and Python `str()` of those values.
//!
//! The emitter is the reference state machine transcribed method by method (indentation, `write_indicator`
//! whitespace bookkeeping, plain/single/double-quoted writers with their 80-column folding, open-ended `...`).
//! The resolver's implicit-type regular expressions are matched with a small backtracking matcher, including
//! Python's `$` matching before one trailing newline. `default_flow_style=False`, `allow_unicode=None`,
//! `indent=None`, `width=None`, `canonical=None`, `explicit_start/end=None`, as `safe_dump` passes them.
use crate::npcompat::py_repr_f64;

/// A Python value as `_info_yaml_value` sees it.
#[derive(Clone, Debug)]
pub enum PyVal {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<PyVal>),
    Tuple(Vec<PyVal>),
    Dict(Vec<(PyVal, PyVal)>),
    /// `np.bool_`, `np.int64`, `np.float64` scalars (`np.generic`; `.item()` gives the Python value).
    NpBool(bool),
    NpInt64(i64),
    NpFloat64(f64),
    /// Any other object, by its `repr()` (SafeRepresenter refuses it).
    Other(String),
}

/// `dap_core._info_yaml_value(value)`. A tuple dict key becomes a list, which Python cannot hash.
pub fn info_yaml_value(v: &PyVal) -> Result<PyVal, String> {
    Ok(match v {
        PyVal::NpBool(b) => PyVal::Bool(*b),
        PyVal::NpInt64(i) => PyVal::Int(*i),
        PyVal::NpFloat64(f) => PyVal::Float(*f),
        PyVal::List(l) | PyVal::Tuple(l) => PyVal::List(l.iter().map(info_yaml_value).collect::<Result<_, _>>()?),
        PyVal::Dict(d) => {
            let mut o: Vec<(PyVal, PyVal)> = vec![];
            for (k, x) in d {
                let k2 = info_yaml_value(k)?;
                if matches!(k2, PyVal::List(_)) { return Err("TypeError: unhashable type: 'list'".into()); }
                let x2 = info_yaml_value(x)?;
                // dict comprehension: an equal key keeps its first position and takes the later value
                match o.iter_mut().find(|(kk, _)| py_key_eq(kk, &k2)) { Some(e) => e.1 = x2, None => o.push((k2, x2)) }
            }
            PyVal::Dict(o)
        }
        o => o.clone(),
    })
}

/// Python `==` between hashable scalar dict keys (`1 == 1.0 == True`; NaN never equal).
pub fn py_key_equal(a: &PyVal, b: &PyVal) -> bool { py_key_eq(a, b) }

fn py_key_eq(a: &PyVal, b: &PyVal) -> bool {
    let num = |v: &PyVal| match v { PyVal::Bool(x) => Some(*x as i64 as f64), PyVal::Int(i) => Some(*i as f64), PyVal::Float(f) => Some(*f), _ => None };
    match (a, b) {
        (PyVal::Str(x), PyVal::Str(y)) => x == y,
        (PyVal::None, PyVal::None) => true,
        _ => matches!((num(a), num(b)), (Some(x), Some(y)) if x == y),
    }
}

// ---------------------------------------------------------------- Python str()/repr()

fn printable(c: char) -> Result<bool, String> {
    let u = c as u32;
    if u < 0x20 || u == 0x7f { return Ok(false); }
    if u < 0x7f { return Ok(true); }
    if (0x80..=0xa0).contains(&u) || u == 0xad { return Ok(false); }
    if u <= 0xff { return Ok(true); }
    if (0x391..=0x3a1).contains(&u) || (0x3a3..=0x3a9).contains(&u) || (0x3b1..=0x3c9).contains(&u) { return Ok(true); }
    if (0x2010..=0x2027).contains(&u) || (0x2030..=0x205e).contains(&u) { return Ok(true); }
    // Fully assigned printable blocks (Unicode 15): currency symbols (Sc) and emoticons (So).
    if (0x20a0..=0x20c0).contains(&u) || (0x1f600..=0x1f64f).contains(&u) { return Ok(true); }
    if (0x2000..=0x200f).contains(&u) || (0x2028..=0x202f).contains(&u) || (0x205f..=0x206f).contains(&u) || u == 0x3000 || u == 0xfeff {
        return Ok(false);
    }
    Err(format!("Unsupported: str.isprintable for U+{u:04X} not tabulated"))
}

/// Python `repr(str)`.
pub fn py_repr_string(s: &str) -> Result<String, String> {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::new();
    o.push(q);
    for ch in s.chars() {
        match ch {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == q => { o.push('\\'); o.push(c); }
            c if !printable(c)? => {
                let u = c as u32;
                if u <= 0xff { o.push_str(&format!("\\x{u:02x}")) } else if u <= 0xffff { o.push_str(&format!("\\u{u:04x}")) } else { o.push_str(&format!("\\U{u:08x}")) }
            }
            c => o.push(c),
        }
    }
    o.push(q);
    Ok(o)
}

/// Python `repr(value)`.
pub fn py_repr_value(v: &PyVal) -> Result<String, String> { py_repr(v) }

fn py_repr(v: &PyVal) -> Result<String, String> {
    Ok(match v {
        PyVal::Str(s) => py_repr_string(s)?,
        PyVal::NpBool(b) => (if *b { "np.True_" } else { "np.False_" }).into(),
        PyVal::NpInt64(i) => format!("np.int64({i})"),
        PyVal::NpFloat64(f) => format!("np.float64({})", py_repr_f64(*f)),
        PyVal::Other(r) => r.clone(),
        o => py_str(o)?,
    })
}

/// Python `str(value)`.
pub fn py_str(v: &PyVal) -> Result<String, String> {
    Ok(match v {
        PyVal::None => "None".into(),
        PyVal::Bool(b) | PyVal::NpBool(b) => (if *b { "True" } else { "False" }).into(),
        PyVal::Int(i) | PyVal::NpInt64(i) => i.to_string(),
        PyVal::Float(f) | PyVal::NpFloat64(f) => py_repr_f64(*f),
        PyVal::Str(s) => s.clone(),
        PyVal::List(l) => format!("[{}]", l.iter().map(py_repr).collect::<Result<Vec<_>, _>>()?.join(", ")),
        PyVal::Tuple(l) if l.len() == 1 => format!("({},)", py_repr(&l[0])?),
        PyVal::Tuple(l) => format!("({})", l.iter().map(py_repr).collect::<Result<Vec<_>, _>>()?.join(", ")),
        PyVal::Dict(d) => format!("{{{}}}", d.iter().map(|(k, x)| Ok(format!("{}: {}", py_repr(k)?, py_repr(x)?)))
            .collect::<Result<Vec<_>, String>>()?.join(", ")),
        PyVal::Other(r) => r.clone(),
    })
}

// ---------------------------------------------------------------- Resolver regexes

#[derive(Clone)]
enum Pat {
    Lit(&'static str),
    Class(fn(char) -> bool),
    Seq(Vec<Pat>),
    Alt(Vec<Pat>),
    Opt(Box<Pat>),
    Star(Box<Pat>),
    Plus(Box<Pat>),
}

fn ends(p: &Pat, s: &[char], i: usize) -> Vec<usize> {
    match p {
        Pat::Lit(l) => {
            let l: Vec<char> = l.chars().collect();
            if s.len() >= i + l.len() && s[i..i + l.len()] == l[..] { vec![i + l.len()] } else { vec![] }
        }
        Pat::Class(f) => if i < s.len() && f(s[i]) { vec![i + 1] } else { vec![] },
        Pat::Seq(v) => {
            let mut cur = vec![i];
            for q in v {
                let mut nxt: Vec<usize> = cur.iter().flat_map(|&j| ends(q, s, j)).collect();
                nxt.sort(); nxt.dedup();
                cur = nxt;
                if cur.is_empty() { break; }
            }
            cur
        }
        Pat::Alt(v) => { let mut r: Vec<usize> = v.iter().flat_map(|q| ends(q, s, i)).collect(); r.sort(); r.dedup(); r }
        Pat::Opt(q) => { let mut r = ends(q, s, i); r.push(i); r.sort(); r.dedup(); r }
        Pat::Star(q) | Pat::Plus(q) => {
            let mut seen = vec![];
            let mut frontier = ends(q, s, i);
            if matches!(p, Pat::Star(_)) { seen.push(i); }
            while let Some(j) = frontier.pop() {
                if seen.contains(&j) { continue; }
                seen.push(j);
                for k in ends(q, s, j) { if k > j { frontier.push(k); } }
            }
            seen.sort(); seen.dedup(); seen
        }
    }
}

fn full(p: &Pat, s: &[char]) -> bool {
    let e = ends(p, s, 0);
    e.contains(&s.len()) || (s.last() == Some(&'\n') && e.contains(&(s.len() - 1)))
}

fn lit(l: &'static str) -> Pat { Pat::Lit(l) }
fn cls(f: fn(char) -> bool) -> Pat { Pat::Class(f) }
fn seq(v: Vec<Pat>) -> Pat { Pat::Seq(v) }
fn alt(v: Vec<Pat>) -> Pat { Pat::Alt(v) }
fn opt(p: Pat) -> Pat { Pat::Opt(Box::new(p)) }
fn star(p: Pat) -> Pat { Pat::Star(Box::new(p)) }
fn plus(p: Pat) -> Pat { Pat::Plus(Box::new(p)) }
fn words(w: &[&'static str]) -> Pat { alt(w.iter().map(|x| lit(x)).collect()) }

fn digit(c: char) -> bool { c.is_ascii_digit() }
fn digit_us(c: char) -> bool { c.is_ascii_digit() || c == '_' }
fn sign(c: char) -> bool { c == '-' || c == '+' }
fn d05(c: char) -> bool { ('0'..='5').contains(&c) }

fn resolvers() -> Vec<(&'static str, Pat, &'static str)> {
    let exp = || opt(seq(vec![cls(|c| c == 'e' || c == 'E'), cls(sign), plus(cls(digit))]));
    let sexa = || plus(seq(vec![lit(":"), opt(cls(d05)), cls(digit)]));
    let float = alt(vec![
        seq(vec![opt(cls(sign)), cls(digit), star(cls(digit_us)), lit("."), star(cls(digit_us)), exp()]),
        seq(vec![lit("."), cls(digit), star(cls(digit_us)), exp()]),
        seq(vec![opt(cls(sign)), cls(digit), star(cls(digit_us)), sexa(), lit("."), star(cls(digit_us))]),
        seq(vec![opt(cls(sign)), lit("."), words(&["inf", "Inf", "INF"])]),
        seq(vec![lit("."), words(&["nan", "NaN", "NAN"])]),
    ]);
    let int = alt(vec![
        seq(vec![opt(cls(sign)), lit("0b"), plus(cls(|c| c == '0' || c == '1' || c == '_'))]),
        seq(vec![opt(cls(sign)), lit("0"), plus(cls(|c| ('0'..='7').contains(&c) || c == '_'))]),
        seq(vec![opt(cls(sign)), alt(vec![lit("0"), seq(vec![cls(|c| ('1'..='9').contains(&c)), star(cls(digit_us))])])]),
        seq(vec![opt(cls(sign)), lit("0x"), plus(cls(|c| c.is_ascii_hexdigit() || c == '_'))]),
        seq(vec![opt(cls(sign)), cls(|c| ('1'..='9').contains(&c)), star(cls(digit_us)), sexa()]),
    ]);
    let ws = || cls(|c| c == ' ' || c == '\t');
    let timestamp = alt(vec![
        seq(vec![cls(digit), cls(digit), cls(digit), cls(digit), lit("-"), cls(digit), cls(digit), lit("-"), cls(digit), cls(digit)]),
        seq(vec![cls(digit), cls(digit), cls(digit), cls(digit), lit("-"), cls(digit), opt(cls(digit)), lit("-"), cls(digit), opt(cls(digit)),
                 alt(vec![cls(|c| c == 'T' || c == 't'), plus(ws())]), cls(digit), opt(cls(digit)), lit(":"), cls(digit), cls(digit),
                 lit(":"), cls(digit), cls(digit), opt(seq(vec![lit("."), star(cls(digit))])),
                 opt(seq(vec![star(ws()), alt(vec![lit("Z"), seq(vec![cls(sign), cls(digit), opt(cls(digit)), opt(seq(vec![lit(":"), cls(digit), cls(digit)]))])])]))]),
    ]);
    vec![
        ("bool", words(&["yes", "Yes", "YES", "no", "No", "NO", "true", "True", "TRUE", "false", "False", "FALSE", "on", "On", "ON", "off", "Off", "OFF"]), "yYnNtTfFoO"),
        ("float", float, "-+0123456789."),
        ("int", int, "-+0123456789"),
        ("merge", lit("<<"), "<"),
        ("null", alt(vec![lit("~"), words(&["null", "Null", "NULL"]), lit("")]), "~nN\0"),
        ("timestamp", timestamp, "0123456789"),
        ("value", lit("="), "="),
        ("yaml", alt(vec![lit("!"), lit("&"), lit("*")]), "!&*"),
    ]
}

/// The implicit-resolver tag name (`bool`, `int`, ..., or `str` when none matches).
pub fn resolve_implicit_tag(value: &str) -> &'static str { resolve_implicit(value) }

/// `Resolver.resolve(ScalarNode, value, (True, False))`.
fn resolve_implicit(value: &str) -> &'static str {
    let s: Vec<char> = value.chars().collect();
    let first = s.first().copied().unwrap_or('\0');
    for (tag, pat, firsts) in resolvers() {
        if firsts.contains(first) && full(&pat, &s) { return tag; }
    }
    "str"
}

// ---------------------------------------------------------------- Representer / Serializer → events

#[derive(Clone, Debug)]
enum Ev {
    StreamStart,
    StreamEnd,
    DocStart,
    DocEnd,
    Scalar { value: String, implicit: (bool, bool), tag_len: usize },
    SeqStart,
    SeqEnd,
    MapStart,
    MapEnd,
}

fn represent(v: &PyVal, out: &mut Vec<Ev>) -> Result<(), String> {
    let mut scalar = |tag: &str, value: String| {
        let implicit = (tag == resolve_implicit(&value), tag == "str");
        // check_simple_key adds len(prepare_tag(tag)) = len('!!' + name)
        out.push(Ev::Scalar { value, implicit, tag_len: 2 + tag.len() });
    };
    match v {
        PyVal::None => scalar("null", "null".into()),
        PyVal::Bool(b) => scalar("bool", (if *b { "true" } else { "false" }).into()),
        PyVal::Int(i) => scalar("int", i.to_string()),
        PyVal::Float(f) => {
            let value = if f.is_nan() { ".nan".to_string() } else if *f == f64::INFINITY { ".inf".into() } else if *f == f64::NEG_INFINITY { "-.inf".into() } else {
                let r = py_repr_f64(*f).to_lowercase();
                if !r.contains('.') && r.contains('e') { r.replacen('e', ".0e", 1) } else { r }
            };
            scalar("float", value)
        }
        PyVal::Str(s) => scalar("str", s.clone()),
        PyVal::List(l) => { out.push(Ev::SeqStart); for x in l { represent(x, out)?; } out.push(Ev::SeqEnd); }
        PyVal::Dict(d) => { out.push(Ev::MapStart); for (k, x) in d { represent(k, out)?; represent(x, out)?; } out.push(Ev::MapEnd); }
        o => return Err(format!("RepresenterError: ('cannot represent an object', {})", py_repr(o)?)),
    }
    Ok(())
}

// ---------------------------------------------------------------- Emitter

struct Analysis { scalar: Vec<char>, empty: bool, multiline: bool, allow_flow_plain: bool, allow_block_plain: bool, allow_single_quoted: bool }

fn is_break(c: char) -> bool { matches!(c, '\n' | '\u{85}' | '\u{2028}' | '\u{2029}') }
fn is_ws0(c: char) -> bool { matches!(c, '\0' | ' ' | '\t' | '\r' | '\n' | '\u{85}' | '\u{2028}' | '\u{2029}') }

fn analyze_scalar(value: &str, allow_unicode: bool) -> Analysis {
    let s: Vec<char> = value.chars().collect();
    if s.is_empty() {
        return Analysis { scalar: s, empty: true, multiline: false, allow_flow_plain: false, allow_block_plain: true, allow_single_quoted: true };
    }
    let (mut block_ind, mut flow_ind, mut line_breaks, mut special) = (false, false, false, false);
    let (mut lead_sp, mut lead_br, mut trail_sp, mut trail_br, mut break_space, mut space_break) = (false, false, false, false, false, false);
    if value.starts_with("---") || value.starts_with("...") { block_ind = true; flow_ind = true; }
    let mut preceded = true;
    let mut followed = s.len() == 1 || is_ws0(s[1]);
    let (mut prev_space, mut prev_break) = (false, false);
    let n = s.len();
    let mut index = 0;
    while index < n {
        let ch = s[index];
        if index == 0 {
            if "#,[]{}&*!|>'\"%@`".contains(ch) { flow_ind = true; block_ind = true; }
            if "?:".contains(ch) { flow_ind = true; if followed { block_ind = true; } }
            if ch == '-' && followed { flow_ind = true; block_ind = true; }
        } else {
            if ",?[]{}".contains(ch) { flow_ind = true; }
            if ch == ':' { flow_ind = true; if followed { block_ind = true; } }
            if ch == '#' && preceded { flow_ind = true; block_ind = true; }
        }
        if is_break(ch) { line_breaks = true; }
        if !(ch == '\n' || ('\x20'..='\x7e').contains(&ch)) {
            let u = ch as u32;
            let unicode = (u == 0x85 || (0xa0..=0xd7ff).contains(&u) || (0xe000..=0xfffd).contains(&u) || (0x10000..0x10ffff).contains(&u)) && u != 0xfeff;
            if !unicode || !allow_unicode { special = true; }
        }
        if ch == ' ' {
            if index == 0 { lead_sp = true; }
            if index == n - 1 { trail_sp = true; }
            if prev_break { break_space = true; }
            prev_space = true; prev_break = false;
        } else if is_break(ch) {
            if index == 0 { lead_br = true; }
            if index == n - 1 { trail_br = true; }
            if prev_space { space_break = true; }
            prev_space = false; prev_break = true;
        } else { prev_space = false; prev_break = false; }
        index += 1;
        preceded = is_ws0(ch);
        followed = index + 1 >= n || is_ws0(s[index + 1]);
    }
    let (mut afp, mut abp, mut asq) = (true, true, true);
    if lead_sp || lead_br || trail_sp || trail_br { afp = false; abp = false; }
    if break_space { afp = false; abp = false; asq = false; }
    if space_break || special { afp = false; abp = false; asq = false; }
    if line_breaks { afp = false; abp = false; }
    if flow_ind { afp = false; }
    if block_ind { abp = false; }
    Analysis { scalar: s, empty: false, multiline: line_breaks, allow_flow_plain: afp, allow_block_plain: abp, allow_single_quoted: asq }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum St {
    StreamStart, FirstDocStart, DocStart, DocEnd, DocRoot, Nothing, FirstFlowSeqItem, FirstFlowMapKey,
    FlowSeqItem, FlowMapKey, FlowMapSimpleValue, FlowMapValue, FirstBlockSeqItem, BlockSeqItem, FirstBlockMapKey, BlockMapKey, BlockMapSimpleValue, BlockMapValue,
}

struct Emitter {
    out: String,
    events: Vec<Ev>,
    pos: usize,
    states: Vec<St>,
    state: St,
    indents: Vec<Option<i64>>,
    indent: Option<i64>,
    flow_level: i64,
    root_context: bool,
    mapping_context: bool,
    simple_key_context: bool,
    column: i64,
    whitespace: bool,
    indention: bool,
    open_ended: bool,
    analysis: Option<Analysis>,
    style: Option<char>,
    allow_unicode: bool,
    /// `best_width`: 80, or the `width` argument when it exceeds `2 * best_indent`.
    best_width: i64,
    /// Per event index: `flow_style` and the prepared tag (`!!omap`) of collection start events.
    flow_styles: Vec<bool>,
    coll_tags: Vec<Option<String>>,
}

const BEST_INDENT: i64 = 2;
const BEST_WIDTH: i64 = 80;

impl Emitter {
    fn ev(&self) -> &Ev { &self.events[self.pos] }
    fn next_ev(&self) -> Option<&Ev> { self.events.get(self.pos + 1) }

    fn write(&mut self, data: &str) { self.out.push_str(data); }
    fn write_chars(&mut self, d: &[char]) { self.column += d.len() as i64; let s: String = d.iter().collect(); self.out.push_str(&s); }

    fn increase_indent(&mut self, flow: bool, indentless: bool) {
        self.indents.push(self.indent);
        match self.indent {
            None => self.indent = Some(if flow { BEST_INDENT } else { 0 }),
            Some(i) => if !indentless { self.indent = Some(i + BEST_INDENT) },
        }
    }

    fn write_indicator(&mut self, ind: &str, need_ws: bool, whitespace: bool, indention: bool) {
        let data = if self.whitespace || !need_ws { ind.to_string() } else { format!(" {ind}") };
        self.whitespace = whitespace;
        self.indention = self.indention && indention;
        self.column += data.chars().count() as i64;
        self.open_ended = false;
        self.write(&data);
    }

    fn write_indent(&mut self) {
        let indent = self.indent.unwrap_or(0);
        if !self.indention || self.column > indent || (self.column == indent && !self.whitespace) { self.write_line_break(None); }
        if self.column < indent {
            self.whitespace = true;
            let data = " ".repeat((indent - self.column) as usize);
            self.column = indent;
            self.write(&data);
        }
    }

    fn write_line_break(&mut self, data: Option<char>) {
        self.whitespace = true;
        self.indention = true;
        self.column = 0;
        let d = data.unwrap_or('\n');
        self.out.push(d);
    }

    fn check_empty_sequence(&self) -> bool { matches!(self.ev(), Ev::SeqStart) && matches!(self.next_ev(), Some(Ev::SeqEnd)) }
    fn check_empty_mapping(&self) -> bool { matches!(self.ev(), Ev::MapStart) && matches!(self.next_ev(), Some(Ev::MapEnd)) }
    /// The serializer always attaches a tag to scalar events, so `event.tag is None` fails and this is never true.
    fn check_empty_document(&self) -> bool { false }

    fn check_simple_key(&mut self) -> bool {
        let mut length = 0;
        if matches!(self.ev(), Ev::SeqStart | Ev::MapStart) { length += 5; } // '!!seq' / '!!map'
        if let Ev::Scalar { value, tag_len, .. } = self.ev().clone() {
            length += tag_len;
            if self.analysis.is_none() { self.analysis = Some(analyze_scalar(&value, self.allow_unicode)); }
            length += self.analysis.as_ref().unwrap().scalar.len();
        }
        length < 128 && (match self.ev() {
            Ev::Scalar { .. } => { let a = self.analysis.as_ref().unwrap(); !a.empty && !a.multiline }
            _ => false,
        } || self.check_empty_sequence() || self.check_empty_mapping())
    }

    fn choose_scalar_style(&mut self) -> char {
        let (value, implicit) = match self.ev() { Ev::Scalar { value, implicit, .. } => (value.clone(), *implicit), _ => unreachable!() };
        if self.analysis.is_none() { self.analysis = Some(analyze_scalar(&value, self.allow_unicode)); }
        let a = self.analysis.as_ref().unwrap();
        // event.style is None for every SafeRepresenter scalar here
        if implicit.0 && !(self.simple_key_context && (a.empty || a.multiline))
            && ((self.flow_level != 0 && a.allow_flow_plain) || (self.flow_level == 0 && a.allow_block_plain)) {
            return ' ';
        }
        if a.allow_single_quoted && !(self.simple_key_context && a.multiline) { return '\''; }
        '"'
    }

    fn process_tag(&mut self) -> Result<(), String> {
        if let Ev::Scalar { implicit, .. } = self.ev().clone() {
            if self.style.is_none() { self.style = Some(self.choose_scalar_style()); }
            let st = self.style.unwrap();
            if (st == ' ' && implicit.0) || (st != ' ' && implicit.1) { return Ok(()); }
            return Err("Unsupported: explicit tag emission (non-plain non-str scalar) not reachable from SafeRepresenter values".into());
        }
        // collections: implicit, unless a tag was given (prepare_tag result, e.g. `!!omap`)
        if let Some(t) = self.coll_tags.get(self.pos).cloned().flatten() {
            self.write_indicator(&t, true, false, false);
        }
        Ok(())
    }

    fn flow_style(&self) -> bool { self.flow_styles.get(self.pos).copied().unwrap_or(false) }

    /// `expect_first_flow_mapping_key` / `expect_flow_mapping_key` after the end check (and the ',' of later keys).
    fn flow_map_key_body(&mut self) -> Result<(), String> {
        if self.column > self.best_width { self.write_indent(); }
        if self.check_simple_key() {
            self.states.push(St::FlowMapSimpleValue);
            self.expect_node(false, false, true, true)
        } else {
            self.write_indicator("?", true, false, false);
            self.states.push(St::FlowMapValue);
            self.expect_node(false, false, true, false)
        }
    }

    fn expect_node(&mut self, root: bool, _sequence: bool, mapping: bool, simple_key: bool) -> Result<(), String> {
        self.root_context = root;
        self.mapping_context = mapping;
        self.simple_key_context = simple_key;
        match self.ev().clone() {
            Ev::Scalar { .. } | Ev::SeqStart | Ev::MapStart => {
                self.process_tag()?;
                match self.ev() {
                    Ev::Scalar { .. } => {
                        self.increase_indent(true, false);
                        self.process_scalar();
                        self.indent = self.indents.pop().unwrap();
                        self.state = self.states.pop().unwrap();
                    }
                    Ev::SeqStart => {
                        if self.flow_level != 0 || self.flow_style() || self.check_empty_sequence() {
                            self.write_indicator("[", true, true, false);
                            self.flow_level += 1;
                            self.increase_indent(true, false);
                            self.state = St::FirstFlowSeqItem;
                        } else {
                            let indentless = self.mapping_context && !self.indention;
                            self.increase_indent(false, indentless);
                            self.state = St::FirstBlockSeqItem;
                        }
                    }
                    _ => {
                        if self.flow_level != 0 || self.flow_style() || self.check_empty_mapping() {
                            self.write_indicator("{", true, true, false);
                            self.flow_level += 1;
                            self.increase_indent(true, false);
                            self.state = St::FirstFlowMapKey;
                        } else {
                            self.increase_indent(false, false);
                            self.state = St::FirstBlockMapKey;
                        }
                    }
                }
                Ok(())
            }
            e => Err(format!("EmitterError: expected NodeEvent, but got {e:?}")),
        }
    }

    fn process_scalar(&mut self) {
        if self.analysis.is_none() {
            if let Ev::Scalar { value, .. } = self.ev().clone() { self.analysis = Some(analyze_scalar(&value, self.allow_unicode)); }
        }
        if self.style.is_none() { self.style = Some(self.choose_scalar_style()); }
        let split = !self.simple_key_context;
        let text = self.analysis.take().unwrap().scalar;
        match self.style.take().unwrap() {
            '"' => self.write_double_quoted(&text, split),
            '\'' => self.write_single_quoted(&text, split),
            _ => self.write_plain(&text, split),
        }
    }

    fn write_single_quoted(&mut self, text: &[char], split: bool) {
        self.write_indicator("'", true, false, false);
        let (mut spaces, mut breaks) = (false, false);
        let (mut start, mut end) = (0usize, 0usize);
        let n = text.len();
        while end <= n {
            let ch = if end < n { Some(text[end]) } else { None };
            if spaces {
                if ch != Some(' ') {
                    if start + 1 == end && self.column > self.best_width && split && start != 0 && end != n {
                        self.write_indent();
                    } else {
                        self.write_chars(&text[start..end]);
                    }
                    start = end;
                }
            } else if breaks {
                if ch.is_none_or(|c| !is_break(c)) {
                    if text[start] == '\n' { self.write_line_break(None); }
                    for &br in &text[start..end] {
                        if br == '\n' { self.write_line_break(None) } else { self.write_line_break(Some(br)) }
                    }
                    self.write_indent();
                    start = end;
                }
            } else if (ch.is_none_or(|c| c == ' ' || is_break(c) || c == '\'')) && start < end {
                self.write_chars(&text[start..end]);
                start = end;
            }
            if ch == Some('\'') {
                self.column += 2;
                self.write("''");
                start = end + 1;
            }
            if let Some(c) = ch { spaces = c == ' '; breaks = is_break(c); }
            end += 1;
        }
        self.write_indicator("'", false, false, false);
    }

    fn write_double_quoted(&mut self, text: &[char], split: bool) {
        self.write_indicator("\"", true, false, false);
        let (mut start, mut end) = (0usize, 0usize);
        let n = text.len();
        while end <= n {
            let ch = if end < n { Some(text[end]) } else { None };
            let needs = match ch {
                None => true,
                Some(c) => "\"\\\u{85}\u{2028}\u{2029}\u{feff}".contains(c) || !(('\x20'..='\x7e').contains(&c)
                || (self.allow_unicode && (('\u{a0}'..='\u{d7ff}').contains(&c) || ('\u{e000}'..='\u{fffd}').contains(&c)))),
            };
            if needs {
                if start < end { self.write_chars(&text[start..end]); start = end; }
                if let Some(c) = ch {
                    let esc = match c {
                        '\0' => Some('0'), '\x07' => Some('a'), '\x08' => Some('b'), '\x09' => Some('t'), '\x0a' => Some('n'),
                        '\x0b' => Some('v'), '\x0c' => Some('f'), '\x0d' => Some('r'), '\x1b' => Some('e'), '"' => Some('"'),
                        '\\' => Some('\\'), '\u{85}' => Some('N'), '\u{a0}' => Some('_'), '\u{2028}' => Some('L'), '\u{2029}' => Some('P'),
                        _ => None,
                    };
                    let u = c as u32;
                    let data = match esc {
                        Some(e) => format!("\\{e}"),
                        None if u <= 0xff => format!("\\x{u:02X}"),
                        None if u <= 0xffff => format!("\\u{u:04X}"),
                        None => format!("\\U{u:08X}"),
                    };
                    self.column += data.chars().count() as i64;
                    self.write(&data);
                    start = end + 1;
                }
            }
            if 0 < end && end + 1 < n && (ch == Some(' ') || start >= end)
                && self.column + (end as i64 - start as i64) > self.best_width && split {
                let mut data: String = text[start.min(end)..end].iter().collect();
                if start > end { data.clear(); }
                data.push('\\');
                if start < end { start = end; }
                self.column += data.chars().count() as i64;
                self.write(&data);
                self.write_indent();
                self.whitespace = false;
                self.indention = false;
                if text[start] == ' ' {
                    self.column += 1;
                    self.write("\\");
                }
            }
            end += 1;
        }
        self.write_indicator("\"", false, false, false);
    }

    fn write_plain(&mut self, text: &[char], split: bool) {
        if self.root_context { self.open_ended = true; }
        if text.is_empty() { return; }
        if !self.whitespace { self.column += 1; self.write(" "); }
        self.whitespace = false;
        self.indention = false;
        let (mut spaces, mut breaks) = (false, false);
        let (mut start, mut end) = (0usize, 0usize);
        let n = text.len();
        while end <= n {
            let ch = if end < n { Some(text[end]) } else { None };
            if spaces {
                if ch != Some(' ') {
                    if start + 1 == end && self.column > self.best_width && split {
                        self.write_indent();
                        self.whitespace = false;
                        self.indention = false;
                    } else {
                        self.write_chars(&text[start..end]);
                    }
                    start = end;
                }
            } else if breaks {
                if ch.is_none_or(|c| !is_break(c)) {
                    if text[start] == '\n' { self.write_line_break(None); }
                    for &br in &text[start..end] {
                        if br == '\n' { self.write_line_break(None) } else { self.write_line_break(Some(br)) }
                    }
                    self.write_indent();
                    self.whitespace = false;
                    self.indention = false;
                    start = end;
                }
            } else if ch.is_none_or(|c| c == ' ' || is_break(c)) {
                self.write_chars(&text[start..end]);
                start = end;
            }
            if let Some(c) = ch { spaces = c == ' '; breaks = is_break(c); }
            end += 1;
        }
    }

    fn step(&mut self) -> Result<(), String> {
        match self.state {
            St::StreamStart => match self.ev() {
                Ev::StreamStart => { self.state = St::FirstDocStart; Ok(()) }
                e => Err(format!("EmitterError: expected StreamStartEvent, but got {e:?}")),
            },
            St::FirstDocStart | St::DocStart => {
                let first = self.state == St::FirstDocStart;
                match self.ev() {
                    Ev::DocStart => {
                        let implicit = first && !self.check_empty_document();
                        if !implicit { self.write_indent(); self.write_indicator("---", true, false, false); }
                        self.state = St::DocRoot;
                        Ok(())
                    }
                    Ev::StreamEnd => {
                        if self.open_ended { self.write_indicator("...", true, false, false); self.write_indent(); }
                        self.state = St::Nothing;
                        Ok(())
                    }
                    e => Err(format!("EmitterError: expected DocumentStartEvent, but got {e:?}")),
                }
            }
            St::DocRoot => { self.states.push(St::DocEnd); self.expect_node(true, false, false, false) }
            St::DocEnd => match self.ev() {
                Ev::DocEnd => { self.write_indent(); self.state = St::DocStart; Ok(()) }
                e => Err(format!("EmitterError: expected DocumentEndEvent, but got {e:?}")),
            },
            St::Nothing => Err(format!("EmitterError: expected nothing, but got {:?}", self.ev())),
            St::FirstFlowSeqItem | St::FlowSeqItem => {
                if matches!(self.ev(), Ev::SeqEnd) {
                    self.indent = self.indents.pop().unwrap();
                    self.flow_level -= 1;
                    self.write_indicator("]", false, false, false);
                    self.state = self.states.pop().unwrap();
                    return Ok(());
                }
                if self.state == St::FlowSeqItem { self.write_indicator(",", false, false, false); }
                if self.column > self.best_width { self.write_indent(); }
                self.states.push(St::FlowSeqItem);
                self.expect_node(false, true, false, false)
            }
            St::FirstFlowMapKey | St::FlowMapKey => {
                if matches!(self.ev(), Ev::MapEnd) {
                    self.indent = self.indents.pop().unwrap();
                    self.flow_level -= 1;
                    self.write_indicator("}", false, false, false);
                    self.state = self.states.pop().unwrap();
                    return Ok(());
                }
                if self.state == St::FlowMapKey { self.write_indicator(",", false, false, false); }
                self.flow_map_key_body()
            }
            St::FlowMapSimpleValue => {
                self.write_indicator(":", false, false, false);
                self.states.push(St::FlowMapKey);
                self.expect_node(false, false, true, false)
            }
            St::FlowMapValue => {
                if self.column > self.best_width { self.write_indent(); }
                self.write_indicator(":", true, false, false);
                self.states.push(St::FlowMapKey);
                self.expect_node(false, false, true, false)
            }
            St::FirstBlockSeqItem | St::BlockSeqItem => {
                if self.state == St::BlockSeqItem && matches!(self.ev(), Ev::SeqEnd) {
                    self.indent = self.indents.pop().unwrap();
                    self.state = self.states.pop().unwrap();
                    return Ok(());
                }
                self.write_indent();
                self.write_indicator("-", true, false, true);
                self.states.push(St::BlockSeqItem);
                self.expect_node(false, true, false, false)
            }
            St::FirstBlockMapKey | St::BlockMapKey => {
                if self.state == St::BlockMapKey && matches!(self.ev(), Ev::MapEnd) {
                    self.indent = self.indents.pop().unwrap();
                    self.state = self.states.pop().unwrap();
                    return Ok(());
                }
                self.write_indent();
                if self.check_simple_key() {
                    self.states.push(St::BlockMapSimpleValue);
                    self.expect_node(false, false, true, true)
                } else {
                    self.write_indicator("?", true, false, true);
                    self.states.push(St::BlockMapValue);
                    self.expect_node(false, false, true, false)
                }
            }
            St::BlockMapSimpleValue => {
                self.write_indicator(":", false, false, false);
                self.states.push(St::BlockMapKey);
                self.expect_node(false, false, true, false)
            }
            St::BlockMapValue => {
                self.write_indent();
                self.write_indicator(":", true, false, true);
                self.states.push(St::BlockMapKey);
                self.expect_node(false, false, true, false)
            }
        }
    }
}

/// `yaml.safe_dump(data, sort_keys=False)` → the returned text.
pub fn safe_dump(data: &PyVal) -> Result<String, String> { safe_dump_opts(data, false) }

/// `yaml.safe_dump(data, sort_keys=False, default_flow_style=False, allow_unicode=allow_unicode)`.
pub fn safe_dump_opts(data: &PyVal, allow_unicode: bool) -> Result<String, String> {
    let mut events = vec![Ev::StreamStart, Ev::DocStart];
    represent(data, &mut events)?;
    events.extend([Ev::DocEnd, Ev::StreamEnd]);
    let mut em = Emitter {
        out: String::new(), events, pos: 0, states: vec![], state: St::StreamStart, indents: vec![], indent: None, flow_level: 0,
        root_context: false, mapping_context: false, simple_key_context: false, column: 0, whitespace: true, indention: true,
        open_ended: false, analysis: None, style: None, allow_unicode, best_width: BEST_WIDTH, flow_styles: vec![], coll_tags: vec![],
    };
    while em.pos < em.events.len() {
        em.step()?;
        em.pos += 1;
    }
    Ok(em.out)
}

/// A YAML node for `yaml.dump(..., default_flow_style=None)` callers that build their own representation
/// (astropy's `TableDumper`): str scalars, and collections with their resolved `flow_style` and an optional tag
/// (`"tag:yaml.org,2002:omap"` is written `!!omap`).
#[derive(Clone, Debug)]
pub enum YNode {
    Str(String),
    Seq { items: Vec<YNode>, flow: bool, tag: Option<String> },
    Map { items: Vec<(YNode, YNode)>, flow: bool },
}

/// `yaml.dump(node, width=width)` (PyYAML 6.0.3 emitter, `allow_unicode=None`) of an already represented tree.
pub fn dump_nodes(root: &YNode, width: i64) -> Result<String, String> {
    fn walk(n: &YNode, ev: &mut Vec<Ev>, flows: &mut Vec<bool>, tags: &mut Vec<Option<String>>) -> Result<(), String> {
        match n {
            YNode::Str(v) => {
                ev.push(Ev::Scalar { value: v.clone(), implicit: ("str" == resolve_implicit(v), true), tag_len: 5 });
                flows.push(false); tags.push(None);
            }
            YNode::Seq { items, flow, tag } => {
                let t = match tag.as_deref() {
                    None => None,
                    Some(t) => Some(format!("!!{}", t.strip_prefix("tag:yaml.org,2002:").ok_or("Unsupported: non-yaml.org collection tag")?)),
                };
                ev.push(Ev::SeqStart); flows.push(*flow); tags.push(t);
                for x in items { walk(x, ev, flows, tags)?; }
                ev.push(Ev::SeqEnd); flows.push(false); tags.push(None);
            }
            YNode::Map { items, flow } => {
                ev.push(Ev::MapStart); flows.push(*flow); tags.push(None);
                for (k, x) in items { walk(k, ev, flows, tags)?; walk(x, ev, flows, tags)?; }
                ev.push(Ev::MapEnd); flows.push(false); tags.push(None);
            }
        }
        Ok(())
    }
    let (mut events, mut flows, mut tags) = (vec![Ev::StreamStart, Ev::DocStart], vec![false, false], vec![None, None]);
    walk(root, &mut events, &mut flows, &mut tags)?;
    events.extend([Ev::DocEnd, Ev::StreamEnd]);
    flows.extend([false, false]);
    tags.extend([None, None]);
    let best_width = if width > 2 * BEST_INDENT { width } else { BEST_WIDTH };
    let mut em = Emitter {
        out: String::new(), events, pos: 0, states: vec![], state: St::StreamStart, indents: vec![], indent: None, flow_level: 0,
        root_context: false, mapping_context: false, simple_key_context: false, column: 0, whitespace: true, indention: true,
        open_ended: false, analysis: None, style: None, allow_unicode: false, best_width, flow_styles: flows, coll_tags: tags,
    };
    while em.pos < em.events.len() {
        em.step()?;
        em.pos += 1;
    }
    Ok(em.out)
}

/// `dap_core.dap_info_table(values)` → rows `(param, value, value_yaml)` as the three `dtype=str` columns hold them
/// (NumPy unicode arrays drop trailing NUL characters).
pub fn dap_info_table(values: &[(PyVal, PyVal)]) -> Result<Vec<(String, String, String)>, String> {
    let strip = |s: String| s.trim_end_matches('\0').to_string();
    let params: Vec<String> = values.iter().map(|(k, _)| py_str(k).map(strip)).collect::<Result<_, _>>()?;
    let vals: Vec<String> = values.iter().map(|(_, v)| py_str(v).map(strip)).collect::<Result<_, _>>()?;
    let ymls: Vec<String> = values.iter().map(|(_, v)| safe_dump(&info_yaml_value(v)?).map(strip)).collect::<Result<_, _>>()?;
    Ok(params.into_iter().zip(vals).zip(ymls).map(|((a, b), c)| (a, b, c)).collect())
}

/// One str scalar as the PyYAML 6.0.3 emitter writes it on a single line (`allow_unicode` False): plain when the
/// analysis allows it in the context (`flow`, `simple_key`) and the value resolves implicitly to `!!str`, else single
/// quoted (`'` doubled). Refused (Unsupported): double-quoted style, line breaks, and folding (`max_len`
/// characters; the caller bounds it by the line width).
pub(crate) fn single_line_str_scalar(value: &str, flow: bool, simple_key: bool, max_len: usize) -> Result<String, String> {
    if value.chars().count() > max_len { return Err("Unsupported: YAML scalar that may be folded".into()); }
    let a = analyze_scalar(value, false);
    if a.multiline { return Err("Unsupported: multi-line YAML scalar".into()); }
    let implicit = resolve_implicit(value) == "str";
    if implicit && !(simple_key && a.empty) && ((flow && a.allow_flow_plain) || (!flow && a.allow_block_plain)) {
        return Ok(value.to_string());
    }
    if a.allow_single_quoted { return Ok(format!("'{}'", value.replace('\'', "''"))); }
    Err("Unsupported: double-quoted YAML scalar".into())
}
