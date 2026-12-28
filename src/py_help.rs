//! Python 3.12 `textwrap` (TextWrapper with default options) and `argparse.HelpFormatter.format_help` for parsers
//! made of single positionals and options of `store` (nargs None, an integer or '?'), `store_true` and `help`
//! actions, without groups beyond the two default sections.
//!
//! The `TextWrapper.wordsep_re` split (whitespace runs; em-dashes between words; words, cut after a hyphen between
//! letters) is transcribed as the regex engine evaluates it: lazy word extension with the alternatives tried in
//! order at each end position. Lookbehinds may see characters before the chunk. `\w`, letters and whitespace
//! follow Python's definitions for ASCII text. Non-ASCII text is refused, since Unicode classes are not
//! transcribed.

fn is_w(c: char) -> bool { c.is_ascii_alphanumeric() || c == '_' }
fn is_letter(c: char) -> bool { c.is_ascii_alphabetic() || c == '_' }
fn is_wp(c: char) -> bool { is_w(c) || "!\"'&.,?".contains(c) }
fn is_ws(c: char) -> bool { "\t\n\x0b\x0c\r ".contains(c) }

/// Length of a dash run starting at `i` (0 if none).
fn dashes(t: &[char], i: usize) -> usize { t[i..].iter().take_while(|&&c| c == '-').count() }

/// `TextWrapper._split` (break_on_hyphens=True): `wordsep_re.split(text)` without empty chunks.
pub fn split_chunks(text: &str) -> Result<Vec<String>, String> {
    if !text.is_ascii() { return Err("Unsupported: non-ASCII text in textwrap".into()); }
    let t: Vec<char> = text.chars().collect();
    let n = t.len();
    let at = |i: usize| -> Option<char> { t.get(i).copied() };
    let mut out = Vec::new();
    let mut p = 0;
    while p < n {
        // alternative 1: whitespace run
        if is_ws(t[p]) {
            let mut e = p;
            while e < n && is_ws(t[e]) { e += 1; }
            out.push(t[p..e].iter().collect());
            p = e;
            continue;
        }
        // alternative 2: em-dash between words: (?<=wp) -{2,} (?=\w)
        if p > 0 && is_wp(t[p - 1]) {
            let d = dashes(&t, p);
            if d >= 2 && at(p + d).is_some_and(is_w) {
                out.push(t[p..p + d].iter().collect());
                p += d;
                continue;
            }
        }
        // alternative 3: nws+? followed by one of three terminators
        let mut e = p + 1;
        loop {
            debug_assert!(!is_ws(t[e - 1]));
            // (a) hyphenated word: '-' at e, lookbehind at e+1, lookahead lt -? lt
            if at(e) == Some('-') {
                let lb = (e >= 2 && is_letter(t[e - 1]) && is_letter(t[e - 2]))
                    || (e >= 3 && is_letter(t[e - 1]) && t[e - 2] == '-' && is_letter(t[e - 3]));
                let la = at(e + 1).is_some_and(is_letter)
                    && (at(e + 2).is_some_and(is_letter) || (at(e + 2) == Some('-') && at(e + 3).is_some_and(is_letter)));
                if lb && la {
                    out.push(t[p..e + 1].iter().collect());
                    p = e + 1;
                    break;
                }
            }
            // (b) end of word
            if e == n || is_ws(t[e]) {
                out.push(t[p..e].iter().collect());
                p = e;
                break;
            }
            // (c) em-dash follows: (?<=wp) (?=-{2,}\w)
            if is_wp(t[e - 1]) {
                let d = dashes(&t, e);
                if d >= 2 && at(e + d).is_some_and(is_w) {
                    out.push(t[p..e].iter().collect());
                    p = e;
                    break;
                }
            }
            e += 1; // t[e] is not whitespace (else (b) matched)
        }
    }
    Ok(out)
}

fn clen(s: &str) -> usize { s.chars().count() }

/// `TextWrapper._handle_long_word` (break_long_words=True, break_on_hyphens=True).
fn handle_long_word(chunks: &mut Vec<String>, cur_line: &mut Vec<String>, cur_len: usize, width: i64) {
    let space_left = if width < 1 { 1 } else { (width as usize).saturating_sub(cur_len) };
    let chunk: Vec<char> = chunks.last().unwrap().chars().collect();
    let mut end = space_left;
    if chunk.len() > space_left {
        if let Some(h) = chunk[..space_left.min(chunk.len())].iter().rposition(|&c| c == '-') {
            if h > 0 && chunk[..h].iter().any(|&c| c != '-') { end = h + 1; }
        }
    }
    let end = end.min(chunk.len());
    cur_line.push(chunk[..end].iter().collect());
    *chunks.last_mut().unwrap() = chunk[end..].iter().collect();
}

/// `TextWrapper(width, initial_indent, subsequent_indent).wrap(text)` with the remaining defaults
/// (expand_tabs, replace_whitespace, drop_whitespace, break_long_words, break_on_hyphens).
pub fn wrap_indent(text: &str, width: i64, initial: &str, subsequent: &str) -> Result<Vec<String>, String> {
    if width <= 0 { return Err(format!("ValueError: invalid width {width} (must be > 0)")); }
    // _munge_whitespace: expand_tabs (tabsize 8), then each whitespace character becomes a space
    if text.contains('\t') { return Err("Unsupported: tab expansion in textwrap".into()); }
    let munged: String = text.chars().map(|c| if is_ws(c) { ' ' } else { c }).collect();
    let mut chunks = split_chunks(&munged)?;
    chunks.reverse();
    let mut lines: Vec<String> = Vec::new();
    while !chunks.is_empty() {
        let mut cur_line: Vec<String> = Vec::new();
        let mut cur_len = 0usize;
        let indent = if lines.is_empty() { initial } else { subsequent };
        let w = width - clen(indent) as i64;
        if chunks.last().unwrap().trim_matches(|c| is_ws(c)).is_empty() && !lines.is_empty() { chunks.pop(); }
        while let Some(c) = chunks.last() {
            let l = clen(c);
            if (cur_len + l) as i64 <= w { cur_len += l; cur_line.push(chunks.pop().unwrap()); } else { break; }
        }
        if let Some(c) = chunks.last() {
            if clen(c) as i64 > w {
                handle_long_word(&mut chunks, &mut cur_line, cur_len, w);
                cur_len = cur_line.iter().map(|s| clen(s)).sum();
            }
        }
        if cur_line.last().is_some_and(|c| c.trim_matches(|c| is_ws(c)).is_empty()) {
            cur_len -= clen(cur_line.last().unwrap());
            cur_line.pop();
        }
        let _ = cur_len;
        if !cur_line.is_empty() { lines.push(format!("{indent}{}", cur_line.concat())); }
    }
    Ok(lines)
}

pub fn wrap(text: &str, width: i64) -> Result<Vec<String>, String> { wrap_indent(text, width, "", "") }

/// argparse `_whitespace_matcher.sub(' ', text).strip()` (`\s+` with re.ASCII).
pub fn normalize_ws(text: &str) -> String {
    let mut out = String::new();
    let mut in_ws = false;
    for c in text.chars() {
        if is_ws(c) { if !in_ws { out.push(' '); } in_ws = true; } else { out.push(c); in_ws = false; }
    }
    out.trim_matches(|c| is_ws(c)).to_string()
}

// ---------------------------------------------------------------- argparse HelpFormatter

#[derive(Clone, Debug, PartialEq)]
pub enum Nargs { Zero, One, N(usize), Optional }

/// One action as `HelpFormatter` sees it. `opts` empty = positional.
#[derive(Clone, Debug)]
pub struct HAct {
    pub opts: Vec<String>,
    pub dest: String,
    pub nargs: Nargs,
    pub metavar: Option<String>,
    pub choices: Option<Vec<String>>,
    pub help: Option<String>,
    /// A tuple `metavar` (one name per argument of an `nargs=N` option); takes precedence over `metavar`.
    pub metavar_tuple: Option<Vec<String>>,
}

impl HAct {
    pub fn opt(opts: &[&str], dest: &str, nargs: Nargs, metavar: Option<&str>, choices: Option<&[&str]>, help: Option<&str>) -> HAct {
        HAct { opts: opts.iter().map(|s| s.to_string()).collect(), dest: dest.into(), nargs, metavar: metavar.map(Into::into),
               choices: choices.map(|c| c.iter().map(|s| s.to_string()).collect()), help: help.map(Into::into), metavar_tuple: None }
    }
    /// The same action with a tuple `metavar`.
    pub fn with_metavar_tuple(mut self, names: &[&str]) -> HAct { self.metavar_tuple = Some(names.iter().map(|s| s.to_string()).collect()); self }
    pub fn help_action() -> HAct { HAct::opt(&["-h", "--help"], "help", Nargs::Zero, None, None, Some("show this help message and exit")) }

    fn metavar_of(&self, default: &str) -> String {
        match (&self.metavar, &self.choices) {
            (Some(m), _) => m.clone(),
            (None, Some(ch)) => format!("{{{}}}", ch.join(",")),
            _ => default.to_string(),
        }
    }
    /// `_format_args`
    fn format_args(&self, default: &str) -> String {
        // _metavar_formatter: a tuple metavar is used as is ('%s %s' % tuple for nargs=N)
        if let (Some(t), Nargs::N(_)) = (&self.metavar_tuple, &self.nargs) { return t.join(" "); }
        let m = self.metavar_of(default);
        match self.nargs { Nargs::Zero => String::new(), Nargs::One => m, Nargs::Optional => format!("[{m}]"), Nargs::N(k) => vec![m; k].join(" ") }
    }
    /// `_format_action_invocation` (3.12: every option string with its arguments)
    pub fn invocation(&self) -> String {
        if self.opts.is_empty() { return self.metavar_of(&self.dest); }
        if self.nargs == Nargs::Zero { return self.opts.join(", "); }
        let a = self.format_args(&self.dest.to_uppercase());
        self.opts.iter().map(|o| format!("{o} {a}")).collect::<Vec<_>>().join(", ")
    }
    /// `_format_actions_usage` part (not required, no groups)
    pub fn usage_part(&self) -> String {
        if self.opts.is_empty() { return self.format_args(&self.dest); }
        if self.nargs == Nargs::Zero { format!("[{}]", self.opts[0]) } else { format!("[{} {}]", self.opts[0], self.format_args(&self.dest.to_uppercase())) }
    }
}

/// `usage: ...\n` for an automatic usage.
pub fn usage(prog: &str, acts: &[HAct], width: usize) -> String {
    let opt: Vec<String> = acts.iter().filter(|a| !a.opts.is_empty()).map(|a| a.usage_part()).collect();
    let pos: Vec<String> = acts.iter().filter(|a| a.opts.is_empty()).map(|a| a.usage_part()).collect();
    let o: Vec<&str> = opt.iter().map(|s| s.as_str()).collect();
    let p: Vec<&str> = pos.iter().map(|s| s.as_str()).collect();
    crate::py_argparse::wrap_usage(prog, &o, &p, width)
}

/// `parser.format_help()` for a terminal of `columns` columns (`width = columns - 2`).
pub fn format_help(prog: &str, description: Option<&str>, acts: &[HAct], columns: usize) -> Result<String, String> {
    let width = columns as i64 - 2;
    let max_help_position = 24i64.min((width - 20).max(4));
    let mut out = String::new();
    out.push_str(&usage(prog, acts, width as usize));
    out.push('\n');
    if let Some(d) = description {
        if d.contains("%(prog)") { return Err("Unsupported: %(prog) in description".into()); }
        let text = normalize_ws(d);
        out.push_str(&wrap_indent(&text, width.max(11), "", "")?.join("\n"));
        out.push_str("\n\n");
    }
    // _action_max_length over every action of both sections (indent 2 while adding)
    // help=None is not SUPPRESS, so every action counts
    let action_max = acts.iter().map(|a| clen(&a.invocation()) as i64 + 2).max().unwrap_or(0);
    let help_position = (action_max + 2).min(max_help_position);
    let help_width = (width - help_position).max(11);
    let action_width = help_position - 2 - 2;
    for (title, positional) in [("positional arguments", true), ("options", false)] {
        let mut items = String::new();
        for a in acts.iter().filter(|a| a.opts.is_empty() == positional) {
            let header = a.invocation();
            let help = a.help.as_deref().unwrap_or("");
            let mut indent_first = 0i64;
            if help.is_empty() {
                items.push_str(&format!("  {header}\n"));
            } else if clen(&header) as i64 <= action_width {
                items.push_str(&format!("  {header:<w$}  ", w = action_width as usize));
            } else {
                items.push_str(&format!("  {header}\n"));
                indent_first = help_position;
            }
            if !help.trim().is_empty() {
                if help.contains('%') { return Err("Unsupported: % expansion in help text".into()); }
                let lines = wrap(&normalize_ws(help), help_width)?;
                items.push_str(&format!("{:w$}{}\n", "", lines[0], w = indent_first as usize));
                for l in &lines[1..] { items.push_str(&format!("{:w$}{l}\n", "", w = help_position as usize)); }
            } else if !items.ends_with('\n') {
                items.push('\n');
            }
        }
        if !items.is_empty() { out.push_str(&format!("\n{title}:\n{items}\n")); }
    }
    // _long_break_matcher (\n\n\n+ -> \n\n), strip('\n') + '\n'
    let mut s = String::new();
    let mut run = 0;
    for c in out.chars() {
        if c == '\n' { run += 1; if run <= 2 { s.push(c); } } else { run = 0; s.push(c); }
    }
    Ok(format!("{}\n", s.trim_matches('\n')))
}
